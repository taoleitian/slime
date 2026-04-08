"""
OpenResearcher-style QA Dataset Generator
==========================================
Generates multi-hop QA pairs from raw webpage text in the format
compatible with OpenResearcher/OpenResearcher-Corpus schema:
  { docid, text, url } → { docid, url, question, answer, hop_chain, hop_count }

Uses Azure OpenAI API (Responses endpoint).
"""

import os
import json
import uuid
import argparse
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from openai import AzureOpenAI
from azure.identity import (
    ChainedTokenCredential,
    AzureCliCredential,
    ManagedIdentityCredential,
    get_bearer_token_provider,
)
try:
    from datasets import load_dataset
except ImportError as e:
    raise ImportError(
        "datasets library is required for HF loading. Install with: pip install datasets"
    ) from e
from tqdm import tqdm

# ─────────────────────────────────────────────
# Azure OpenAI client setup (TRAPI-style)
# ─────────────────────────────────────────────
def build_azure_client():
    """
    Build AzureOpenAI client using the same style as generate_hotpot_hints_trapi.py:
    - Azure AD token provider (CLI/Managed Identity)
    - responses API compatible endpoint/version/model envs
    """
    scope = os.environ.get("TRAPI_SCOPE", "api://trapi/.default")
    apipath = os.environ.get("TRAPI_APIPATH", "gcr/shared")
    api_version = os.environ.get("TRAPI_API_VERSION", "2025-04-01-preview")
    endpoint = os.environ.get(
        "TRAPI_ENDPOINT", f"https://trapi.research.microsoft.com/{apipath}"
    )
    deployment_name = os.environ.get("TRAPI_MODEL", "gpt-5.4_2026-03-05")

    credential = get_bearer_token_provider(
        ChainedTokenCredential(
            AzureCliCredential(),
            ManagedIdentityCredential(),
        ),
        scope,
    )

    client = AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=credential,
        api_version=api_version,
    )
    return client, deployment_name


client, DEPLOYMENT_NAME = build_azure_client()


# ─────────────────────────────────────────────
# System prompt template
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert dataset curator for long-horizon search agent training.

Your task is to generate a high-quality multi-hop question-answer pair from a given document.

## Rules

If your candidate question can be answered correctly without consulting the document,
you must discard it and rewrite.

### Question Design
- The question must require exactly {hop_count} reasoning hops to answer.
- Each hop must depend on the result of the previous hop — no hop should be skippable.
- The question must be answerable ONLY by using evidence from the provided document.
  It must not be solvable from common knowledge or model prior knowledge alone.
- FULLY obfuscate the target entity: describe it only through its properties, roles, or relationships.
  Never name the answer entity directly in the question.
- Use one or more of these obfuscation patterns:
    * Role-based: "The person who served as X..."
    * Event-based: "The organization that funded the project which..."
    * Temporal: "The station that first broadcast in color on the day before..."
    * Chained geography: "The city in the same quadrant as X that also..."
    * Attribution: "The judge who presided over the case in which..."

### Answer Design  
- The answer must be a single, unambiguous, verifiable entity (name, number, date, call sign, etc.)
- Never use a full sentence as the answer.
- The answer must be directly supported by the document text.
- The answer should be difficult/impossible to infer correctly without the provided document.

### Hop Chain
- Provide the full reasoning chain as an ordered list of steps.
- Each step must show: what is known → what is inferred/looked up → what is resolved.
- Each step must explicitly reference a concrete clue from the document (entity, date, relation, quote fragment, etc.).
- Format: ["Step 1: <known> → <resolved>", "Step 2: ...", ...]

### Quality Filters — REJECT and retry if:
- The question can be answered in fewer hops than requested
- The question can be answered without reading the provided document
- The question is generic trivia/common-knowledge QA not anchored to document-specific clues
- The answer entity appears by name in the question
- The answer is a full sentence
- Any hop leads to a dead end not resolvable from the document
- The hop chain has fewer or more steps than {hop_count}

## Output Format
Respond with ONLY valid JSON. No markdown, no preamble, no explanation outside the JSON.

{{
  "question": "<fully obfuscated multi-hop question>",
  "answer": "<short, terminal answer>",
  "hop_chain": ["Step 1: ...", "Step 2: ...", ...],
  "hop_count": {hop_count}
}}
"""

FEW_SHOT_QA_EXAMPLES = """Few-shot QA examples (for style/constraint learning):
1)
Q: In the passion of the christ, who plays the character known as lion of judah in the bible?
You should follow the format instruction in the requestion strictly and wrap the final answer in \\boxed{}.
A: \\boxed{Jim Caviezel}

2)
Q: Ignoring the precise coordinates of San Juan Peak but restricting your search to the same quadrant of New Mexico that includes Farmington, identify which part of New Mexico the San Juan Mountains extend into.
A: northwestern New Mexico

3)
Q: A multi-instrumentalist who grew up performing with her siblings and later pursued a solo career working with a well-known producer at a prominent alternative music label in a Southern U.S. state's capital city appeared as a guest vocalist on a track for a Kentucky-born musical duo's sixth album. This album was recorded in the late 2000s at a studio in the Southwest region of a Southern U.S. state, in a city located on the Mississippi River. What is the name of this city where the album featuring her guest appearance was recorded?
A: Memphis

4)
Q: Who was the founder of the republic from which the system of representative government originates?
A: \\boxed{Lucius Junius Brutus}

5)
Q: Identify the band that performs the song 'Let There Be More Light'
A: Pink Floyd

6)
Q: Where was the first woman appointed to the Supreme Court educated?
You should follow the format instruction in the requestion strictly and wrap the final answer in \\boxed{}.
A: \\boxed{Stanford University}
"""

USER_PROMPT_TEMPLATE = """{few_shot_examples}

Document:
\"\"\"
{text}
\"\"\"

Generate a {hop_count}-hop question-answer pair from this document following the system instructions exactly.
"""


# ─────────────────────────────────────────────
# Core generation function
# ─────────────────────────────────────────────
def generate_qa(
    text: str,
    hop_count: int,
    docid: Optional[str] = None,
    url: Optional[str] = "",
    max_retries: int = 3,
    model: Optional[str] = None,
) -> dict:
    """
    Generate one QA pair from a document text.

    Args:
        text:        Raw document content (the 'text' field from OpenResearcher-Corpus)
        hop_count:   Number of reasoning hops required (2–6)
        docid:       Document ID from corpus (auto-generated if None)
        url:         Source URL from corpus
        max_retries: Number of retries on parse failure
        model:       Optional deployment name override

    Returns:
        A dict with keys: docid, url, question, answer, hop_chain, hop_count
    """
    assert 1 <= hop_count <= 6, "hop_count must be between 1 and 6"

    system_msg = SYSTEM_PROMPT.format(hop_count=hop_count)
    user_msg = USER_PROMPT_TEMPLATE.format(
        few_shot_examples=FEW_SHOT_QA_EXAMPLES,
        text=text[:12000],
        hop_count=hop_count,
    )

    input_payload = [
        {"role": "system", "content": [{"type": "input_text", "text": system_msg}]},
        {"role": "user", "content": [{"type": "input_text", "text": user_msg}]},
    ]

    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model or DEPLOYMENT_NAME,
                input=input_payload,
                temperature=0.7,
                max_output_tokens=32768,
            )
            raw = getattr(response, "output_text", None)
            if raw is None:
                try:
                    first_out = response.output[0]
                    first_msg = first_out["message"]
                    first_content = first_msg["content"][0]
                    raw = first_content["text"]
                except Exception:
                    raw = ""
            raw = raw.strip()
            parsed = json.loads(raw)

            # Validate required keys
            for key in ("question", "answer", "hop_chain", "hop_count"):
                assert key in parsed, f"Missing key: {key}"
            assert isinstance(parsed["hop_chain"], list), "hop_chain must be a list"
            assert len(parsed["hop_chain"]) == hop_count, (
                f"hop_chain length {len(parsed['hop_chain'])} != requested {hop_count}"
            )

            return {
                "docid":     docid if docid is not None else str(uuid.uuid4()),
                "url":       url,
                "question":  parsed["question"],
                "answer":    parsed["answer"],
                "hop_chain": parsed["hop_chain"],
                "hop_count": parsed["hop_count"],
            }

        except (json.JSONDecodeError, AssertionError, KeyError) as e:
            print(f"  [Attempt {attempt}/{max_retries}] Validation error: {e}. Retrying...")

    raise RuntimeError(
        f"Failed to generate valid QA after {max_retries} attempts for docid={docid}"
    )


# ─────────────────────────────────────────────
# Batch generation from Hugging Face dataset (or optional JSONL fallback)
# ─────────────────────────────────────────────
def generate_batch(
    output_path: str,
    hop_count: int,
    hf_dataset: str = "OpenResearcher/OpenResearcher-Corpus",
    hf_split: str = "train",
    input_path: Optional[str] = None,
    limit: Optional[int] = None,
    seed: int = 42,
    max_workers: int = 64,
    model: Optional[str] = None,
):
    """
    Read corpus docs from Hugging Face dataset by default
    (matching OpenResearcher-Corpus schema: {docid, text, url})
    and write QA pairs to an output JSONL file.

    Args:
        output_path: Path to output JSONL results file
        hop_count:   Number of hops for all generated QA pairs
        hf_dataset:  HF dataset repo id
        hf_split:    HF split name
        input_path:  Optional local JSONL fallback path
        limit:       Number of documents to process (randomly sampled if set)
        seed:        Random seed for reproducible sampling
        max_workers: Number of concurrent API workers
        model:       Optional deployment name override
    """
    if max_workers <= 0:
        raise ValueError("max_workers must be > 0")

    rng = random.Random(seed)
    docs = []
    if input_path:
        with open(input_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        docs = [json.loads(line.strip()) for line in lines]
        if limit is not None:
            sample_size = min(limit, len(docs))
            indices = rng.sample(range(len(docs)), k=sample_size)
            docs = [docs[i] for i in indices]
        print(
            f"Loaded {len(docs)} documents from JSONL={input_path} with hop_count={hop_count}, seed={seed}..."
        )
    else:
        print(f"Loading Hugging Face dataset: {hf_dataset} [{hf_split}] ...")
        ds = load_dataset(hf_dataset, split=hf_split)
        if limit is None:
            docs = list(ds)
        else:
            sample_size = min(limit, len(ds))
            indices = rng.sample(range(len(ds)), k=sample_size)
            docs = [ds[i] for i in indices]
        print(
            f"Loaded {len(docs)} documents from HF dataset={hf_dataset} split={hf_split} with hop_count={hop_count}, seed={seed}..."
        )

    total_docs = len(docs)
    if total_docs == 0:
        with open(output_path, "w", encoding="utf-8") as f:
            pass
        print(f"\nDone. 0 QA pairs saved to: {output_path}")
        return []

    def _generate_qa_for_item(args):
        idx, doc = args
        docid = doc.get("docid", str(idx))
        text = doc.get("text", "")
        url = doc.get("url", "")
        try:
            qa = generate_qa(
                text=text,
                hop_count=hop_count,
                docid=docid,
                url=url,
                model=model,
            )
            return idx, qa, None
        except Exception as e:
            return idx, None, f"SKIPPED docid={docid}: {e}"

    task_args = list(enumerate(docs))
    written = 0
    skipped = 0
    print(f"Generating with {max_workers} concurrent workers...")
    with open(output_path, "w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_generate_qa_for_item, a): a[0] for a in task_args}
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Generating QA",
            ):
                _, qa, err = future.result()
                if err is not None:
                    skipped += 1
                    print(err)
                    continue
                f_out.write(json.dumps(qa, ensure_ascii=False) + "\n")
                f_out.flush()
                written += 1

    print(f"\nDone. {written} QA pairs saved to: {output_path} (skipped={skipped})")
    return written


# ─────────────────────────────────────────────
# Single document mode (pass text directly)
# ─────────────────────────────────────────────
def generate_single(
    text: str,
    hop_count: int,
    docid: str = "doc_001",
    url: str = "",
    output_path: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """
    Generate a single QA pair from raw text.
    Optionally save to a JSONL file.

    Example:
        result = generate_single(
            text=my_webpage_text,
            hop_count=3,
            docid="kuat_tv_wiki",
            url="https://en.wikipedia.org/wiki/KUAT-TV",
        )
        print(result)
    """
    print(f"Generating {hop_count}-hop QA for docid={docid}...")
    result = generate_qa(
        text=text,
        hop_count=hop_count,
        docid=docid,
        url=url,
        model=model,
    )

    if output_path:
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"Saved to {output_path}")

    return result


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Generate OpenResearcher-style multi-hop QA pairs via Azure OpenAI"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # ── single mode ──
    single_parser = subparsers.add_parser(
        "single", help="Generate QA from a single text file"
    )
    single_parser.add_argument("--text_file",  required=True, help="Path to .txt document")
    single_parser.add_argument("--hop_count",  type=int, required=True,
                                choices=[1,2,3,4,5,6],
                                help="Number of reasoning hops (1–6)")
    single_parser.add_argument("--docid",      default="doc_001")
    single_parser.add_argument("--url",        default="")
    single_parser.add_argument("--trapi_model", default=None,
                               help="Optional TRAPI deployment name override")
    single_parser.add_argument("--output",     default="output_qa.jsonl",
                                help="Output JSONL file path")

    # ── batch mode ──
    batch_parser = subparsers.add_parser(
        "batch", help="Generate QA from Hugging Face corpus (or optional local JSONL)"
    )
    batch_parser.add_argument(
        "--hf_dataset",
        default="OpenResearcher/OpenResearcher-Corpus",
        help="Hugging Face dataset repo id",
    )
    batch_parser.add_argument(
        "--hf_split",
        default="train",
        help="Hugging Face split name",
    )
    batch_parser.add_argument(
        "--input",
        default=None,
        help="Optional local JSONL fallback (each line: {docid, text, url})",
    )
    batch_parser.add_argument("--output",     required=True,
                               help="Output JSONL file path")
    batch_parser.add_argument("--hop_count",  type=int, required=True,
                               choices=[1,2,3,4,5,6],
                               help="Number of reasoning hops (1–6)")
    batch_parser.add_argument("--limit",      type=int, default=None,
                               help="Number of documents to process (randomly sampled)")
    batch_parser.add_argument("--seed",       type=int, default=42,
                               help="Random seed for reproducible sampling when --limit is set")
    batch_parser.add_argument("--max_workers", type=int, default=64,
                               help="Number of concurrent API workers")
    batch_parser.add_argument("--trapi_model", default=None,
                               help="Optional TRAPI deployment name override")

    args = parser.parse_args()

    if args.mode == "single":
        with open(args.text_file, "r", encoding="utf-8") as f:
            text = f.read()
        result = generate_single(
            text=text,
            hop_count=args.hop_count,
            docid=args.docid,
            url=args.url,
            output_path=args.output,
            model=args.trapi_model,
        )
        print("\n── Result ──")
        print(json.dumps(result, indent=2, ensure_ascii=False))

    elif args.mode == "batch":
        generate_batch(
            output_path=args.output,
            hop_count=args.hop_count,
            hf_dataset=args.hf_dataset,
            hf_split=args.hf_split,
            input_path=args.input,
            limit=args.limit,
            seed=args.seed,
            max_workers=args.max_workers,
            model=args.trapi_model,
        )


if __name__ == "__main__":
    main()
