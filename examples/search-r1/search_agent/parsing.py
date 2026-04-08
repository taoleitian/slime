"""Parsing utilities for tool calls, response text, and prompt messages."""

import json
import re
from typing import Any


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------

def parse_prompt_to_messages(prompt: Any) -> list[dict]:
    if isinstance(prompt, list):
        return prompt
    if isinstance(prompt, str):
        s = prompt.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                loaded = json.loads(s)
                if isinstance(loaded, dict) and isinstance(loaded.get("messages"), list):
                    return loaded["messages"]
                if isinstance(loaded, list):
                    return loaded
            except json.JSONDecodeError:
                pass
        return [{"role": "user", "content": prompt}]
    return [{"role": "user", "content": str(prompt)}]


# ---------------------------------------------------------------------------
# Tool call parsing
# ---------------------------------------------------------------------------

def _parse_xml_tool_call(block: str) -> tuple[str | None, dict]:
    fn_match = re.search(r"<function=([^>]+)>(.*?)</function>", block, re.DOTALL)
    if not fn_match:
        return None, {}
    name = fn_match.group(1).strip()
    params_text = fn_match.group(2)
    args: dict = {}
    for pm in re.finditer(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", params_text, re.DOTALL):
        key = pm.group(1).strip()
        val_str = pm.group(2).strip()
        try:
            args[key] = json.loads(val_str)
        except (json.JSONDecodeError, ValueError):
            args[key] = val_str
    return name, args


def _first_json_object(text: str) -> dict | None:
    """Best-effort extraction of the first decodable JSON object from free text."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_tool_call(response: str) -> tuple[str | None, dict | None, bool]:
    match = re.search(r"<tool_call>(.*?)</tool_call>", response, re.DOTALL)
    if not match:
        # Recovery path for malformed outputs that contain a JSON object
        # but miss a well-formed <tool_call> wrapper.
        payload = _first_json_object(response)
        if isinstance(payload, dict) and "query" in payload:
            args = {"query": str(payload.get("query", "")).strip()}
            if "topn" in payload:
                args["topn"] = payload.get("topn")
            return "browser.search", args, True
        return None, None, False
    raw = match.group(1)
    name, args = _parse_xml_tool_call(raw)
    if name is None:
        # Compatibility fallback: JSON tool-call payload inside <tool_call>...</tool_call>
        payload = _first_json_object(raw.strip())
        if isinstance(payload, dict):
            n = payload.get("name")
            if isinstance(n, str) and n.strip():
                a = payload.get("arguments", {})
                if not isinstance(a, dict):
                    a = {}
                return n.strip(), a, False
            if "query" in payload:
                a = {"query": str(payload.get("query", "")).strip()}
                if "topn" in payload:
                    a["topn"] = payload.get("topn")
                return "browser.search", a, True
        return None, None, True
    return name, args, False


def parse_all_tool_calls(response: str) -> list[tuple[str, dict]]:
    result = []
    for match in re.finditer(r"<tool_call>(.*?)</tool_call>", response, re.DOTALL):
        raw = match.group(1)
        name, args = _parse_xml_tool_call(raw)
        if name:
            result.append((name, args))
            continue
        payload = _first_json_object(raw.strip())
        if payload is None:
            continue
        if isinstance(payload, dict):
            n = payload.get("name")
            if isinstance(n, str) and n.strip():
                a = payload.get("arguments", {})
                if not isinstance(a, dict):
                    a = {}
                result.append((n.strip(), a))
            elif "query" in payload:
                a = {"query": str(payload.get("query", "")).strip()}
                if "topn" in payload:
                    a["topn"] = payload.get("topn")
                result.append(("browser.search", a))
    return result


# ---------------------------------------------------------------------------
# Response text utilities
# ---------------------------------------------------------------------------

def sanitize_response_for_tool_parsing(response: str) -> str:
    """Remove chat-template control tokens that can pollute tool-call parsing."""
    if not isinstance(response, str):
        return str(response)
    cleaned = response
    cleaned = re.sub(r"<\|im_start\|>", " ", cleaned)
    cleaned = re.sub(r"<\|im_end\|>", " ", cleaned)
    cleaned = re.sub(r"<\|endoftext\|>", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def split_thinking_and_content(response: str) -> tuple[str, str]:
    think_match = re.match(r"\s*<think>(.*?)</think>\s*(.*)", response, re.DOTALL)
    if think_match:
        return think_match.group(1).strip(), think_match.group(2).strip()
    return "", response.strip()


def truncate_at_first_closed_answer(resp: str) -> tuple[str, bool]:
    m = re.search(r"Exact Answer\s*:.*?(?:\n|$)", resp, re.IGNORECASE)
    if m:
        return resp[: m.end()], True
    m = re.search(r"\\boxed\{[^}]+\}", resp)
    if m:
        return resp[: m.end()], True
    m = re.search(r"<answer>.*?</answer>", resp, re.DOTALL)
    if m:
        return resp[: m.end()], True
    return resp, False


def extract_exact_answer(response: str) -> str:
    m = re.search(r"Exact Answer\s*:\s*\\boxed\{([^}]+)\}", response, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"Exact Answer\s*:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
    if m:
        val = m.group(1).strip()
        inner = re.match(r"\\boxed\{([^}]+)\}", val)
        if inner:
            return inner.group(1).strip()
        answer_inner = re.match(r"<answer>(.*?)</answer>", val, re.DOTALL)
        if answer_inner:
            return answer_inner.group(1).strip()
        return val
    m = re.search(r"\\boxed\{([^}]+)\}", response)
    if m:
        return m.group(1).strip()
    m = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    return ""


def has_valid_format(response: str) -> bool:
    return bool(
        re.search(r"Exact Answer\s*:", response, re.IGNORECASE)
        or re.search(r"\\boxed\{[^}]+\}", response)
        or re.search(r"<answer>.+?</answer>", response, re.DOTALL)
    )
