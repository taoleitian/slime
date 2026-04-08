import json
from collections.abc import Mapping, Sequence
from typing import Any

_ROLE_ALIASES = {
    "assistant": "assistant",
    "bot": "assistant",
    "function": "tool",
    "gpt": "assistant",
    "human": "user",
    "model": "assistant",
    "observation": "tool",
    "system": "system",
    "tool": "tool",
    "user": "user",
    "developer": "system",
}


def _normalize_role(role: Any) -> str:
    if role is None:
        return "user"
    role_str = str(role).strip().lower()
    return _ROLE_ALIASES.get(role_str, role_str or "user")


def _extract_content(message: Mapping[str, Any]) -> Any:
    for key in ("content", "value", "text", "message"):
        if key in message:
            return message[key]
    return None


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (int, float, bool)):
        return str(content)
    if isinstance(content, Mapping):
        if "text" in content:
            return str(content.get("text", ""))
        if "content" in content:
            return _stringify_content(content.get("content"))
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        pieces: list[str] = []
        for block in content:
            if isinstance(block, str):
                pieces.append(block)
                continue

            if isinstance(block, Mapping):
                block_type = str(block.get("type", "")).lower()
                if block_type in {"text", "input_text"} and "text" in block:
                    pieces.append(str(block.get("text", "")))
                elif block_type in {"image", "image_url", "input_image"}:
                    pieces.append("<image>")
                elif block_type in {"video", "input_video"}:
                    pieces.append("<video>")
                elif block_type in {"audio", "input_audio"}:
                    pieces.append("<audio>")
                elif "text" in block:
                    pieces.append(str(block.get("text", "")))
                elif "content" in block:
                    pieces.append(_stringify_content(block.get("content")))
                elif block_type:
                    pieces.append(f"<{block_type}>")
                else:
                    pieces.append(json.dumps(dict(block), ensure_ascii=False))
            else:
                pieces.append(str(block))
        return "".join(pieces)

    return str(content)


def normalize_messages_for_sft_prompt(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """
    Normalize incoming chat messages into a stable `{role, content}` schema for SFT.
    Accepts OpenAI-style (`role/content`), ShareGPT-style (`from/value`), or plain strings.
    """
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        raise ValueError(f"messages must be a sequence of chat messages, got {type(messages).__name__}")

    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(messages):
        if isinstance(raw, str):
            normalized.append({"role": "user" if idx % 2 == 0 else "assistant", "content": raw})
            continue

        if not isinstance(raw, Mapping):
            raise ValueError(
                "Each chat message must be a string or mapping. "
                f"Found {type(raw).__name__} at index {idx}."
            )

        role = _normalize_role(raw.get("role", raw.get("from", raw.get("speaker"))))
        content = _extract_content(raw)
        if content is None:
            content = ""

        # Keep multimodal list content as-is for processor paths; normalize scalar values to strings.
        if not isinstance(content, (str, Mapping, Sequence)) or isinstance(content, (bytes, bytearray)):
            content = str(content)
        if isinstance(content, Mapping):
            content = _stringify_content(content)

        message: dict[str, Any] = {"role": role, "content": content}
        for optional_key in ("name", "tool_call_id", "tool_calls", "step_loss_mask"):
            if optional_key in raw:
                message[optional_key] = raw[optional_key]
        normalized.append(message)

    return normalized


def normalize_messages_for_string_chat_template(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """
    Convert message content to string form for templates that don't support multimodal blocks.
    """
    normalized = normalize_messages_for_sft_prompt(messages)
    rendered: list[dict[str, Any]] = []
    for message in normalized:
        new_message = dict(message)
        new_message["content"] = _stringify_content(message.get("content"))
        rendered.append(new_message)
    return rendered

