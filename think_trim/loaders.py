"""Defensive loaders for Ollama, sleep-scale, JSON/JSONL, and <think> traces."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from think_trim.models import TraceRecord

SUPPORTED_EXTENSIONS = {".jsonl", ".json", ".md", ".txt", ".log"}
_CONTAINER_KEYS = ("traces", "records", "results", "items", "data")
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def extract_think_blocks(text: str) -> tuple[str, str, bool]:
    """Extract <think>...</think> blocks (including unclosed trailing <think>).

    Returns ``(thinking, remaining_content, unclosed)``.
    """
    if not text:
        return "", "", False

    thinking_parts: list[str] = []
    content_parts: list[str] = []
    cursor = 0
    unclosed = False

    while cursor < len(text):
        open_match = _THINK_OPEN_RE.search(text, cursor)
        if open_match is None:
            content_parts.append(text[cursor:])
            break

        content_parts.append(text[cursor : open_match.start()])
        close_match = _THINK_CLOSE_RE.search(text, open_match.end())
        if close_match is None:
            thinking_parts.append(text[open_match.end() :].strip())
            unclosed = True
            break

        thinking_parts.append(text[open_match.end() : close_match.start()].strip())
        cursor = close_match.end()

    thinking = "\n\n".join(part for part in thinking_parts if part)
    content = "".join(content_parts).strip()
    return thinking, content, unclosed


def _as_optional_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    return ""


def _as_optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _as_optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _first_str(mapping: dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val != "":
            return val
    return ""


def _record_from_dict(
    obj: dict[str, Any],
    source: str,
    idx: int,
    raw: bool = False,
) -> TraceRecord | None:
    """Convert a JSON object into a TraceRecord, or None if it holds no trace."""
    message = obj.get("message")
    msg_dict = message if isinstance(message, dict) else {}

    thinking = _first_str(msg_dict, ("thinking", "reasoning", "reasoning_content", "thought"))
    if not thinking:
        thinking = _first_str(obj, ("thinking", "reasoning", "reasoning_content", "thought"))

    content = _as_optional_str(msg_dict.get("content"))
    if not content and "content" not in msg_dict:
        content = _first_str(obj, ("content", "response", "output", "answer"))
    if not content and not thinking:
        text_field = _as_optional_str(obj.get("text"))
        if text_field:
            content = text_field

    metadata: dict[str, Any] = {}
    if not thinking and content:
        if _THINK_OPEN_RE.search(content):
            extracted, remainder, unclosed = extract_think_blocks(content)
            thinking = extracted
            content = remainder
            if unclosed:
                metadata["unclosed_think"] = True
        elif raw:
            thinking = content
            content = ""
            metadata["raw"] = True
    elif thinking and _THINK_OPEN_RE.search(thinking):
        extracted, _, unclosed = extract_think_blocks(thinking)
        if extracted or unclosed:
            thinking = extracted
            if unclosed:
                metadata["unclosed_think"] = True

    if not thinking.strip() and not content.strip():
        return None

    trace_id_raw = (
        obj.get("task_id")
        or obj.get("trace_id")
        or obj.get("id")
        or obj.get("prompt_id")
        or obj.get("name")
    )
    if trace_id_raw is not None and str(trace_id_raw).strip():
        trace_id = str(trace_id_raw).strip()
    else:
        stem = Path(source).stem if source and source != "<input>" else "trace"
        trace_id = f"{stem}#{idx + 1}"

    model_raw = obj.get("model") or msg_dict.get("model") or "unknown"
    model = str(model_raw).strip() if str(model_raw).strip() else "unknown"

    done_reason_raw = obj.get("done_reason") or obj.get("finish_reason")
    done_reason = str(done_reason_raw).strip() if isinstance(done_reason_raw, str) and done_reason_raw.strip() else None

    eval_count = _as_optional_int(obj.get("eval_count"))
    if eval_count is None:
        usage = obj.get("usage")
        if isinstance(usage, dict):
            eval_count = _as_optional_int(usage.get("completion_tokens"))

    passed = _as_optional_bool(obj.get("passed"))
    if passed is None and isinstance(obj.get("success"), bool):
        passed = obj["success"]

    return TraceRecord(
        trace_id=trace_id,
        thinking=thinking,
        content=content,
        model=model,
        done_reason=done_reason,
        eval_count=eval_count,
        passed=passed,
        source=source,
        metadata=metadata,
    )


def load_json_obj(
    obj: Any,
    source: str = "<input>",
    idx: int = 0,
    raw: bool = False,
) -> list[TraceRecord]:
    """Load one or more TraceRecords from an already-parsed JSON value."""
    records: list[TraceRecord] = []

    if isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, dict):
                rec = _record_from_dict(item, source=source, idx=idx + i, raw=raw)
                if rec is not None:
                    records.append(rec)
            elif isinstance(item, str) and item.strip():
                records.extend(load_text(item, source=f"{source}#{idx + i + 1}", raw=raw))
        return records

    if isinstance(obj, dict):
        # Check for wrapper lists only if this dict itself doesn't look like a trace.
        has_direct_fields = any(
            k in obj for k in ("message", "thinking", "reasoning", "reasoning_content", "thought", "content", "response", "text")
        )
        if not has_direct_fields:
            for key in _CONTAINER_KEYS:
                nested = obj.get(key)
                if isinstance(nested, list):
                    return load_json_obj(nested, source=source, idx=idx, raw=raw)

        rec = _record_from_dict(obj, source=source, idx=idx, raw=raw)
        if rec is not None:
            records.append(rec)
        return records

    if isinstance(obj, str) and obj.strip():
        return load_text(obj, source=source, raw=raw)

    return records


def load_text(
    text: str,
    source: str = "<input>",
    raw: bool = False,
    warnings: list[str] | None = None,
) -> list[TraceRecord]:
    """Load a trace from plain text or markdown."""
    if not text or not text.strip():
        return []

    stem = Path(source).stem if source and source != "<input>" else "trace"
    if raw:
        return [
            TraceRecord(
                trace_id=stem,
                thinking=text.strip(),
                content="",
                source=source,
                metadata={"raw": True},
            )
        ]

    if _THINK_OPEN_RE.search(text):
        thinking, content, unclosed = extract_think_blocks(text)
        metadata: dict[str, Any] = {}
        if unclosed:
            metadata["unclosed_think"] = True
        return [
            TraceRecord(
                trace_id=stem,
                thinking=thinking,
                content=content,
                source=source,
                metadata=metadata,
            )
        ]

    if warnings is not None:
        warnings.append(f"{source}: no <think> tags found (pass --raw to treat plain text as a reasoning trace)")
    return []


def _load_jsonl_text(
    text: str,
    source: str,
    raw: bool = False,
    warnings: list[str] | None = None,
) -> list[TraceRecord]:
    records: list[TraceRecord] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if warnings is not None:
                warnings.append(f"{source}:{line_no}: skipped malformed JSON line ({exc.msg})")
            continue
        records.extend(load_json_obj(obj, source=source, idx=len(records), raw=raw))
    return records


def load_file(
    path: str | Path,
    raw: bool = False,
    warnings: list[str] | None = None,
) -> list[TraceRecord]:
    """Load traces from a single file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {file_path}")
    if not file_path.is_file():
        raise IsADirectoryError(f"Expected file, got directory: {file_path}")

    source = str(file_path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    suffix = file_path.suffix.lower()

    if raw and suffix not in {".json", ".jsonl"}:
        return load_text(text, source=source, raw=True, warnings=warnings)

    if suffix == ".jsonl":
        return _load_jsonl_text(text, source=source, raw=raw, warnings=warnings)

    if suffix == ".json":
        stripped = text.strip()
        if not stripped:
            return []
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            # Some users name JSONL files with a .json extension.
            jsonl_warnings: list[str] = []
            records = _load_jsonl_text(stripped, source=source, raw=raw, warnings=jsonl_warnings)
            if records:
                if warnings is not None:
                    warnings.extend(jsonl_warnings)
                return records
            raise ValueError(f"{source}: invalid JSON")
        return load_json_obj(obj, source=source, raw=raw)

    # For .md, .txt, .log, or extensionless files, sniff JSON if it starts cleanly, else text.
    stripped = text.lstrip()
    if not raw and (stripped.startswith("{") or stripped.startswith("[")):
        try:
            obj = json.loads(stripped)
            return load_json_obj(obj, source=source, raw=raw)
        except json.JSONDecodeError:
            records = _load_jsonl_text(stripped, source=source, raw=raw)
            if records:
                return records

    return load_text(text, source=source, raw=raw, warnings=warnings)


def load_paths(
    paths: Sequence[str | Path],
    raw: bool = False,
    warnings: list[str] | None = None,
) -> list[TraceRecord]:
    """Load traces from one or more files or directories."""
    all_records: list[TraceRecord] = []
    for item in paths:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_dir():
            files = sorted(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            for file_path in files:
                all_records.extend(load_file(file_path, raw=raw, warnings=warnings))
        else:
            all_records.extend(load_file(path, raw=raw, warnings=warnings))
    return all_records
