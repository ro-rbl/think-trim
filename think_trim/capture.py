"""Optional Ollama /api/chat batch capture helper (stdlib only)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_SECONDS = 120.0

Opener = Callable[[urllib.request.Request, float], Any]


def resolve_ollama_host(host: str | None = None) -> str:
    """Resolve the Ollama base URL from explicit flag, OLLAMA_HOST, or default."""
    raw = host if (host is not None and host.strip()) else os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
    resolved = raw.strip() or DEFAULT_OLLAMA_HOST
    if not resolved.startswith(("http://", "https://")):
        resolved = f"http://{resolved}"
    return resolved.rstrip("/")


def load_prompts_file(path: str | Path) -> list[dict[str, str]]:
    """Load prompts from .txt, .json, or .jsonl into ``[{task_id, prompt}]``."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Prompts file does not exist: {file_path}")

    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()
    items: list[dict[str, str]] = []

    def _normalize(obj: Any, idx: int) -> dict[str, str] | None:
        if isinstance(obj, str):
            val = obj.strip()
            return {"task_id": f"prompt_{idx + 1}", "prompt": val} if val else None
        if isinstance(obj, dict):
            prompt_val = obj.get("prompt") or obj.get("text") or obj.get("question") or ""
            if not isinstance(prompt_val, str) or not prompt_val.strip():
                return None
            tid = obj.get("task_id") or obj.get("id") or f"prompt_{idx + 1}"
            return {"task_id": str(tid), "prompt": prompt_val.strip()}
        return None

    if suffix == ".jsonl":
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{line_no}: invalid JSON ({exc.msg})") from exc
            norm = _normalize(parsed, len(items))
            if norm is not None:
                items.append(norm)
        return items

    if suffix == ".json":
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError(f"{file_path}: expected a JSON list of prompts")
        for entry in parsed:
            norm = _normalize(entry, len(items))
            if norm is not None:
                items.append(norm)
        return items

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        items.append({"task_id": f"prompt_{len(items) + 1}", "prompt": line})
    return items


def _default_opener(req: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(req, timeout=timeout)


def _post_json(url: str, payload: dict[str, Any], timeout: float, opener: Opener) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener(req, timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read()
        return raw.decode("utf-8", errors="replace") if raw else ""
    except Exception:
        return ""


def capture_prompts(
    model: str,
    prompts: Sequence[str | dict[str, Any]],
    out_path: str | Path,
    *,
    host: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    think: bool = True,
    num_predict: int | None = None,
    temperature: float | None = None,
    system: str | None = None,
    opener: Opener | None = None,
) -> list[dict[str, Any]]:
    """Send prompts to Ollama /api/chat and append records to ``out_path`` with fsync."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    base_url = resolve_ollama_host(host)
    endpoint = f"{base_url}/api/chat"
    call_open = opener or _default_opener

    output_file = Path(out_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    use_think = think

    with output_file.open("a", encoding="utf-8") as handle:
        for idx, entry in enumerate(prompts):
            if isinstance(entry, str):
                task_id = f"prompt_{idx + 1}"
                prompt_text = entry
            else:
                task_id = str(entry.get("task_id") or entry.get("id") or f"prompt_{idx + 1}")
                prompt_text = str(entry.get("prompt") or entry.get("text") or "")

            messages: list[dict[str, str]] = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt_text})

            options: dict[str, Any] = {}
            if num_predict is not None:
                options["num_predict"] = num_predict
            if temperature is not None:
                options["temperature"] = temperature

            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
            }
            if use_think:
                payload["think"] = True
            if options:
                payload["options"] = options

            sent_with_think = use_think
            try:
                response = _post_json(endpoint, payload, timeout=timeout, opener=call_open)
            except urllib.error.HTTPError as exc:
                err_body = _read_http_error_body(exc)
                if exc.code == 400 and "think" in payload and "think" in err_body.lower():
                    exc.close()
                    payload.pop("think", None)
                    use_think = False
                    sent_with_think = False
                    response = _post_json(endpoint, payload, timeout=timeout, opener=call_open)
                else:
                    raise

            record = {
                "task_id": task_id,
                "model": response.get("model", model),
                "prompt": prompt_text,
                "message": response.get("message", {}),
                "done_reason": response.get("done_reason"),
                "eval_count": response.get("eval_count"),
                "prompt_eval_count": response.get("prompt_eval_count"),
                "total_duration": response.get("total_duration"),
                "think_enabled": sent_with_think,
                "captured_at": datetime.now(timezone.utc).isoformat(),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            results.append(record)

    return results
