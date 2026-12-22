"""Pure-stdlib multimodal OpenAI-compatible client for Mistral 5 Nano."""
from __future__ import annotations

import base64
import copy
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_MODES = ("no_think", "effort_low", "effort_high", "effort_max")
NOTHINK_STRATEGIES = (
    "auto",
    "think_chunk_prefill",
    "think_chunk_space_prefill",
    "reasoning_content_prefill",
    "server_patch",
    "raw_tag_prefill",
)
# raw_tag_prefill is intentionally excluded from auto because mistral-common
# encodes plain "[THINK][/THINK]" strings as literal ASCII text tokens.
AUTO_STRATEGY_ORDER = (
    "think_chunk_prefill",
    "think_chunk_space_prefill",
    "reasoning_content_prefill",
    "server_patch",
)

_MODE_TO_EFFORT = {
    "effort_low": "low",
    "effort_high": "high",
    "effort_max": "max",
}

_THINK_BLOCK_RE = re.compile(r"\[THINK\](.*?)\[/THINK\]|<think>(.*?)</think>", re.S)
_UNCLOSED_THINK_RE = re.compile(r"\[THINK\](.*)$|<think>(.*)$", re.S)


def normalize_chat_completions_url(base_url: str) -> str:
    """Normalize either http://host:port or http://host:port/v1 to /v1/chat/completions."""
    stripped = base_url.rstrip("/")
    if stripped.endswith("/chat/completions"):
        return stripped
    if stripped.endswith("/v1"):
        return stripped + "/chat/completions"
    return stripped + "/v1/chat/completions"


def normalize_tokenize_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    if stripped.endswith("/chat/completions"):
        stripped = stripped[: -len("/chat/completions")]
    if stripped.endswith("/v1"):
        stripped = stripped[: -len("/v1")]
    return stripped + "/tokenize"


def detect_image_mime(data: bytes, path: Path) -> str:
    """Detect image MIME type from magic bytes with extension fallback. Rejects SVG."""
    if path.suffix.lower() == ".svg":
        raise ValueError(f"Unsupported SVG image (rasterize first): {path}")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    ext_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    mime = ext_map.get(path.suffix.lower())
    if mime:
        return mime
    raise ValueError(f"Could not determine supported MIME type for image: {path}")


def encode_image_data_url(path: Path) -> str:
    """Read an image file and encode it as a base64 data URL (pure stdlib)."""
    p = Path(path)
    if p.suffix.lower() == ".svg":
        raise ValueError(f"Unsupported SVG image (rasterize first): {p}")
    if not p.exists() or not p.is_file():
        raise ValueError(f"Image file missing: {p}")
    data = p.read_bytes()
    mime = detect_image_mime(data, p)
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_messages(
    prompt: str | None = None,
    *,
    image_paths: list[Path | str] | None = None,
    system_prompt: str | None = None,
    raw_messages: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI chat messages with optional multimodal base64 image parts."""
    if raw_messages is not None:
        msgs = copy.deepcopy(raw_messages)
        if system_prompt and (not msgs or msgs[0].get("role") != "system"):
            msgs.insert(0, {"role": "system", "content": system_prompt})
        return msgs

    if prompt is None:
        raise ValueError("Either prompt or raw_messages must be provided")

    imgs = [Path(p) for p in (image_paths or [])]
    if imgs:
        parts: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": encode_image_data_url(p)}}
            for p in imgs
        ]
        parts.append({"type": "text", "text": prompt})
        content: Any = parts
    else:
        content = prompt

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})
    return messages


def build_payload(
    messages: list[dict[str, Any]],
    *,
    model: str,
    mode: str = "no_think",
    nothink_strategy: str = "think_chunk_prefill",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    top_p: float | None = None,
    min_p: float | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a /v1/chat/completions payload for Mistral 5 Nano."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
    if mode == "no_think" and nothink_strategy not in NOTHINK_STRATEGIES:
        raise ValueError(
            f"Unsupported nothink_strategy {nothink_strategy!r}; "
            f"expected one of {NOTHINK_STRATEGIES}"
        )
    if mode == "no_think" and nothink_strategy == "auto":
        nothink_strategy = AUTO_STRATEGY_ORDER[0]

    msgs = copy.deepcopy(messages)
    payload: dict[str, Any] = {
        "model": model,
        "messages": msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if min_p is not None:
        payload["min_p"] = min_p

    if mode in _MODE_TO_EFFORT:
        payload["reasoning_effort"] = _MODE_TO_EFFORT[mode]
    else:
        if nothink_strategy == "think_chunk_prefill":
            msgs.append(
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "", "closed": True}],
                }
            )
            payload["reasoning_effort"] = "low"
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        elif nothink_strategy == "think_chunk_space_prefill":
            msgs.append(
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "\n", "closed": True}],
                }
            )
            payload["reasoning_effort"] = "low"
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        elif nothink_strategy == "reasoning_content_prefill":
            msgs.append({"role": "assistant", "reasoning_content": "", "content": ""})
            payload["reasoning_effort"] = "low"
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        elif nothink_strategy == "server_patch":
            payload["reasoning_effort"] = "none"
        elif nothink_strategy == "raw_tag_prefill":
            msgs.append({"role": "assistant", "content": "[THINK][/THINK]"})
            payload["reasoning_effort"] = "low"
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False

    if extra_body:
        payload.update(extra_body)
    return payload


def strip_thinking_tags(text: str) -> tuple[str, str]:
    """Extract and strip [THINK]...[/THINK] and <think>...</think> blocks."""
    extracted: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1) if match.group(1) is not None else (match.group(2) or "")
        if inner:
            extracted.append(inner.strip())
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, text or "")

    # Handle stray closing tags from prefill boundaries
    if "[/THINK]" in cleaned:
        before, after = cleaned.split("[/THINK]", 1)
        if before.strip():
            extracted.append(before.strip())
        cleaned = after
    if "</think>" in cleaned:
        before, after = cleaned.split("</think>", 1)
        if before.strip():
            extracted.append(before.strip())
        cleaned = after

    unclosed = _UNCLOSED_THINK_RE.search(cleaned)
    if unclosed:
        tail = unclosed.group(1) if unclosed.group(1) is not None else (unclosed.group(2) or "")
        if tail.strip():
            extracted.append(tail.strip())
        cleaned = cleaned[: unclosed.start()]

    return cleaned.strip(), "\n".join(x for x in extracted if x)


@dataclass
class MistralResponse:
    clean_content: str
    raw_content: str
    reasoning: str
    mode: str
    strategy_used: str
    reasoning_effort_sent: str
    thinking_leaked: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    latency_ms: float
    finish_reason: str | None
    raw_response: dict[str, Any]


def _extract_usage_int(usage: dict[str, Any], *keys: str) -> int | None:
    cur: Any = usage
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return int(cur) if isinstance(cur, int) and not isinstance(cur, bool) else None


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    timeout: int,
) -> tuple[dict[str, Any], float]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise MistralHTTPError(exc.code, body[:600], url) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return data, elapsed_ms


class MistralHTTPError(RuntimeError):
    def __init__(self, status: int, body: str, url: str) -> None:
        self.status = status
        self.body = body
        self.url = url
        super().__init__(f"HTTP {status} calling {url}: {body}")


def parse_response(
    data: dict[str, Any],
    *,
    mode: str,
    strategy_used: str,
    reasoning_effort_sent: str,
    latency_ms: float,
) -> MistralResponse:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    raw_content = message.get("content") or ""
    if not isinstance(raw_content, str):
        raw_content = json.dumps(raw_content, ensure_ascii=False)

    api_reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not isinstance(api_reasoning, str):
        api_reasoning = json.dumps(api_reasoning, ensure_ascii=False)

    clean_content, inline_reasoning = strip_thinking_tags(raw_content)
    reasoning_parts = [p for p in (api_reasoning.strip(), inline_reasoning.strip()) if p]
    reasoning = "\n".join(reasoning_parts)

    usage = data.get("usage") or {}
    prompt_tokens = _extract_usage_int(usage, "prompt_tokens")
    completion_tokens = _extract_usage_int(usage, "completion_tokens")
    reasoning_tokens = _extract_usage_int(
        usage, "completion_tokens_details", "reasoning_tokens"
    )

    thinking_leaked = (mode == "no_think") and bool(
        reasoning.strip()
        or (reasoning_tokens is not None and reasoning_tokens > 0)
        or "[THINK]" in raw_content
        or "[/THINK]" in raw_content
        or "<think>" in raw_content
        or "</think>" in raw_content
    )

    return MistralResponse(
        clean_content=clean_content,
        raw_content=raw_content,
        reasoning=reasoning,
        mode=mode,
        strategy_used=strategy_used,
        reasoning_effort_sent=reasoning_effort_sent,
        thinking_leaked=thinking_leaked,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        latency_ms=round(latency_ms, 2),
        finish_reason=choice.get("finish_reason"),
        raw_response=data,
    )


class Mistral5Client:
    """Reusable client that caches the resolved no_think strategy for auto mode."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001/v1",
        *,
        api_key: str = "",
        model: str = "mistral5-nano",
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url
        self.chat_url = normalize_chat_completions_url(base_url)
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._resolved_nothink_strategy: str | None = None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def call(
        self,
        prompt: str | None = None,
        *,
        image_paths: list[Path | str] | None = None,
        system_prompt: str | None = None,
        raw_messages: list[dict[str, Any]] | None = None,
        mode: str = "no_think",
        nothink_strategy: str = "auto",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_p: float | None = None,
        min_p: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> MistralResponse:
        messages = build_messages(
            prompt,
            image_paths=image_paths,
            system_prompt=system_prompt,
            raw_messages=raw_messages,
        )
        headers = self._headers()

        if mode != "no_think":
            payload = build_payload(
                messages,
                model=self.model,
                mode=mode,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                min_p=min_p,
                extra_body=extra_body,
            )
            data, latency_ms = _post_json(
                self.chat_url, payload, headers=headers, timeout=self.timeout
            )
            return parse_response(
                data,
                mode=mode,
                strategy_used="official",
                reasoning_effort_sent=str(payload.get("reasoning_effort", "")),
                latency_ms=latency_ms,
            )

        if nothink_strategy == "auto":
            if self._resolved_nothink_strategy is not None:
                candidates = (self._resolved_nothink_strategy,)
            else:
                candidates = AUTO_STRATEGY_ORDER
        else:
            candidates = (nothink_strategy,)

        last_err: Exception | None = None
        for strat in candidates:
            payload = build_payload(
                messages,
                model=self.model,
                mode="no_think",
                nothink_strategy=strat,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                min_p=min_p,
                extra_body=extra_body,
            )
            try:
                data, latency_ms = _post_json(
                    self.chat_url, payload, headers=headers, timeout=self.timeout
                )
            except MistralHTTPError as exc:
                last_err = exc
                if nothink_strategy == "auto" and exc.status in (400, 422):
                    continue
                raise
            if nothink_strategy == "auto":
                self._resolved_nothink_strategy = strat
            return parse_response(
                data,
                mode="no_think",
                strategy_used=strat,
                reasoning_effort_sent=str(payload.get("reasoning_effort", "")),
                latency_ms=latency_ms,
            )

        assert last_err is not None
        raise last_err


def call_mistral5_nano(
    prompt: str | None = None,
    *,
    base_url: str = "http://127.0.0.1:8001/v1",
    api_key: str = "",
    model: str = "mistral5-nano",
    image_paths: list[Path | str] | None = None,
    system_prompt: str | None = None,
    raw_messages: list[dict[str, Any]] | None = None,
    mode: str = "no_think",
    nothink_strategy: str = "auto",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    top_p: float | None = None,
    min_p: float | None = None,
    timeout: int = 120,
    extra_body: dict[str, Any] | None = None,
) -> MistralResponse:
    """One-shot helper wrapping Mistral5Client.call()."""
    client = Mistral5Client(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout,
    )
    return client.call(
        prompt,
        image_paths=image_paths,
        system_prompt=system_prompt,
        raw_messages=raw_messages,
        mode=mode,
        nothink_strategy=nothink_strategy,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        min_p=min_p,
        extra_body=extra_body,
    )
