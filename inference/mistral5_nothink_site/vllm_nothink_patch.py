"""Opt-in runtime hook for vLLM + mistral-common to support true no-thinking mode.

When enabled via MISTRAL5_NOTHINK_PATCH=1:
- Accepts reasoning_effort in {"none", "off", "no_think", "nothink", "disabled"}
  and/or chat_template_kwargs={"enable_thinking": False} / no_think=True.
- Rewrites reasoning_effort to "low" and strips unsupported Qwen-style
  chat_template_kwargs before mistral-common validation.
- Uses a contextvars.ContextVar so concurrent async requests never cross-leak.
- Appends genuine [THINK] + [/THINK] control token IDs after MistralTokenizer
  encodes the prompt (leaving multimodal image tensors/metadata untouched).
"""
from __future__ import annotations

import contextvars
import functools
import importlib
import inspect
import os
import sys
import weakref
from typing import Any

NOTHINK_EFFORT_VALUES = frozenset({"none", "off", "no_think", "nothink", "disabled"})
STRIP_TEMPLATE_KWARGS = frozenset({"enable_thinking", "no_think"})

_FORCE_NOTHINK_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "mistral5_force_nothink", default=False
)
_THINK_ID_CACHE: weakref.WeakKeyDictionary[Any, tuple[int, int] | None] = (
    weakref.WeakKeyDictionary()
)
_INSTALLED = False


def _log(msg: str) -> None:
    print(f"[mistral5-nothink] {msg}", file=sys.stderr)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _set_field(obj: Any, name: str, value: Any) -> bool:
    if isinstance(obj, dict):
        obj[name] = value
        return True
    try:
        setattr(obj, name, value)
        return True
    except Exception:
        return False


def should_force_nothink(request: Any) -> bool:
    """Return True if the request asks to disable thinking."""
    effort = _get_field(request, "reasoning_effort")
    if isinstance(effort, str) and effort.strip().lower() in NOTHINK_EFFORT_VALUES:
        return True

    kwargs = _get_field(request, "chat_template_kwargs")
    if isinstance(kwargs, dict):
        if kwargs.get("enable_thinking") is False:
            return True
        if kwargs.get("no_think") is True:
            return True

    if _get_field(request, "no_think") is True:
        return True

    return False


def sanitize_request_for_mistral(request: Any) -> bool:
    """Sanitize request fields in-place for mistral-common compatibility.

    Returns True when the request should be executed in forced no-think mode.
    """
    force = should_force_nothink(request)
    effort = _get_field(request, "reasoning_effort")
    if isinstance(effort, str) and effort.strip().lower() in NOTHINK_EFFORT_VALUES:
        _set_field(request, "reasoning_effort", "low")

    kwargs = _get_field(request, "chat_template_kwargs")
    if isinstance(kwargs, dict):
        cleaned = {k: v for k, v in kwargs.items() if k not in STRIP_TEMPLATE_KWARGS}
        if len(cleaned) != len(kwargs):
            _set_field(request, "chat_template_kwargs", cleaned or None)

    return force


def _extract_valid_int(val: Any, unk_id: int | None = None) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    if val < 0:
        return None
    if unk_id is not None and val == unk_id:
        return None
    return val


def _resolve_think_ids_uncached(tokenizer: Any) -> tuple[int, int] | None:
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if not isinstance(unk_id, int):
        unk_id = None

    # Path 1: mistral-common / Tekkenizer control token lookup across known wrappers
    candidates: list[Any] = [tokenizer]
    for attr_chain in (
        ("mistral", "instruct_tokenizer", "tokenizer"),
        ("instruct_tokenizer", "tokenizer"),
        ("tokenizer",),
        ("_tokenizer",),
    ):
        cur = tokenizer
        for attr in attr_chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            candidates.append(cur)

    for cand in candidates:
        get_ctrl = getattr(cand, "get_control_token", None)
        if callable(get_ctrl):
            try:
                begin_id = _extract_valid_int(get_ctrl("[THINK]"), unk_id)
                end_id = _extract_valid_int(get_ctrl("[/THINK]"), unk_id)
                if begin_id is not None and end_id is not None:
                    return (begin_id, end_id)
            except Exception:
                pass

    # Path 2: SpecialTokens enum/object lookup if exposed
    for cand in candidates:
        special = getattr(cand, "special_tokens", None) or getattr(cand, "SpecialTokens", None)
        if special is not None:
            try:
                begin_tok = getattr(special, "begin_think", None)
                end_tok = getattr(special, "end_think", None)
                get_ctrl = getattr(cand, "get_control_token", None)
                if begin_tok is not None and end_tok is not None and callable(get_ctrl):
                    begin_id = _extract_valid_int(get_ctrl(begin_tok), unk_id)
                    end_id = _extract_valid_int(get_ctrl(end_tok), unk_id)
                    if begin_id is not None and end_id is not None:
                        return (begin_id, end_id)
            except Exception:
                pass

    # Path 3: HuggingFace-style convert_tokens_to_ids / get_vocab
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        try:
            begin_id = _extract_valid_int(conv("[THINK]"), unk_id)
            end_id = _extract_valid_int(conv("[/THINK]"), unk_id)
            if begin_id is not None and end_id is not None:
                return (begin_id, end_id)
        except Exception:
            pass

    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
            if isinstance(vocab, dict):
                begin_id = _extract_valid_int(vocab.get("[THINK]"), unk_id)
                end_id = _extract_valid_int(vocab.get("[/THINK]"), unk_id)
                if begin_id is not None and end_id is not None:
                    return (begin_id, end_id)
        except Exception:
            pass

    return None


def resolve_think_token_ids(tokenizer: Any) -> tuple[int, int] | None:
    """Resolve and cache (begin_think_id, end_think_id) for a tokenizer instance."""
    try:
        if tokenizer in _THINK_ID_CACHE:
            return _THINK_ID_CACHE[tokenizer]
    except TypeError:
        return _resolve_think_ids_uncached(tokenizer)

    ids = _resolve_think_ids_uncached(tokenizer)
    try:
        _THINK_ID_CACHE[tokenizer] = ids
    except TypeError:
        pass
    return ids


def append_empty_think_tokens(
    token_ids: list[int], think_ids: tuple[int, int]
) -> list[int]:
    """Idempotently append [THINK], [/THINK] control token IDs to token_ids."""
    begin_id, end_id = think_ids
    if len(token_ids) >= 2 and token_ids[-2] == begin_id and token_ids[-1] == end_id:
        return list(token_ids)
    return [*token_ids, begin_id, end_id]


def _append_to_tokenized_result(result: Any, think_ids: tuple[int, int]) -> Any:
    """Append empty think tokens to common vLLM / mistral-common return types."""
    if isinstance(result, list) and (not result or isinstance(result[0], int)):
        return append_empty_think_tokens(result, think_ids)

    if isinstance(result, tuple) and result:
        first = result[0]
        if isinstance(first, list) and (not first or isinstance(first[0], int)):
            return (append_empty_think_tokens(first, think_ids), *result[1:])

    tokens = getattr(result, "tokens", None)
    if isinstance(tokens, list) and (not tokens or isinstance(tokens[0], int)):
        new_tokens = append_empty_think_tokens(tokens, think_ids)
        try:
            result.tokens = new_tokens
            return result
        except Exception:
            pass

    return result


def patch_mistral_tokenizer_class(cls: type[Any]) -> bool:
    """Patch a MistralTokenizer class to append [THINK][/THINK] when CTX is set."""
    patched = False
    for method_name in ("apply_chat_template", "encode_chat_completion"):
        orig = getattr(cls, method_name, None)
        if orig is None or getattr(orig, "_mistral5_nothink_patched", False):
            continue

        @functools.wraps(orig)
        def _wrapped(self: Any, *args: Any, __orig: Any = orig, **kwargs: Any) -> Any:
            res = __orig(self, *args, **kwargs)
            if not _FORCE_NOTHINK_CTX.get():
                return res
            think_ids = resolve_think_token_ids(self)
            if think_ids is None:
                _log("warning: could not resolve [THINK]/[/THINK] token IDs on tokenizer")
                return res
            return _append_to_tokenized_result(res, think_ids)

        _wrapped._mistral5_nothink_patched = True  # type: ignore[attr-defined]
        setattr(cls, method_name, _wrapped)
        patched = True

    return patched


def patch_chat_serving_class(cls: type[Any]) -> bool:
    """Patch an OpenAIServingChat class to sanitize requests and set ContextVar."""
    patched = False
    for method_name in ("_preprocess_chat", "create_chat_completion"):
        orig = getattr(cls, method_name, None)
        if orig is None or getattr(orig, "_mistral5_nothink_patched", False):
            continue

        if inspect.iscoroutinefunction(orig):

            @functools.wraps(orig)
            async def _async_wrapped(
                self: Any, *args: Any, __orig: Any = orig, **kwargs: Any
            ) -> Any:
                req = args[0] if args else kwargs.get("request")
                force = sanitize_request_for_mistral(req) if req is not None else False
                if force or _FORCE_NOTHINK_CTX.get():
                    tok = _FORCE_NOTHINK_CTX.set(True)
                    try:
                        return await __orig(self, *args, **kwargs)
                    finally:
                        _FORCE_NOTHINK_CTX.reset(tok)
                return await __orig(self, *args, **kwargs)

            _async_wrapped._mistral5_nothink_patched = True  # type: ignore[attr-defined]
            setattr(cls, method_name, _async_wrapped)
            patched = True
        else:

            @functools.wraps(orig)
            def _sync_wrapped(
                self: Any, *args: Any, __orig: Any = orig, **kwargs: Any
            ) -> Any:
                req = args[0] if args else kwargs.get("request")
                force = sanitize_request_for_mistral(req) if req is not None else False
                if force or _FORCE_NOTHINK_CTX.get():
                    tok = _FORCE_NOTHINK_CTX.set(True)
                    try:
                        return __orig(self, *args, **kwargs)
                    finally:
                        _FORCE_NOTHINK_CTX.reset(tok)
                return __orig(self, *args, **kwargs)

            _sync_wrapped._mistral5_nothink_patched = True  # type: ignore[attr-defined]
            setattr(cls, method_name, _sync_wrapped)
            patched = True

    return patched


def install_vllm_nothink_patch() -> dict[str, bool]:
    """Install runtime patches on known vLLM serving & Mistral tokenizer classes."""
    global _INSTALLED
    report: dict[str, bool] = {}

    serving_modules = (
        "vllm.entrypoints.openai.serving_chat",
        "vllm.entrypoints.openai.chat_completion.serving",
    )
    for mod_name in serving_modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            report[mod_name] = False
            continue
        cls = getattr(mod, "OpenAIServingChat", None)
        if cls is not None:
            ok = patch_chat_serving_class(cls)
            report[f"{mod_name}.OpenAIServingChat"] = ok
            if ok:
                _log(f"patched {mod_name}.OpenAIServingChat")

    tokenizer_modules = (
        "vllm.transformers_utils.tokenizers.mistral",
        "vllm.tokenizers.mistral",
    )
    for mod_name in tokenizer_modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            report[mod_name] = False
            continue
        cls = getattr(mod, "MistralTokenizer", None)
        if cls is not None:
            ok = patch_mistral_tokenizer_class(cls)
            report[f"{mod_name}.MistralTokenizer"] = ok
            if ok:
                _log(f"patched {mod_name}.MistralTokenizer")

    _INSTALLED = True
    return report


if os.environ.get("MISTRAL5_NOTHINK_PATCH") == "1" and not _INSTALLED:
    install_vllm_nothink_patch()
