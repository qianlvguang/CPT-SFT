#!/usr/bin/env python3
"""Diagnostic probe verifying no_think strategies & vision support on Mistral 5 Nano."""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mistral5_client import (  # noqa: E402
    Mistral5Client,
    MistralHTTPError,
    encode_image_data_url,
    normalize_tokenize_url,
)

PROBE_ORDER = (
    ("no_think", "server_patch"),
    ("no_think", "think_chunk_prefill"),
    ("no_think", "think_chunk_space_prefill"),
    ("no_think", "reasoning_content_prefill"),
    ("no_think", "raw_tag_prefill"),
    ("effort_low", "official"),
)

TEXT_PROMPT = "请直接输出数字 42，不要任何解释。"
VISION_PROMPT = "这张图片的主色调是什么颜色？仅输出两个中文字。"


def make_solid_png(
    width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (220, 30, 30)
) -> bytes:
    """Create a valid solid-color RGB PNG in memory using only stdlib."""
    r, g, b = rgb
    raw_row = b"\x00" + bytes((r, g, b)) * width
    raw_data = raw_row * height

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_data))
        + _chunk(b"IEND", b"")
    )


def _try_tokenize(api_base: str, api_key: str, model: str, timeout: int) -> dict[str, Any]:
    url = normalize_tokenize_url(api_base)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": TEXT_PROMPT},
            {"role": "assistant", "content": "[THINK][/THINK]"},
        ],
        "add_generation_prompt": False,
        "continue_final_message": True,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=min(timeout, 30)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tokens = data.get("tokens") or []
        return {
            "available": True,
            "count": len(tokens),
            "tail_tokens": tokens[-8:],
        }
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"available": False, "reason": str(exc)[:160]}


def _format_cell(val: Any, width: int) -> str:
    s = str(val).replace("\n", " ")
    if len(s) > width:
        return s[: width - 1] + "…"
    return s.ljust(width)


def run_probe(
    *,
    api_base: str,
    api_key: str = "",
    model: str = "mistral5-nano",
    image_path: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    client = Mistral5Client(base_url=api_base, api_key=api_key, model=model, timeout=timeout)

    if image_path:
        data_url = encode_image_data_url(Path(image_path))
        image_source = image_path
    else:
        png_bytes = make_solid_png()
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        image_source = "generated_red_64x64.png"

    tokenize_info = _try_tokenize(api_base, api_key, model, timeout)
    results: list[dict[str, Any]] = []

    for mode, strat in PROBE_ORDER:
        entry: dict[str, Any] = {
            "mode": mode,
            "strategy": strat,
            "http_ok": False,
            "text_0think_ok": False,
            "vision_ok": False,
            "reasoning_chars": 0,
            "completion_tokens": None,
            "latency_ms": None,
            "text_sample": "",
            "vision_sample": "",
            "error": None,
            "verdict": "FAIL",
        }
        try:
            t_resp = client.call(
                TEXT_PROMPT,
                mode=mode,
                nothink_strategy=strat if mode == "no_think" else "auto",
                temperature=0.0,
                max_tokens=128,
            )
            vision_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": VISION_PROMPT},
                    ],
                }
            ]
            v_resp = client.call(
                raw_messages=vision_messages,
                mode=mode,
                nothink_strategy=strat if mode == "no_think" else "auto",
                temperature=0.0,
                max_tokens=128,
            )

            entry["http_ok"] = True
            entry["text_sample"] = t_resp.clean_content[:40]
            entry["vision_sample"] = v_resp.clean_content[:40]
            entry["reasoning_chars"] = len(t_resp.reasoning) + len(v_resp.reasoning)
            entry["completion_tokens"] = (
                (t_resp.completion_tokens or 0) + (v_resp.completion_tokens or 0)
            )
            entry["latency_ms"] = round((t_resp.latency_ms + v_resp.latency_ms) / 2.0, 1)

            if mode == "no_think":
                entry["text_0think_ok"] = bool(t_resp.clean_content) and not t_resp.thinking_leaked
                entry["vision_ok"] = bool(v_resp.clean_content) and not v_resp.thinking_leaked
                if entry["text_0think_ok"] and entry["vision_ok"]:
                    entry["verdict"] = (
                        "PASS_RISKY_RAW" if strat == "raw_tag_prefill" else "PASS"
                    )
                else:
                    entry["verdict"] = "LEAK"
            else:
                entry["text_0think_ok"] = bool(t_resp.clean_content)
                entry["vision_ok"] = bool(v_resp.clean_content)
                entry["verdict"] = "BASELINE"
        except MistralHTTPError as exc:
            entry["error"] = f"HTTP {exc.status}: {exc.body[:120]}"
            entry["verdict"] = f"HTTP_{exc.status}"
        except Exception as exc:
            entry["error"] = str(exc)[:160]
            entry["verdict"] = "ERROR"

        results.append(entry)

    preferred = [
        r
        for r in results
        if r["mode"] == "no_think" and r["verdict"] == "PASS"
    ]
    recommended_strategy = preferred[0]["strategy"] if preferred else None

    return {
        "api_base": api_base,
        "model": model,
        "image_source": image_source,
        "tokenize_probe": tokenize_info,
        "results": results,
        "recommended_strategy": recommended_strategy,
    }


def print_report(report: dict[str, Any]) -> None:
    print(f"Probe target: {report['api_base']}  model={report['model']}  image={report['image_source']}")
    tok = report["tokenize_probe"]
    if tok.get("available"):
        print(f"/tokenize check: available (count={tok['count']}, tail={tok['tail_tokens']})")
    else:
        print(f"/tokenize check: skipped ({tok.get('reason', 'unavailable')})")
    print()

    cols = [
        ("strategy", 26),
        ("http", 5),
        ("txt0", 5),
        ("vis", 5),
        ("r_chr", 6),
        ("tok", 5),
        ("ms", 7),
        ("verdict", 14),
        ("sample", 20),
    ]
    header = " | ".join(_format_cell(name, w) for name, w in cols)
    print(header)
    print("-+-".join("-" * w for _, w in cols))
    for r in report["results"]:
        label = r["strategy"] if r["mode"] == "no_think" else f"{r['mode']}"
        row = [
            (label, 26),
            ("yes" if r["http_ok"] else "no", 5),
            ("yes" if r["text_0think_ok"] else "no", 5),
            ("yes" if r["vision_ok"] else "no", 5),
            (r["reasoning_chars"], 6),
            (r["completion_tokens"] if r["completion_tokens"] is not None else "-", 5),
            (r["latency_ms"] if r["latency_ms"] is not None else "-", 7),
            (r["verdict"], 14),
            (r["text_sample"] or (r["error"] or ""), 20),
        ]
        print(" | ".join(_format_cell(v, w) for v, w in row))

    print()
    rec = report.get("recommended_strategy")
    if rec:
        print(f"Recommended: --nothink-strategy {rec}")
        print(
            f"Example: python3 tools/mistral5_eval_runner.py --dataset <eval.jsonl> "
            f"--output-dir <out> --api-base {report['api_base']} --model {report['model']} "
            f"--modes no_think,effort_low --nothink-strategy {rec}"
        )
    else:
        print(
            "No client-side no_think strategy passed cleanly. "
            "Relaunch serve_mistral5_nano.sh with ENABLE_NOTHINK_PATCH=1 and re-run this probe."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe Mistral 5 Nano no-think strategies")
    parser.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="mistral5-nano")
    parser.add_argument("--image", default=None, help="Optional local PNG/JPG image path")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--json-out", default=None, help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    report = run_probe(
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        image_path=args.image,
        timeout=args.timeout,
    )
    print_report(report)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
