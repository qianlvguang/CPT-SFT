#!/usr/bin/env python3
"""Source-agnostic converter: transforms standard SFT JSONL into RL (prompt + solution) JSONL."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def convert_sft_record_to_rl(row: dict[str, Any]) -> dict[str, Any]:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        raise ValueError("SFT record must have at least 2 messages (prompt + final assistant)")
    last = msgs[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant":
        raise ValueError("Final message in SFT record must have role='assistant'")
    solution = last.get("content")
    if not isinstance(solution, str) or not solution.strip():
        raise ValueError("Final assistant content must be a non-empty string")
    if "<image>" in solution:
        raise ValueError("Final assistant solution must not contain <image> placeholders")

    prompt_msgs = msgs[:-1]
    if not any(isinstance(m, dict) and m.get("role") == "user" for m in prompt_msgs):
        raise ValueError("Prompt messages before final assistant must include at least one role='user'")

    images = row.get("images") or []
    prompt_img_ph = sum(str(m.get("content", "")).count("<image>") for m in prompt_msgs if isinstance(m, dict))
    if prompt_img_ph != len(images):
        raise ValueError(f"Prompt <image> count ({prompt_img_ph}) != len(images) ({len(images)})")

    out: dict[str, Any] = {
        "messages": prompt_msgs,
        "solution": solution,
    }
    for key in ("images", "sample_id", "id", "group_id", "channel", "meta"):
        if key in row and row[key] is not None:
            out[key] = row[key]
    return out


def convert_sft_jsonl_to_rl(input_paths: list[Path], output_path: Path) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    converted = 0
    channels: Counter[str] = Counter()

    with tmp_path.open("w", encoding="utf-8") as out_f:
        for in_path in input_paths:
            with in_path.open("r", encoding="utf-8") as in_f:
                for line_no, raw in enumerate(in_f, start=1):
                    s = raw.strip()
                    if not s:
                        continue
                    row = json.loads(s)
                    rl_row = convert_sft_record_to_rl(row)
                    channels[str(rl_row.get("channel") or "default")] += 1
                    out_f.write(json.dumps(rl_row, ensure_ascii=False) + "\n")
                    converted += 1
    tmp_path.replace(output_path)
    return {
        "ok": True,
        "converted": converted,
        "output_path": str(output_path),
        "channels": dict(channels),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert standard SFT JSONL into RL (prompt + solution) JSONL.")
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = convert_sft_jsonl_to_rl(args.input, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
