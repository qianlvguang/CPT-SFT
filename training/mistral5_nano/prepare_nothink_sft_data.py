#!/usr/bin/env python3
"""Prepare multimodal SFT JSONL mixing no_think (empty [THINK][/THINK]) & effort_low."""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_IMAGE_ROOT = os.environ.get("IMAGE_ROOT", ".")


def _infer_task_type(row: dict[str, Any]) -> str:
    if row.get("task_type"):
        return str(row["task_type"])
    dim = str(row.get("dimension") or "")
    if row.get("answerable") is False or dim == "boundary_abstention":
        return "boundary_abstention"
    if dim in {"entity_recognition", "detail_knowledge", "confusable_disambiguation"}:
        return "knowledge_injection"
    return "instruction_following"


def _resolve_images(
    row: dict[str, Any], image_root: Path, dataset_dir: Path, validate: bool
) -> list[str]:
    raw_imgs: list[str] = []
    for key in ("image_rel_path", "image_path", "image"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            raw_imgs.append(val.strip())
    for key in ("image_paths", "images"):
        val = row.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    raw_imgs.append(item.strip())

    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_imgs:
        if raw in seen:
            continue
        seen.add(raw)
        p = Path(raw)
        if not p.is_absolute():
            cand = image_root / p
            p = cand if cand.exists() else (dataset_dir / p)
        if p.suffix.lower() == ".svg":
            raise ValueError(f"Unsupported SVG image in SFT data: {p}")
        if validate and not p.exists():
            raise ValueError(f"Missing image referenced in SFT data: {p}")
        out.append(str(p))
    return out


def convert_dataset(
    input_path: Path,
    output_path: Path,
    *,
    nothink_ratio: float = 0.80,
    seed: int = 42,
    image_root: Path = Path(DEFAULT_IMAGE_ROOT),
    validate_images: bool = False,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    if not (0.0 <= nothink_ratio <= 1.0):
        raise ValueError(f"nothink_ratio must be in [0, 1], got {nothink_ratio}")

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    image_rows = 0

    with output_path.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows):
            sample_id = str(
                row.get("qa_id") or row.get("id") or row.get("sample_id") or f"sft_{idx}"
            )
            prompt = str(row.get("question") or row.get("prompt") or "").strip()
            answer = str(
                row.get("gold_answer") or row.get("answer") or row.get("response") or ""
            ).strip()
            if not prompt or not answer:
                continue

            images = _resolve_images(row, image_root, input_path.parent, validate_images)
            if images:
                image_rows += 1

            task_type = _infer_task_type(row)
            is_nothink = rng.random() < nothink_ratio
            reasoning_mode = "no_think" if is_nothink else "effort_low"
            thinking_text = "" if is_nothink else str(
                row.get("thinking") or row.get("reasoning") or "先核对图文线索，再直接作答。"
            ).strip()

            messages: list[dict[str, Any]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            if images:
                user_content: Any = [
                    {"type": "image", "image": p} for p in images
                ] + [{"type": "text", "text": prompt}]
            else:
                user_content = prompt
            messages.append({"role": "user", "content": user_content})
            messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "thinking": thinking_text,
                }
            )

            record = {
                "id": sample_id,
                "task_type": task_type,
                "reasoning_mode": reasoning_mode,
                "empty_thinking_block": is_nothink,
                "reasoning_effort": "low",
                "images": images,
                "messages": messages,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            mode_counts[reasoning_mode] += 1
            task_counts[task_type] += 1

    return {
        "total_written": sum(mode_counts.values()),
        "image_rows": image_rows,
        "reasoning_modes": dict(mode_counts),
        "task_types": dict(task_counts),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build mixed no_think / effort_low multimodal SFT JSONL for Mistral 5 Nano"
    )
    parser.add_argument("--input", required=True, help="Source QA/SFT JSONL")
    parser.add_argument("--output", required=True, help="Output SFT JSONL path")
    parser.add_argument("--nothink-ratio", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--validate-images", action="store_true")
    parser.add_argument("--system-prompt", default=None)
    args = parser.parse_args(argv)

    stats = convert_dataset(
        Path(args.input),
        Path(args.output),
        nothink_ratio=args.nothink_ratio,
        seed=args.seed,
        image_root=Path(args.image_root),
        validate_images=args.validate_images,
        system_prompt=args.system_prompt,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
