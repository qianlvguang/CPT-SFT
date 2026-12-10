#!/usr/bin/env python3
"""Validator for Stage 2 Post-Training datasets (`sft` and `rl` modes)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

RASTER_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _prompt_hash(msgs: list[dict[str, Any]]) -> str:
    joined = "|".join(f"{m.get('role','')}:{str(m.get('content','')).strip()}" for m in msgs)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _validate_split(paths: list[Path], mode: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    channels: Counter[str] = Counter()
    seen_ids: set[str] = set()
    sample_ids: set[str] = set()
    group_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    total = 0

    for path in paths:
        if not path.is_file():
            errors.append({"file": str(path), "line": 0, "code": "file_not_found", "detail": f"Missing {path}"})
            continue
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                s = raw.strip()
                if not s:
                    continue
                total += 1
                try:
                    row = json.loads(s)
                except json.JSONDecodeError as exc:
                    errors.append({"file": str(path), "line": line_no, "code": "invalid_json", "detail": str(exc)})
                    continue
                if not isinstance(row, dict):
                    errors.append({"file": str(path), "line": line_no, "code": "not_object", "detail": "Row must be object"})
                    continue

                sid = row.get("sample_id") or row.get("id")
                if sid is not None:
                    sid_s = str(sid)
                    if sid_s in seen_ids:
                        errors.append({"file": str(path), "line": line_no, "code": "duplicate_sample_id", "detail": sid_s})
                    seen_ids.add(sid_s)
                    sample_ids.add(sid_s)
                gid = row.get("group_id")
                if gid is not None and str(gid).strip():
                    group_ids.add(str(gid).strip())
                channels[str(row.get("channel") or "default")] += 1

                msgs = row.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    errors.append({"file": str(path), "line": line_no, "code": "invalid_messages", "detail": "messages must be non-empty list"})
                    continue

                images = row.get("images") or []
                if not isinstance(images, list) or any(not isinstance(x, str) or not x.strip() for x in images):
                    errors.append({"file": str(path), "line": line_no, "code": "invalid_images", "detail": "images must be list[str]"})
                    continue
                for img in images:
                    if Path(img).suffix.lower() == ".svg":
                        errors.append({"file": str(path), "line": line_no, "code": "svg_forbidden", "detail": img})

                if mode == "sft":
                    if len(msgs) < 2 or msgs[-1].get("role") != "assistant" or not str(msgs[-1].get("content", "")).strip():
                        errors.append({"file": str(path), "line": line_no, "code": "invalid_sft_turns", "detail": "SFT requires >=2 turns ending with non-empty assistant"})
                        continue
                    prompt_msgs = msgs[:-1]
                    if "<image>" in str(msgs[-1].get("content", "")):
                        errors.append({"file": str(path), "line": line_no, "code": "image_in_assistant", "detail": "Final assistant turn must not contain <image>"})
                else:
                    if msgs[-1].get("role") != "user":
                        errors.append({"file": str(path), "line": line_no, "code": "invalid_rl_prompt", "detail": "RL messages must end with role='user'"})
                        continue
                    sol = row.get("solution")
                    if not isinstance(sol, str) or not sol.strip():
                        errors.append({"file": str(path), "line": line_no, "code": "missing_solution", "detail": "RL row requires non-empty solution"})
                        continue
                    prompt_msgs = msgs

                n_ph = sum(str(m.get("content", "")).count("<image>") for m in prompt_msgs if isinstance(m, dict))
                if n_ph != len(images):
                    errors.append({"file": str(path), "line": line_no, "code": "image_placeholder_mismatch", "detail": f"<image>={n_ph} != images={len(images)}"})
                prompt_hashes.add(_prompt_hash(prompt_msgs))

                meta = row.get("meta")
                if isinstance(meta, dict) and meta.get("require_json") is True:
                    final_txt = str(msgs[-1].get("content", "")) if mode == "sft" else str(row.get("solution", ""))
                    if "</think>" in final_txt.lower():
                        idx = final_txt.lower().rfind("</think>")
                        final_txt = final_txt[idx + len("</think>") :]
                    jm = re.search(r"\{.*\}", final_txt, re.S)
                    valid_json_obj = False
                    if jm:
                        try:
                            valid_json_obj = isinstance(json.loads(jm.group(0)), dict)
                        except json.JSONDecodeError:
                            valid_json_obj = False
                    if not valid_json_obj:
                        errors.append({"file": str(path), "line": line_no, "code": "solution_contract_mismatch", "detail": "meta.require_json=true but final output has no valid JSON object"})

    return errors, {
        "rows_total": total,
        "channels": dict(channels),
        "sample_ids": sample_ids,
        "group_ids": group_ids,
        "prompt_hashes": prompt_hashes,
    }


def validate_post_jsonl(dataset_paths: list[Path], *, mode: str, val_paths: list[Path] | None = None) -> dict[str, Any]:
    errors, train_stats = _validate_split(dataset_paths, mode)
    val_summary = None
    if val_paths:
        v_err, val_stats = _validate_split(val_paths, mode)
        errors.extend(v_err)
        sid_ov = train_stats["sample_ids"] & val_stats["sample_ids"]
        gid_ov = train_stats["group_ids"] & val_stats["group_ids"]
        ph_ov = train_stats["prompt_hashes"] & val_stats["prompt_hashes"]
        if sid_ov:
            errors.append({"file": "train_vs_val", "line": 0, "code": "sample_id_leakage", "detail": f"{len(sid_ov)} shared"})
        if gid_ov:
            errors.append({"file": "train_vs_val", "line": 0, "code": "group_id_leakage", "detail": f"{len(gid_ov)} shared"})
        if ph_ov:
            errors.append({"file": "train_vs_val", "line": 0, "code": "prompt_leakage", "detail": f"{len(ph_ov)} shared"})
        val_summary = {"rows_total": val_stats["rows_total"], "sample_id_overlap": len(sid_ov), "group_id_overlap": len(gid_ov), "prompt_overlap": len(ph_ov)}

    return {
        "ok": len(errors) == 0,
        "mode": mode,
        "error_count": len(errors),
        "train": {"rows_total": train_stats["rows_total"], "channels": train_stats["channels"]},
        "val": val_summary,
        "errors": errors[:50],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Stage 2 SFT or RL JSONL datasets.")
    parser.add_argument("--mode", required=True, choices=("sft", "rl"))
    parser.add_argument("--dataset", nargs="+", required=True, type=Path)
    parser.add_argument("--val-dataset", nargs="*", type=Path, default=None)
    args = parser.parse_args(argv)
    res = validate_post_jsonl(args.dataset, mode=args.mode, val_paths=args.val_dataset or None)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
