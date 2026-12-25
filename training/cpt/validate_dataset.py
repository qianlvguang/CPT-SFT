#!/usr/bin/env python3
"""Source-agnostic validator for Stage 1 CPT JSONL datasets (`schema/cpt_data_format.md`)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

FORBIDDEN_CONTROL_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?think>", re.I)
RASTER_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
RECOMMENDED_CPT_CHANNELS = (
    "caption_orig",
    "caption_gen",
    "caption_audit_merch",
    "caption_general",
)


def estimate_tokens(text: str, num_images: int = 0, tok_per_image: int = 512) -> int:
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = max(0, len(text) - zh)
    return max(1, int(round(zh / 1.6 + other / 4.0)) + num_images * tok_per_image)


def _content_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _validate_split(
    paths: list[Path],
    *,
    max_length: int,
    check_images: bool,
    image_root: Path | None,
    require_image_prefix: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    channels: Counter[str] = Counter()
    seen_ids: set[str] = set()
    sample_ids: set[str] = set()
    group_ids: set[str] = set()
    hashes: set[str] = set()
    total_rows = 0
    mm_rows = 0
    multi_image_rows = 0
    max_images_per_row = 0
    over_len_rows = 0

    for path in paths:
        if not path.is_file():
            errors.append({"file": str(path), "line": 0, "code": "file_not_found", "detail": f"Missing {path}"})
            continue
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                s = raw.strip()
                if not s:
                    continue
                total_rows += 1
                try:
                    row = json.loads(s)
                except json.JSONDecodeError as exc:
                    errors.append({"file": str(path), "line": line_no, "code": "invalid_json", "detail": str(exc)})
                    continue
                if not isinstance(row, dict):
                    errors.append({"file": str(path), "line": line_no, "code": "not_object", "detail": "Row must be JSON object"})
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

                ch = str(row.get("channel") or "default")
                channels[ch] += 1

                msgs = row.get("messages")
                if not isinstance(msgs, list) or len(msgs) != 1 or not isinstance(msgs[0], dict):
                    errors.append({
                        "file": str(path), "line": line_no, "code": "invalid_messages",
                        "detail": "CPT requires messages to be a single-element list [{'role': 'assistant', 'content': '...'}]",
                    })
                    continue
                msg = msgs[0]
                if msg.get("role") != "assistant":
                    errors.append({
                        "file": str(path), "line": line_no, "code": "invalid_role",
                        "detail": f"CPT role must be 'assistant', got {msg.get('role')!r}",
                    })
                    continue
                content = msg.get("content")
                if not isinstance(content, str) or not content.strip():
                    errors.append({"file": str(path), "line": line_no, "code": "empty_content", "detail": "Assistant content is empty"})
                    continue

                if FORBIDDEN_CONTROL_RE.search(content):
                    errors.append({
                        "file": str(path), "line": line_no, "code": "forbidden_control_token",
                        "detail": "Found <|im_start|>, <|im_end|>, or <think> control token in CPT content",
                    })

                hashes.add(_content_sha256(content))

                images = row.get("images") or []
                if not isinstance(images, list) or any(not isinstance(x, str) or not x.strip() for x in images):
                    errors.append({"file": str(path), "line": line_no, "code": "invalid_images", "detail": "images must be list[str]"})
                    continue

                if images:
                    mm_rows += 1
                    if len(images) > 1:
                        multi_image_rows += 1
                    if len(images) > max_images_per_row:
                        max_images_per_row = len(images)
                    for img in images:
                        ext = Path(img).suffix.lower()
                        if ext == ".svg":
                            errors.append({"file": str(path), "line": line_no, "code": "svg_forbidden", "detail": img})
                        elif ext not in RASTER_EXTS:
                            warnings.append({"file": str(path), "line": line_no, "code": "unusual_image_ext", "detail": img})
                        if check_images:
                            base = image_root if image_root is not None else path.parent
                            img_path = Path(img) if Path(img).is_absolute() else (base / img)
                            if not img_path.is_file():
                                errors.append({"file": str(path), "line": line_no, "code": "missing_image_file", "detail": str(img_path)})

                n_ph = content.count("<image>")
                if n_ph != len(images):
                    errors.append({
                        "file": str(path), "line": line_no, "code": "image_placeholder_mismatch",
                        "detail": f"<image> count ({n_ph}) != len(images) ({len(images)})",
                    })
                elif images and require_image_prefix:
                    first_idx = content.find("<image>")
                    if first_idx > 120:
                        warnings.append({
                            "file": str(path), "line": line_no, "code": "non_prefix_image",
                            "detail": f"First <image> appears at char {first_idx}; prefix placement recommended for causal attention.",
                        })

                est = estimate_tokens(content, len(images))
                if est > max_length:
                    over_len_rows += 1
                    warnings.append({
                        "file": str(path), "line": line_no, "code": "exceeds_max_length",
                        "detail": f"estimated_tokens={est} > max_length={max_length}",
                    })

    stats = {
        "rows_total": total_rows,
        "rows_multimodal": mm_rows,
        "rows_text_only": total_rows - mm_rows,
        "rows_multi_image": multi_image_rows,
        "max_images_per_row": max_images_per_row,
        "rows_over_max_length": over_len_rows,
        "channels": dict(channels),
        "sample_ids": sample_ids,
        "group_ids": group_ids,
        "hashes": hashes,
    }
    return errors, warnings, stats


def validate_cpt_jsonl(
    dataset_paths: list[Path],
    *,
    val_paths: list[Path] | None = None,
    max_length: int = 8192,
    check_images: bool = False,
    image_root: Path | None = None,
    require_image_prefix: bool = False,
    expected_channels: list[str] | None = None,
) -> dict[str, Any]:
    errors, warnings, train_stats = _validate_split(
        dataset_paths,
        max_length=max_length,
        check_images=check_images,
        image_root=image_root,
        require_image_prefix=require_image_prefix,
    )
    total_train = train_stats["rows_total"]
    channel_ratios = (
        {k: round(v / total_train, 4) for k, v in train_stats["channels"].items()}
        if total_train > 0
        else {}
    )
    if expected_channels:
        for ch in expected_channels:
            ch_s = str(ch).strip()
            if ch_s and train_stats["channels"].get(ch_s, 0) == 0:
                warnings.append({
                    "file": "train",
                    "line": 0,
                    "code": "missing_expected_channel",
                    "detail": f"Expected channel '{ch_s}' has 0 rows in train dataset",
                })
    val_summary: dict[str, Any] | None = None
    if val_paths:
        v_err, v_warn, val_stats = _validate_split(
            val_paths,
            max_length=max_length,
            check_images=check_images,
            image_root=image_root,
            require_image_prefix=require_image_prefix,
        )
        errors.extend(v_err)
        warnings.extend(v_warn)
        sid_overlap = train_stats["sample_ids"] & val_stats["sample_ids"]
        gid_overlap = train_stats["group_ids"] & val_stats["group_ids"]
        hash_overlap = train_stats["hashes"] & val_stats["hashes"]
        if sid_overlap:
            errors.append({"file": "train_vs_val", "line": 0, "code": "sample_id_leakage", "detail": f"{len(sid_overlap)} shared sample_ids"})
        if gid_overlap:
            errors.append({"file": "train_vs_val", "line": 0, "code": "group_id_leakage", "detail": f"{len(gid_overlap)} shared group_ids"})
        if hash_overlap:
            errors.append({"file": "train_vs_val", "line": 0, "code": "content_hash_leakage", "detail": f"{len(hash_overlap)} identical texts"})
        val_summary = {
            "rows_total": val_stats["rows_total"],
            "sample_id_overlap": len(sid_overlap),
            "group_id_overlap": len(gid_overlap),
            "content_hash_overlap": len(hash_overlap),
        }

    return {
        "ok": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "train": {
            "rows_total": train_stats["rows_total"],
            "rows_multimodal": train_stats["rows_multimodal"],
            "rows_text_only": train_stats["rows_text_only"],
            "rows_multi_image": train_stats["rows_multi_image"],
            "max_images_per_row": train_stats["max_images_per_row"],
            "rows_over_max_length": train_stats["rows_over_max_length"],
            "channels": train_stats["channels"],
            "channel_ratios": channel_ratios,
        },
        "val": val_summary,
        "errors": errors[:50],
        "warnings": warnings[:50],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Stage 1 CPT JSONL datasets.")
    parser.add_argument("--dataset", nargs="+", required=True, type=Path)
    parser.add_argument("--val-dataset", nargs="*", type=Path, default=None)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--check-images", action="store_true")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--require-image-prefix", action="store_true")
    parser.add_argument("--expected-channels", nargs="*", default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    result = validate_cpt_jsonl(
        args.dataset,
        val_paths=args.val_dataset or None,
        max_length=args.max_length,
        check_images=args.check_images,
        image_root=args.image_root,
        require_image_prefix=args.require_image_prefix,
        expected_channels=args.expected_channels,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
