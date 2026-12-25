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


def _estimate_tokens(text: str, num_images: int = 0, tok_per_image: int = 512) -> int:
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = max(0, len(text) - zh)
    return max(1, int(round(zh / 1.6 + other / 4.0)) + num_images * tok_per_image)


def _prompt_hash(msgs: list[dict[str, Any]]) -> str:
    joined = "|".join(f"{m.get('role','')}:{str(m.get('content','')).strip()}" for m in msgs)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _prompt_image_hash(msgs: list[dict[str, Any]], images: list[str], group_id: str | None) -> str:
    joined = "|".join(f"{m.get('role','')}:{str(m.get('content','')).strip()}" for m in msgs)
    imgs_key = "|".join(sorted(str(x).strip() for x in images))
    gid_key = str(group_id or "").strip()
    return hashlib.sha256(f"{joined}||{imgs_key}||{gid_key}".encode("utf-8")).hexdigest()


def _validate_split(
    paths: list[Path],
    mode: str,
    *,
    check_images: bool = False,
    image_root: Path | None = None,
    max_length: int | None = None,
    tok_per_image: int = 512,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    channels: Counter[str] = Counter()
    seen_ids: set[str] = set()
    sample_ids: set[str] = set()
    group_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    prompt_image_hashes: set[str] = set()
    total = 0
    text_only_rows = 0
    single_image_rows = 0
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
                n_imgs = len(images)
                if n_imgs == 0:
                    text_only_rows += 1
                elif n_imgs == 1:
                    single_image_rows += 1
                else:
                    multi_image_rows += 1
                if n_imgs > max_images_per_row:
                    max_images_per_row = n_imgs
                for img in images:
                    if Path(img).suffix.lower() == ".svg":
                        errors.append({"file": str(path), "line": line_no, "code": "svg_forbidden", "detail": img})
                    if check_images:
                        base_root = (image_root if image_root is not None else path.parent).resolve()
                        img_p = Path(img)
                        if img_p.is_absolute() or ".." in img_p.parts:
                            errors.append({"file": str(path), "line": line_no, "code": "unsafe_image_path", "detail": img})
                        else:
                            resolved_img = (base_root / img_p).resolve()
                            if not resolved_img.is_relative_to(base_root):
                                errors.append({"file": str(path), "line": line_no, "code": "unsafe_image_path", "detail": img})
                            elif not resolved_img.is_file():
                                errors.append({"file": str(path), "line": line_no, "code": "missing_image", "detail": str(resolved_img)})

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
                if max_length is not None:
                    full_text = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
                    if mode == "rl":
                        full_text = f"{full_text}\n{str(row.get('solution', ''))}"
                    est = _estimate_tokens(full_text, len(images), tok_per_image=tok_per_image)
                    if est > max_length:
                        over_len_rows += 1
                        warnings.append({
                            "file": str(path),
                            "line": line_no,
                            "code": "exceeds_max_length",
                            "detail": f"estimated_tokens={est} > max_length={max_length}",
                        })
                prompt_hashes.add(_prompt_hash(prompt_msgs))
                prompt_image_hashes.add(_prompt_image_hash(prompt_msgs, images, gid))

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

    return errors, warnings, {
        "rows_total": total,
        "rows_text_only": text_only_rows,
        "rows_single_image": single_image_rows,
        "rows_multi_image": multi_image_rows,
        "max_images_per_row": max_images_per_row,
        "rows_over_max_length": over_len_rows,
        "channels": dict(channels),
        "sample_ids": sample_ids,
        "group_ids": group_ids,
        "prompt_hashes": prompt_hashes,
        "prompt_image_hashes": prompt_image_hashes,
    }


def validate_post_jsonl(
    dataset_paths: list[Path],
    *,
    mode: str,
    val_paths: list[Path] | None = None,
    prompt_audit_mode: str = "strict",
    check_images: bool = False,
    image_root: Path | None = None,
    max_length: int | None = None,
    tok_per_image: int = 512,
) -> dict[str, Any]:
    errors, train_warnings, train_stats = _validate_split(
        dataset_paths,
        mode,
        check_images=check_images,
        image_root=image_root,
        max_length=max_length,
        tok_per_image=tok_per_image,
    )
    warnings: list[dict[str, Any]] = list(train_warnings)
    val_summary = None
    if val_paths:
        v_err, v_warn, val_stats = _validate_split(
            val_paths,
            mode,
            check_images=check_images,
            image_root=image_root,
            max_length=max_length,
            tok_per_image=tok_per_image,
        )
        errors.extend(v_err)
        warnings.extend(v_warn)
        sid_ov = train_stats["sample_ids"] & val_stats["sample_ids"]
        gid_ov = train_stats["group_ids"] & val_stats["group_ids"]
        ph_ov = train_stats["prompt_hashes"] & val_stats["prompt_hashes"]
        pih_ov = train_stats["prompt_image_hashes"] & val_stats["prompt_image_hashes"]
        if sid_ov:
            errors.append({"file": "train_vs_val", "line": 0, "code": "sample_id_leakage", "detail": f"{len(sid_ov)} shared"})
        if gid_ov:
            errors.append({"file": "train_vs_val", "line": 0, "code": "group_id_leakage", "detail": f"{len(gid_ov)} shared"})
        if prompt_audit_mode == "multimodal":
            if ph_ov:
                warnings.append({"file": "train_vs_val", "line": 0, "code": "prompt_text_reuse", "detail": f"{len(ph_ov)} shared prompt texts"})
            if pih_ov:
                errors.append({"file": "train_vs_val", "line": 0, "code": "prompt_image_leakage", "detail": f"{len(pih_ov)} shared prompt+image"})
            val_summary = {
                "rows_total": val_stats["rows_total"],
                "sample_id_overlap": len(sid_ov),
                "group_id_overlap": len(gid_ov),
                "prompt_text_reuse": len(ph_ov),
                "prompt_image_overlap": len(pih_ov),
            }
        else:
            if ph_ov:
                errors.append({"file": "train_vs_val", "line": 0, "code": "prompt_leakage", "detail": f"{len(ph_ov)} shared"})
            val_summary = {
                "rows_total": val_stats["rows_total"],
                "sample_id_overlap": len(sid_ov),
                "group_id_overlap": len(gid_ov),
                "prompt_overlap": len(ph_ov),
            }

    total_train = train_stats["rows_total"]
    channel_ratios = (
        {k: round(v / total_train, 4) for k, v in train_stats["channels"].items()}
        if total_train > 0
        else {}
    )
    return {
        "ok": len(errors) == 0,
        "mode": mode,
        "prompt_audit_mode": prompt_audit_mode,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "train": {
            "rows_total": train_stats["rows_total"],
            "rows_text_only": train_stats["rows_text_only"],
            "rows_single_image": train_stats["rows_single_image"],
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
    parser = argparse.ArgumentParser(description="Validate Stage 2 SFT or RL JSONL datasets.")
    parser.add_argument("--mode", required=True, choices=("sft", "rl"))
    parser.add_argument("--dataset", nargs="+", required=True, type=Path)
    parser.add_argument("--val-dataset", nargs="*", type=Path, default=None)
    parser.add_argument("--prompt-audit-mode", default="strict", choices=("strict", "multimodal"))
    parser.add_argument("--check-images", action="store_true")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--tok-per-image", type=int, default=512)
    args = parser.parse_args(argv)
    res = validate_post_jsonl(
        args.dataset,
        mode=args.mode,
        val_paths=args.val_dataset or None,
        prompt_audit_mode=args.prompt_audit_mode,
        check_images=args.check_images,
        image_root=args.image_root,
        max_length=args.max_length,
        tok_per_image=args.tok_per_image,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
