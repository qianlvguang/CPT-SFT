#!/usr/bin/env python3
"""Idempotent MTP (`Multi-Token Prediction`) weight grafting utility for SFT/CPT dumps.

Post-training / Megatron-merged dumps can omit `model_mtp.safetensors` or MTP keys
in `config.json` and `model.safetensors.index.json`. This utility safely grafts
MTP weights from the reference base model directory with timestamped `config.json`
backup, HF safetensors dump validation, and atomic writes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp_path, path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp_path)
    os.replace(tmp_path, dst)


def validate_hf_safetensors_dump(model_dir: Path) -> dict[str, Any]:
    """Verifies a directory holds real `.safetensors` weights (not config-only/truncated)."""
    if not model_dir.exists() or not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")

    safetensors = sorted(
        p for p in model_dir.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0
    )
    index_path = model_dir / "model.safetensors.index.json"
    if not safetensors:
        raise ValueError(
            f"Config-only or empty weight directory rejected (no non-empty *.safetensors in {model_dir})"
        )

    weight_map: dict[str, str] = {}
    if index_path.exists():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = {str(k): str(v) for k, v in (idx_data.get("weight_map") or {}).items()}
        missing_shards = sorted(
            {
                shard
                for shard in weight_map.values()
                if not (model_dir / shard).exists() or (model_dir / shard).stat().st_size == 0
            }
        )
        if missing_shards:
            raise ValueError(
                f"Shard index {index_path} references missing/empty shard files: {missing_shards}"
            )

    return {
        "config_path": str(cfg_path),
        "index_path": str(index_path) if index_path.exists() else None,
        "safetensors_count": len(safetensors),
        "weight_map_keys": len(weight_map),
    }


def _extract_mtp_config_fields(base_cfg: dict[str, Any]) -> dict[str, Any]:
    mtp_fields: dict[str, Any] = {}
    for key in (
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
        "mtp_loss_scaling_factor",
        "mtp_config",
    ):
        if key in base_cfg:
            mtp_fields[key] = base_cfg[key]
    if "text_config" in base_cfg and isinstance(base_cfg["text_config"], dict):
        tc = base_cfg["text_config"]
        tc_mtp = {
            k: tc[k]
            for k in ("num_nextn_predict_layers", "mtp_num_hidden_layers", "mtp_config")
            if k in tc
        }
        if tc_mtp:
            mtp_fields["text_config_mtp"] = tc_mtp
    if not mtp_fields:
        mtp_fields["num_nextn_predict_layers"] = 1
    return mtp_fields


def graft_mtp_weights(
    checkpoint_dir: Path,
    base_model_dir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Idempotently grafts `model_mtp.safetensors` & MTP config/index from `base_model_dir`."""
    ckpt_info = validate_hf_safetensors_dump(checkpoint_dir)
    base_info = validate_hf_safetensors_dump(base_model_dir)

    ckpt_cfg_path = checkpoint_dir / "config.json"
    base_cfg_path = base_model_dir / "config.json"
    ckpt_cfg = json.loads(ckpt_cfg_path.read_text(encoding="utf-8"))
    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    desired_mtp_cfg = _extract_mtp_config_fields(base_cfg)

    base_mtp_file = base_model_dir / "model_mtp.safetensors"
    ckpt_mtp_file = checkpoint_dir / "model_mtp.safetensors"

    base_idx_path = base_model_dir / "model.safetensors.index.json"
    base_mtp_keys: dict[str, str] = {}
    if base_idx_path.exists():
        b_idx = json.loads(base_idx_path.read_text(encoding="utf-8"))
        for k, v in (b_idx.get("weight_map") or {}).items():
            if "mtp" in str(k).lower() or "mtp" in str(v).lower():
                base_mtp_keys[str(k)] = "model_mtp.safetensors" if base_mtp_file.exists() else str(v)

    if not base_mtp_file.exists() and not base_mtp_keys:
        raise FileNotFoundError(
            f"Base model directory {base_model_dir} contains neither model_mtp.safetensors nor mtp index entries."
        )

    ckpt_idx_path = checkpoint_dir / "model.safetensors.index.json"
    ckpt_weight_map: dict[str, str] = {}
    ckpt_idx_data: dict[str, Any] = {}
    if ckpt_idx_path.exists():
        ckpt_idx_data = json.loads(ckpt_idx_path.read_text(encoding="utf-8"))
        ckpt_weight_map = {
            str(k): str(v) for k, v in (ckpt_idx_data.get("weight_map") or {}).items()
        }

    # Evaluate current state for strict idempotency
    has_mtp_weights = ckpt_mtp_file.exists() and ckpt_mtp_file.stat().st_size > 0
    has_mtp_config = all(
        ckpt_cfg.get(k) == v
        for k, v in desired_mtp_cfg.items()
        if k != "text_config_mtp"
    )
    if "text_config_mtp" in desired_mtp_cfg:
        ckpt_tc = ckpt_cfg.get("text_config") or {}
        if not all(ckpt_tc.get(k) == v for k, v in desired_mtp_cfg["text_config_mtp"].items()):
            has_mtp_config = False

    has_index_keys = True
    if ckpt_idx_path.exists() and base_mtp_keys:
        has_index_keys = all(k in ckpt_weight_map for k in base_mtp_keys)

    if has_mtp_weights and has_mtp_config and has_index_keys:
        return {
            "schema": "mtp_graft_receipt_v1",
            "status": "already_grafted_idempotent",
            "dry_run": dry_run,
            "checkpoint_dir": str(checkpoint_dir),
            "base_model_dir": str(base_model_dir),
            "backup_config_path": None,
            "grafted_mtp_file": str(ckpt_mtp_file),
            "mtp_keys_added": 0,
            "checkpoint_dump_info": ckpt_info,
            "base_dump_info": base_info,
        }

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_cfg_path = checkpoint_dir / f"config.json.bak.{ts}"
    keys_to_add = [k for k in base_mtp_keys if k not in ckpt_weight_map] if ckpt_idx_path.exists() else []

    if dry_run:
        return {
            "schema": "mtp_graft_receipt_v1",
            "status": "planned_dry_run",
            "dry_run": True,
            "checkpoint_dir": str(checkpoint_dir),
            "base_model_dir": str(base_model_dir),
            "would_backup_config_to": str(backup_cfg_path),
            "would_copy_mtp_file": str(base_mtp_file) if base_mtp_file.exists() else None,
            "mtp_keys_to_add": len(keys_to_add),
            "mtp_config_patch": desired_mtp_cfg,
        }

    # 1. Backup existing config.json
    _atomic_copy_file(ckpt_cfg_path, backup_cfg_path)

    # 2. Copy model_mtp.safetensors if needed
    if base_mtp_file.exists() and not has_mtp_weights:
        _atomic_copy_file(base_mtp_file, ckpt_mtp_file)

    # 3. Patch config.json atomically
    updated_cfg = dict(ckpt_cfg)
    for k, v in desired_mtp_cfg.items():
        if k == "text_config_mtp":
            tc = dict(updated_cfg.get("text_config") or {})
            tc.update(v)
            updated_cfg["text_config"] = tc
        else:
            updated_cfg[k] = v
    updated_cfg["mtp_grafted"] = True
    _atomic_write_json(ckpt_cfg_path, updated_cfg)

    # 4. Patch model.safetensors.index.json atomically if present
    if ckpt_idx_path.exists() and keys_to_add:
        new_wmap = dict(ckpt_weight_map)
        for k in keys_to_add:
            new_wmap[k] = base_mtp_keys[k]
        updated_idx = dict(ckpt_idx_data)
        updated_idx["weight_map"] = new_wmap
        _atomic_write_json(ckpt_idx_path, updated_idx)

    receipt = {
        "schema": "mtp_graft_receipt_v1",
        "status": "grafted",
        "dry_run": False,
        "checkpoint_dir": str(checkpoint_dir),
        "base_model_dir": str(base_model_dir),
        "backup_config_path": str(backup_cfg_path),
        "grafted_mtp_file": str(ckpt_mtp_file) if ckpt_mtp_file.exists() else None,
        "mtp_keys_added": len(keys_to_add),
        "applied_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(checkpoint_dir / "mtp_graft_receipt.json", receipt)
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate and report planned changes without mutating files")
    parser.add_argument("--apply", action="store_true", help="Apply MTP weight/config/index graft atomically")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    effective_dry_run = bool(args.dry_run or not args.apply)
    result = graft_mtp_weights(
        args.checkpoint_dir,
        args.base_model_dir,
        dry_run=effective_dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
