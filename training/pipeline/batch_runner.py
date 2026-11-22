#!/usr/bin/env python3
"""Streaming batch/shard runner with atomic writes and crash-safe resume state."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


@dataclass(frozen=True)
class BatchConfig:
    """Controls streaming chunk size, deterministic sharding, and resume behavior."""

    batch_size: int = 5000
    shard_index: int = 0
    num_shards: int = 1
    resume: bool = False
    keep_chunks: bool = False

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.num_shards < 1:
            raise ValueError(f"num_shards must be >= 1, got {self.num_shards}")
        if not (0 <= self.shard_index < self.num_shards):
            raise ValueError(
                f"shard_index must be in [0, {self.num_shards - 1}], got {self.shard_index}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically writes text via same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp_path, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically writes formatted JSON."""
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Atomically streams JSONL rows to disk and returns written count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    count = 0
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp_path, path)
    return count


def sha256_file(path: Path) -> str:
    """Computes SHA256 digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_single_file(path: Path, *, parquet_batch_size: int = 4096) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Reading Parquet file {path} requires pyarrow in the target environment."
            ) from exc
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=parquet_batch_size):
            for row in batch.to_pylist():
                if isinstance(row, dict):
                    yield row
        return

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    yield item
        elif isinstance(data, dict):
            for key in ("items", "rows", "records", "entities", "teams"):
                val = data.get(key)
                if isinstance(val, list):
                    for item in val:
                        if isinstance(item, dict):
                            yield item
                    break
            else:
                yield data
        return

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(obj, dict):
                yield obj


def iter_records_stream(
    paths: Iterable[Path], *, parquet_batch_size: int = 4096
) -> Iterator[dict[str, Any]]:
    """Streams dict records sequentially across JSONL, JSON, or Parquet files."""
    for p in paths:
        if p.exists():
            yield from _iter_single_file(p, parquet_batch_size=parquet_batch_size)


def _compute_input_fingerprint(paths: list[Path], config: BatchConfig) -> str:
    h = hashlib.sha256()
    h.update(f"{config.batch_size}:{config.shard_index}:{config.num_shards}".encode("utf-8"))
    for p in paths:
        if p.exists():
            st = p.stat()
            h.update(f"|{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
        else:
            h.update(f"|missing:{p.name}".encode("utf-8"))
    return h.hexdigest()


def run_batched_stage(
    inputs: Iterable[dict[str, Any]] | list[Path],
    output_path: Path,
    transform_batch_fn: Callable[[list[dict[str, Any]], int], list[dict[str, Any]]],
    *,
    config: BatchConfig | None = None,
    state_path: Path | None = None,
    dedup_key_fn: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Processes records in deterministic shards & bounded batches with atomic resume.

    Args:
        inputs: Either a list of input file paths or an in-memory iterable of dicts.
        output_path: Final JSONL destination (written atomically via os.replace).
        transform_batch_fn: Receives `(batch_rows, batch_index)` and returns output rows.
        config: Batch/shard/resume parameters.
        state_path: Optional JSON file recording per-batch checkpoints for `--resume`.
        dedup_key_fn: Optional cross-batch deduplication key function.
    """
    cfg = config or BatchConfig()
    effective_state = state_path or (output_path.parent / f".{output_path.stem}.batch_state.json")
    chunk_dir = output_path.parent / f".{output_path.stem}.chunks"

    is_path_list = isinstance(inputs, (list, tuple)) and all(isinstance(x, Path) for x in inputs)
    input_paths = list(inputs) if is_path_list else []
    fingerprint = _compute_input_fingerprint(input_paths, cfg) if is_path_list else "memory_stream"

    state: dict[str, Any] = {
        "schema": "cpt_sft_batch_state_v1",
        "fingerprint": fingerprint,
        "shard_index": cfg.shard_index,
        "num_shards": cfg.num_shards,
        "batch_size": cfg.batch_size,
        "completed": False,
        "completed_batches": [],
        "batch_stats": {},
    }
    completed_set: set[int] = set()

    if cfg.resume and effective_state.exists():
        loaded = json.loads(effective_state.read_text(encoding="utf-8"))
        if (
            loaded.get("shard_index") == cfg.shard_index
            and loaded.get("num_shards") == cfg.num_shards
            and loaded.get("batch_size") == cfg.batch_size
            and (not is_path_list or loaded.get("fingerprint") == fingerprint)
        ):
            if loaded.get("completed") and output_path.exists():
                return {
                    "output_path": str(output_path),
                    "resumed_from_completed": True,
                    "batches_total": len(loaded.get("completed_batches") or []),
                    "batches_computed": 0,
                    "batches_skipped_resume": len(loaded.get("completed_batches") or []),
                    "input_rows_in_shard": sum(
                        int(v.get("in_rows", 0)) for v in (loaded.get("batch_stats") or {}).values()
                    ),
                    "output_rows": sum(
                        int(v.get("out_rows", 0)) for v in (loaded.get("batch_stats") or {}).values()
                    ),
                    "shard_index": cfg.shard_index,
                    "num_shards": cfg.num_shards,
                }
            state = loaded
            for b_idx in loaded.get("completed_batches") or []:
                chunk_file = chunk_dir / f"batch_{int(b_idx):06d}.jsonl"
                if chunk_file.exists():
                    completed_set.add(int(b_idx))

    chunk_dir.mkdir(parents=True, exist_ok=True)
    record_iter: Iterator[dict[str, Any]] = (
        iter_records_stream(input_paths) if is_path_list else iter(inputs)  # type: ignore[arg-type]
    )

    shard_rows_seen = 0
    total_rows_seen = 0
    batch_buf: list[dict[str, Any]] = []
    batch_idx = 0
    batches_computed = 0
    batches_skipped = 0
    chunk_files: list[Path] = []

    def _flush_batch(cur_idx: int, rows: list[dict[str, Any]]) -> None:
        nonlocal batches_computed, batches_skipped
        chunk_file = chunk_dir / f"batch_{cur_idx:06d}.jsonl"
        chunk_files.append(chunk_file)
        if cur_idx in completed_set and chunk_file.exists():
            batches_skipped += 1
            return
        transformed = transform_batch_fn(rows, cur_idx)
        out_count = atomic_write_jsonl(chunk_file, transformed)
        if cur_idx not in state["completed_batches"]:
            state["completed_batches"].append(cur_idx)
        state["batch_stats"][str(cur_idx)] = {"in_rows": len(rows), "out_rows": out_count}
        atomic_write_json(effective_state, state)
        batches_computed += 1

    for raw_rec in record_iter:
        if total_rows_seen % cfg.num_shards == cfg.shard_index:
            shard_rows_seen += 1
            batch_buf.append(raw_rec)
            if len(batch_buf) >= cfg.batch_size:
                _flush_batch(batch_idx, batch_buf)
                batch_idx += 1
                batch_buf = []
        total_rows_seen += 1

    if batch_buf:
        _flush_batch(batch_idx, batch_buf)
        batch_idx += 1

    # Merge completed batch chunks atomically into output_path (with optional dedup)
    seen_keys: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.parent / f".{output_path.name}.tmp.{os.getpid()}"
    written_total = 0
    dedup_dropped = 0
    with tmp_out.open("w", encoding="utf-8") as fout:
        for cf in sorted(chunk_files):
            if not cf.exists():
                continue
            with cf.open("r", encoding="utf-8") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    if dedup_key_fn is not None:
                        obj = json.loads(s)
                        key = dedup_key_fn(obj)
                        if key in seen_keys:
                            dedup_dropped += 1
                            continue
                        seen_keys.add(key)
                    fout.write(s + "\n")
                    written_total += 1
    os.replace(tmp_out, output_path)

    state["completed"] = True
    state["output_rows"] = written_total
    state["dedup_dropped"] = dedup_dropped
    atomic_write_json(effective_state, state)

    if not cfg.keep_chunks and chunk_dir.exists():
        for cf in chunk_dir.glob("batch_*.jsonl"):
            cf.unlink(missing_ok=True)
        try:
            chunk_dir.rmdir()
        except OSError:
            pass

    return {
        "output_path": str(output_path),
        "resumed_from_completed": False,
        "batches_total": batch_idx,
        "batches_computed": batches_computed,
        "batches_skipped_resume": batches_skipped,
        "total_input_rows_scanned": total_rows_seen,
        "input_rows_in_shard": shard_rows_seen,
        "output_rows": written_total,
        "dedup_dropped": dedup_dropped,
        "shard_index": cfg.shard_index,
        "num_shards": cfg.num_shards,
    }


def merge_shards(
    shard_paths: list[Path],
    merged_output_path: Path,
    *,
    dedup_key_fn: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Merges multiple shard JSONL files atomically into one canonical JSONL file."""
    merged_output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = merged_output_path.parent / f".{merged_output_path.name}.tmp.{os.getpid()}"
    seen_keys: set[str] = set()
    rows_read = 0
    rows_written = 0
    dedup_dropped = 0

    with tmp_path.open("w", encoding="utf-8") as fout:
        for sp in sorted(shard_paths):
            if not sp.exists():
                continue
            with sp.open("r", encoding="utf-8") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    rows_read += 1
                    if dedup_key_fn is not None:
                        obj = json.loads(s)
                        k = dedup_key_fn(obj)
                        if k in seen_keys:
                            dedup_dropped += 1
                            continue
                        seen_keys.add(k)
                    fout.write(s + "\n")
                    rows_written += 1

    os.replace(tmp_path, merged_output_path)
    return {
        "merged_output_path": str(merged_output_path),
        "shards_count": len(shard_paths),
        "rows_read": rows_read,
        "rows_written": rows_written,
        "dedup_dropped": dedup_dropped,
        "sha256": sha256_file(merged_output_path),
    }
