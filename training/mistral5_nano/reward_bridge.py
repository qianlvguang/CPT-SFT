#!/usr/bin/env python3
"""Pure-stdlib RL Reward Bridge for Mistral 5 Nano (vLLM / NeMo-RL -> online_audit_v2).

Connects vLLM (`--reasoning-parser mistral` + `vllm_nothink_patch.py`) or NeMo-RL
completions to CPT-SFT's `online_audit_v2` reward engine, enforcing:
- Dual-mode (`no_think` / `effort_low`) strict per-group mode isolation,
- Reconstruction of vLLM `reasoning_content` + `content` into canonical `[THINK]...[/THINK]`,
- Mode-stratified `RewardGuard` streams (`online_audit_v2:no_think`, `online_audit_v2:effort_low`),
- Step-level train-infer `mismatch_kl` / `mismatch_p99` logging (via `sapo_loss.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.mistral5_nano.sapo_loss import (
    DEFAULT_MISMATCH_ABORT_KL,
    DEFAULT_MISMATCH_WARN_KL,
    compute_mismatch_metrics,
)
from training.post.caption_reward_plugins import score_ip_caption_detail
from training.post.online_audit_reward import (
    estimate_tokens,
    score_online_audit_v2_detail,
    split_think_and_answer_strict,
)
from training.post.reward_guard import RewardGuard, apply_deadband, get_reward_guard
from training.post.reward_plugins import score_commodity_audit_detail

VALID_MODES = frozenset({"no_think", "effort_low"})


def reconstruct_mistral_completion(
    content: str,
    reasoning_content: str | None = None,
    *,
    mode: str = "auto",
) -> str:
    """Reconstructs canonical Mistral completion string from vLLM parsed message fields."""
    c_str = str(content or "")
    r_str = str(reasoning_content or "").strip()
    if r_str:
        if "[THINK]" in c_str.upper() or "<THINK>" in c_str.upper():
            return c_str
        return f"[THINK]\n{r_str}\n[/THINK]\n{c_str}"
    return c_str


def _extract_completion_text(item: dict[str, Any], mode: str) -> str:
    if isinstance(item.get("completion"), str):
        return reconstruct_mistral_completion(
            item["completion"],
            item.get("reasoning_content"),
            mode=mode,
        )
    msg = item.get("message")
    if isinstance(msg, dict):
        return reconstruct_mistral_completion(
            str(msg.get("content") or ""),
            msg.get("reasoning_content"),
            mode=mode,
        )
    return reconstruct_mistral_completion(
        str(item.get("content") or ""),
        item.get("reasoning_content"),
        mode=mode,
    )


def _infer_reasoning_mode(item: dict[str, Any], meta: dict[str, Any]) -> str:
    raw = (
        item.get("reasoning_mode")
        or meta.get("reasoning_mode")
        or ("no_think" if meta.get("empty_thinking_block") is True else None)
        or ("no_think" if str(meta.get("thinking_mode") or "").lower() == "off" else None)
        or ("effort_low" if str(meta.get("thinking_mode") or "").lower() == "on" else None)
        or "no_think"
    )
    norm = str(raw).strip().lower()
    if norm in ("off", "none", "nothink", "no_think"):
        return "no_think"
    if norm in ("on", "low", "effort_low", "effort_high", "effort_max"):
        return "effort_low"
    return norm


def _resolve_group_id(item: dict[str, Any], idx: int) -> str:
    for k in ("rollout_group_id", "group_id", "sample_id", "id"):
        v = item.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    prompt = str(item.get("prompt") or "")
    sol = str(item.get("solution") or "")
    if prompt or sol:
        return hashlib.sha1(f"{prompt}\x00{sol}".encode("utf-8")).hexdigest()[:12]
    return f"row_{idx}"


class Mistral5RewardBridge:
    """Bridges Mistral 5 Nano vLLM/NeMo-RL rollouts to CPT-SFT reward + guard + mismatch telemetry."""

    def __init__(
        self,
        *,
        reward_func: str = "online_audit_v2",
        thinking_style: str = "auto",
        telemetry_path: Path | str | None = None,
        mode_stratified_guard: bool = True,
        strict_group_mode_isolation: bool = True,
        mismatch_warn_kl: float = DEFAULT_MISMATCH_WARN_KL,
        mismatch_abort_kl: float = DEFAULT_MISMATCH_ABORT_KL,
        guard: RewardGuard | None = None,
    ) -> None:
        self.reward_func = str(reward_func or "online_audit_v2").strip().lower()
        self.thinking_style = str(thinking_style or "auto").strip().lower()
        self.telemetry_path = Path(telemetry_path) if telemetry_path else None
        self.mode_stratified_guard = bool(mode_stratified_guard)
        self.strict_group_mode_isolation = bool(strict_group_mode_isolation)
        self.mismatch_warn_kl = float(mismatch_warn_kl)
        self.mismatch_abort_kl = float(mismatch_abort_kl)
        self._guard = guard if guard is not None else get_reward_guard()

    def _score_one(
        self,
        completion: str,
        solution: str,
        meta: dict[str, Any],
        prompt: str | None,
    ) -> dict[str, Any]:
        if self.reward_func in ("online_audit_v2", "ood_route_mixed"):
            return score_online_audit_v2_detail(completion, solution, meta=meta, prompt=prompt)
        if self.reward_func == "commodity_audit":
            return score_commodity_audit_detail(completion, solution, meta=meta, prompt=prompt)
        if self.reward_func in ("ip_caption_rl", "ip_fp_suppress"):
            return score_ip_caption_detail(completion, solution, meta=meta)
        raise ValueError(f"Unsupported reward_func={self.reward_func!r}")

    def score_rollout_batch(
        self,
        items: list[dict[str, Any]],
        *,
        step: int | None = None,
    ) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {
                "step": step,
                "scores": [],
                "raw_scores": [],
                "details": [],
                "mode_stats": {},
                "mismatch": None,
                "alerts": [],
                "mixed_mode_groups": [],
            }

        completions: list[str] = []
        modes: list[str] = []
        raw_group_ids: list[str] = []
        details: list[dict[str, Any]] = []
        nothink_leaks: list[bool] = []
        effort_low_think_tokens: list[int] = []

        group_modes: dict[str, set[str]] = defaultdict(set)
        actor_lps: list[list[float]] = []
        rollout_lps: list[list[float]] = []

        for idx, item in enumerate(items):
            base_meta = dict(item.get("meta")) if isinstance(item.get("meta"), dict) else {}
            mode = _infer_reasoning_mode(item, base_meta)
            gid = _resolve_group_id(item, idx)
            group_modes[gid].add(mode)
            raw_group_ids.append(gid)
            modes.append(mode)

            # Enforce mode-appropriate thinking contract and optional thinking_style default
            meta = dict(base_meta)
            meta.setdefault("reasoning_mode", mode)
            meta.setdefault("think_tag_style", "mistral")
            if "thinking_mode" not in meta:
                meta["thinking_mode"] = "off" if mode == "no_think" else "on"
            if self.thinking_style != "auto" and "thinking_style" not in meta:
                meta["thinking_style"] = self.thinking_style

            comp = _extract_completion_text(item, mode)
            sol = str(item.get("solution") or "")
            prompt = item.get("prompt")
            prompt_str = str(prompt) if prompt is not None else None
            completions.append(comp)

            sp = split_think_and_answer_strict(comp, thinking_mode=meta["thinking_mode"])
            if mode == "no_think":
                leaked = bool(sp["has_think"]) or (bool(sp["raw_has_think_tag"]) and not bool(sp["empty_think_block"]))
                nothink_leaks.append(leaked)
            else:
                effort_low_think_tokens.append(estimate_tokens(sp["think"]))

            det = self._score_one(comp, sol, meta, prompt_str)
            details.append(det)

            a_lp = item.get("actor_logprobs")
            r_lp = item.get("rollout_logprobs")
            if isinstance(a_lp, list) and isinstance(r_lp, list) and len(a_lp) == len(r_lp) and a_lp:
                actor_lps.append([float(x) for x in a_lp])
                rollout_lps.append([float(x) for x in r_lp])

        mixed_mode_groups = sorted(g for g, mset in group_modes.items() if len(mset) > 1)
        if mixed_mode_groups and self.strict_group_mode_isolation:
            raise ValueError(
                f"Mixed reasoning modes within the same advantage group(s): {mixed_mode_groups}. "
                "All G rollouts for a prompt must share one mode (no_think OR effort_low)."
            )

        raw_scores = [float(d["score"]) for d in details]
        substantive_scores = [float(d.get("substantive_score", d["score"])) for d in details]
        severe_flags = [float(d.get("h_severe", 0.0)) > 0.0 for d in details]
        lengths = [estimate_tokens(c) for c in completions]
        fmt_fails = [bool(d.get("format_fail")) for d in details]

        # Compound group key guarantees deadband never crosses modes even if strict isolation is disabled
        isolated_group_keys = [f"{g}:{m}" for g, m in zip(raw_group_ids, modes)]

        mismatch: dict[str, Any] | None = None
        if actor_lps and rollout_lps:
            mismatch = compute_mismatch_metrics(
                actor_lps,
                rollout_lps,
                warn_kl_threshold=self.mismatch_warn_kl,
                abort_kl_threshold=self.mismatch_abort_kl,
            )

        extra_metrics: dict[str, Any] = {}
        if mismatch is not None:
            extra_metrics["mismatch_kl"] = mismatch["mismatch_kl"]
            extra_metrics["mismatch_p99"] = mismatch["mismatch_p99"]

        alerts = self._guard.observe(
            self.reward_func,
            raw_scores,
            lengths,
            format_fail=fmt_fails,
            group_keys=isolated_group_keys,
            verdict_scores=substantive_scores,
            extra_metrics=extra_metrics or None,
            mode_keys=modes if self.mode_stratified_guard else None,
        )
        if mismatch is not None and mismatch["alert"] != "ok":
            alerts = list(dict.fromkeys(alerts + [f"mismatch_{mismatch['alert']}"]))

        final_scores = apply_deadband(
            raw_scores,
            group_keys=isolated_group_keys,
            verdict_scores=substantive_scores,
            substantive_scores=substantive_scores,
            severe_flags=severe_flags,
        )

        # Per-mode summary statistics
        mode_stats: dict[str, dict[str, Any]] = {}
        by_mode: dict[str, list[int]] = defaultdict(list)
        for idx, m in enumerate(modes):
            by_mode[m].append(idx)
        for m, idxs in sorted(by_mode.items()):
            ms = [final_scores[i] for i in idxs]
            ml = [lengths[i] for i in idxs]
            mf = [fmt_fails[i] for i in idxs]
            entry: dict[str, Any] = {
                "count": len(idxs),
                "mean_score": round(sum(ms) / len(ms), 4),
                "mean_tokens": round(sum(ml) / len(ml), 1),
                "format_fail_rate": round(sum(1 for f in mf if f) / len(mf), 4),
            }
            if m == "no_think" and nothink_leaks:
                leaks_cnt = sum(1 for x in nothink_leaks if x)
                entry["nothink_leak_rate"] = round(leaks_cnt / len(nothink_leaks), 4)
                entry["nothink_zero_leak_rate"] = round(1.0 - leaks_cnt / len(nothink_leaks), 4)
            if m == "effort_low" and effort_low_think_tokens:
                entry["mean_think_tokens"] = round(
                    sum(effort_low_think_tokens) / len(effort_low_think_tokens), 1
                )
            mode_stats[m] = entry

        if self.telemetry_path is not None:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "ts": round(time.time(), 3),
                "step": step,
                "reward_func": self.reward_func,
                "batch_size": n,
                "mean_score": round(sum(final_scores) / n, 4),
                "mode_stats": mode_stats,
                "mismatch": mismatch,
                "alerts": alerts,
            }
            with self.telemetry_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return {
            "step": step,
            "scores": final_scores,
            "raw_scores": raw_scores,
            "details": details,
            "mode_stats": mode_stats,
            "mismatch": mismatch,
            "alerts": alerts,
            "mixed_mode_groups": mixed_mode_groups,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline replay / telemetry bridge for Mistral 5 Nano RL rollouts."
    )
    parser.add_argument("--input", required=True, type=Path, help="Rollout JSONL file")
    parser.add_argument("--reward-func", default="online_audit_v2")
    parser.add_argument("--thinking-style", default="auto")
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--step", type=int, default=0)
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    bridge = Mistral5RewardBridge(
        reward_func=args.reward_func,
        thinking_style=args.thinking_style,
        telemetry_path=args.telemetry_out,
    )
    res = bridge.score_rollout_batch(rows, step=args.step)
    summary = {k: v for k, v in res.items() if k != "details"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
