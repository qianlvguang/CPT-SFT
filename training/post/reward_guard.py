#!/usr/bin/env python3
"""Standalone RL Reward Guard & Group-Aware Deadband.

Detects zero-variance collapse, format collapse, length collapse, and NL-proxy-dominated
groups (`verdict_flat_rate`), optionally writes JSONL telemetry, and flattens
near-zero-variance groups via `apply_deadband` to prevent GRPO/GSPO std-normalization
from amplifying noise.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


class RewardCollapseError(RuntimeError):
    """Raised when REWARD_GUARD_ABORT=1 and a collapse alert fires."""


def _pop_std(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    return math.sqrt(sum((x - mean) ** 2 for x in vals) / n)


def _group_indices(n: int, group_keys: list[Any] | None) -> list[list[int]]:
    if group_keys is None or len(group_keys) != n:
        return [list(range(n))] if n > 0 else []
    buckets: dict[Any, list[int]] = defaultdict(list)
    for idx, key in enumerate(group_keys):
        buckets[key].append(idx)
    return list(buckets.values())


def apply_deadband(
    scores: list[float],
    group_keys: list[Any] | None = None,
    verdict_scores: list[float] | None = None,
    verdict_flat_deadband_override: float | None = None,
    substantive_scores: list[float] | None = None,
    severe_flags: list[bool] | None = None,
    process_flat_deadband_override: float | None = None,
) -> list[float]:
    """Flattens near-zero-variance (or verdict-/process-flat when enabled) groups to their mean."""
    n = len(scores)
    if n < 2:
        return list(scores)

    eps = float(os.environ.get("REWARD_DEADBAND_STD", "1e-3"))
    if "REWARD_VERDICT_FLAT_DEADBAND" in os.environ:
        verdict_flat_eps = float(os.environ["REWARD_VERDICT_FLAT_DEADBAND"])
    elif verdict_flat_deadband_override is not None:
        verdict_flat_eps = float(verdict_flat_deadband_override)
    else:
        verdict_flat_eps = 0.0
    if "REWARD_PROCESS_FLAT_DEADBAND" in os.environ:
        process_flat_eps = float(os.environ["REWARD_PROCESS_FLAT_DEADBAND"])
    elif process_flat_deadband_override is not None:
        process_flat_eps = float(process_flat_deadband_override)
    else:
        process_flat_eps = 0.0
    out = list(scores)

    for idxs in _group_indices(n, group_keys):
        if len(idxs) < 2:
            continue
        g_scores = [scores[i] for i in idxs]
        std_s = _pop_std(g_scores)
        mean_val = round(sum(g_scores) / len(g_scores), 4)
        if eps > 0.0 and std_s < eps:
            for i in idxs:
                out[i] = mean_val
            continue
        if (
            process_flat_eps > 0.0
            and substantive_scores is not None
            and len(substantive_scores) == n
        ):
            g_sub = {round(float(substantive_scores[i]), 6) for i in idxs}
            if len(g_sub) == 1:
                non_severe = [
                    i for i in idxs
                    if not (severe_flags is not None and len(severe_flags) == n and bool(severe_flags[i]))
                ]
                if len(non_severe) >= 2:
                    ns_scores = [scores[i] for i in non_severe]
                    if _pop_std(ns_scores) < process_flat_eps:
                        ns_mean = round(sum(ns_scores) / len(ns_scores), 4)
                        for i in non_severe:
                            out[i] = ns_mean
                continue
        if (
            verdict_flat_eps > 0.0
            and verdict_scores is not None
            and len(verdict_scores) == n
        ):
            g_verdicts = {verdict_scores[i] for i in idxs}
            if len(g_verdicts) == 1 and std_s < verdict_flat_eps:
                for i in idxs:
                    out[i] = mean_val
    return out


class RewardGuard:
    """Per-reward-name collapse monitor with optional abort and JSONL telemetry."""

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        self._states.clear()

    def _get_state(self, name: str, proxy_window: int) -> dict[str, Any]:
        st = self._states.get(name)
        if st is None:
            st = {
                "step": 0,
                "low_std_streak": 0,
                "fmt_streak": 0,
                "len_streak": 0,
                "baseline_lens": [],
                "recent_lens": deque(maxlen=20),
                "proxy_rates": deque(maxlen=max(1, proxy_window)),
                "alerted": set(),
            }
            self._states[name] = st
        elif st["proxy_rates"].maxlen != max(1, proxy_window):
            st["proxy_rates"] = deque(st["proxy_rates"], maxlen=max(1, proxy_window))
        return st

    def observe(
        self,
        name: str,
        scores: list[float],
        lengths: list[int],
        format_fail: list[bool] | None = None,
        group_keys: list[Any] | None = None,
        verdict_scores: list[float] | None = None,
        extra_metrics: dict[str, float] | None = None,
        mode_keys: list[str] | None = None,
    ) -> list[str]:
        if os.environ.get("REWARD_GUARD", "1") == "0":
            return []
        n = len(scores)
        if n == 0:
            return []

        if mode_keys is not None and len(mode_keys) == n and any(str(mk or "").strip() for mk in mode_keys):
            buckets: dict[str, list[int]] = defaultdict(list)
            for idx, raw_mk in enumerate(mode_keys):
                mk = str(raw_mk or "").strip() or "default"
                buckets[mk].append(idx)
            combined_alerts: list[str] = []
            for mk in sorted(buckets):
                idxs = buckets[mk]
                sub_scores = [scores[i] for i in idxs]
                sub_lens = [lengths[i] for i in idxs] if len(lengths) == n else list(lengths)
                sub_fmt = [format_fail[i] for i in idxs] if (format_fail is not None and len(format_fail) == n) else format_fail
                sub_gk = [group_keys[i] for i in idxs] if (group_keys is not None and len(group_keys) == n) else None
                sub_vs = [verdict_scores[i] for i in idxs] if (verdict_scores is not None and len(verdict_scores) == n) else None
                sub_extra: dict[str, Any] = dict(extra_metrics or {})
                sub_extra["mode"] = mk
                stream_alerts = self._observe_single(
                    f"{name}:{mk}",
                    sub_scores,
                    sub_lens,
                    format_fail=sub_fmt,
                    group_keys=sub_gk,
                    verdict_scores=sub_vs,
                    extra_metrics=sub_extra,
                )
                for a in stream_alerts:
                    if a not in combined_alerts:
                        combined_alerts.append(a)
            return combined_alerts

        return self._observe_single(
            name,
            scores,
            lengths,
            format_fail=format_fail,
            group_keys=group_keys,
            verdict_scores=verdict_scores,
            extra_metrics=extra_metrics,
        )

    def _observe_single(
        self,
        name: str,
        scores: list[float],
        lengths: list[int],
        format_fail: list[bool] | None = None,
        group_keys: list[Any] | None = None,
        verdict_scores: list[float] | None = None,
        extra_metrics: dict[str, Any] | None = None,
    ) -> list[str]:
        n = len(scores)
        if n == 0:
            return []

        std_eps = float(os.environ.get("REWARD_GUARD_STD_EPS", "1e-3"))
        patience = max(1, int(os.environ.get("REWARD_GUARD_PATIENCE", "100")))
        len_ratio = float(os.environ.get("REWARD_GUARD_LEN_RATIO", "0.35"))
        baseline_calls = max(1, int(os.environ.get("REWARD_GUARD_BASELINE", "20")))
        abort_on_alert = os.environ.get("REWARD_GUARD_ABORT", "0") == "1"
        telem_path = os.environ.get("REWARD_TELEMETRY_PATH", "").strip()
        telem_every = max(1, int(os.environ.get("REWARD_TELEMETRY_EVERY", "10")))
        proxy_window = max(1, int(os.environ.get("REWARD_GUARD_PROXY_WINDOW", "50")))
        proxy_rate_thresh = float(os.environ.get("REWARD_GUARD_PROXY_RATE", "0.8"))

        st = self._get_state(name, proxy_window)
        st["step"] += 1
        step = st["step"]

        mean_s = sum(scores) / n
        std_s = _pop_std(scores)
        mean_len = sum(lengths) / max(1, len(lengths))
        fmt_rate = (
            sum(1 for f in format_fail if f) / len(format_fail)
            if format_fail
            else 0.0
        )

        # Per-group variance calculation (prevents batch_std from masking all-zero-var groups)
        num_groups = 0
        group_stds: list[float] = []
        zero_var_group_rate: float | None = None
        mean_group_std: float | None = None
        valid_groups = [idxs for idxs in _group_indices(n, group_keys) if len(idxs) >= 2] if (group_keys is not None and len(group_keys) == n) else []
        if valid_groups:
            num_groups = len(valid_groups)
            group_stds = [_pop_std([scores[i] for i in idxs]) for idxs in valid_groups]
            zero_var_cnt = sum(1 for gs in group_stds if gs < std_eps)
            zero_var_group_rate = round(zero_var_cnt / num_groups, 4)
            mean_group_std = round(sum(group_stds) / num_groups, 6)

        # Streaks
        if valid_groups:
            is_zero_var = zero_var_group_rate is not None and zero_var_group_rate >= 1.0
        else:
            is_zero_var = n >= 2 and std_s < std_eps
        if is_zero_var:
            st["low_std_streak"] += 1
        else:
            st["low_std_streak"] = 0

        if format_fail and fmt_rate >= 0.9:
            st["fmt_streak"] += 1
        else:
            st["fmt_streak"] = 0

        if len(st["baseline_lens"]) < baseline_calls:
            st["baseline_lens"].append(mean_len)
        else:
            st["recent_lens"].append(mean_len)
            base_mean = sum(st["baseline_lens"]) / len(st["baseline_lens"])
            recent_mean = sum(st["recent_lens"]) / len(st["recent_lens"])
            if base_mean > 0 and recent_mean < len_ratio * base_mean:
                st["len_streak"] += 1
            else:
                st["len_streak"] = 0

        verdict_flat_rate: float | None = None
        if group_keys is not None and verdict_scores is not None and len(group_keys) == n and len(verdict_scores) == n:
            groups = [idxs for idxs in _group_indices(n, group_keys) if len(idxs) >= 2]
            if groups:
                vf_cnt = 0
                for idxs in groups:
                    v_set = {verdict_scores[i] for i in idxs}
                    g_std = _pop_std([scores[i] for i in idxs])
                    if len(v_set) == 1 and g_std >= std_eps:
                        vf_cnt += 1
                verdict_flat_rate = round(vf_cnt / len(groups), 4)
                st["proxy_rates"].append(verdict_flat_rate)

        newly_fired: list[str] = []
        fatal_alerts: list[str] = []

        if st["low_std_streak"] >= patience and "zero_variance" not in st["alerted"]:
            st["alerted"].add("zero_variance")
            newly_fired.append("zero_variance")
            fatal_alerts.append("zero_variance")
        if st["fmt_streak"] >= patience and "format_collapse" not in st["alerted"]:
            st["alerted"].add("format_collapse")
            newly_fired.append("format_collapse")
            fatal_alerts.append("format_collapse")
        if st["len_streak"] >= patience and "length_collapse" not in st["alerted"]:
            st["alerted"].add("length_collapse")
            newly_fired.append("length_collapse")
            fatal_alerts.append("length_collapse")

        if (
            len(st["proxy_rates"]) == st["proxy_rates"].maxlen
            and (sum(st["proxy_rates"]) / len(st["proxy_rates"])) > proxy_rate_thresh
            and "nl_proxy_dominated" not in st["alerted"]
        ):
            st["alerted"].add("nl_proxy_dominated")
            newly_fired.append("nl_proxy_dominated")

        for alert in newly_fired:
            print(
                f"[REWARD_GUARD][{name}] ALERT {alert} at call {step}: "
                f"mean={mean_s:.4f} std={std_s:.4f} mean_len={mean_len:.1f} fmt_fail={fmt_rate:.3f}",
                file=sys.stderr,
            )

        if telem_path and (step % telem_every == 0 or bool(newly_fired)):
            rank = os.environ.get("RANK", "")
            out_path = Path(f"{telem_path}.rank{rank}" if rank else telem_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "ts": round(time.time(), 3),
                "name": name,
                "step": step,
                "call_index": step,
                "rank": rank or "0",
                "mean": round(mean_s, 4),
                "std": round(std_s, 4),
                "num_groups": num_groups,
                "mean_group_std": mean_group_std,
                "zero_var_group_rate": zero_var_group_rate,
                "mean_len": round(mean_len, 1),
                "format_fail_rate": round(fmt_rate, 4),
                "verdict_flat_rate": verdict_flat_rate,
                "alerts": sorted(st["alerted"]),
            }
            if extra_metrics:
                rec.update(extra_metrics)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if abort_on_alert and fatal_alerts:
            raise RewardCollapseError(
                f"RewardGuard aborted '{name}' at call {step} on {fatal_alerts} "
                f"(mean={mean_s:.4f}, std={std_s:.4f}, mean_len={mean_len:.1f}, fmt_fail={fmt_rate:.3f})"
            )

        return newly_fired


_GUARD_SINGLETON = RewardGuard()


def get_reward_guard() -> RewardGuard:
    return _GUARD_SINGLETON
