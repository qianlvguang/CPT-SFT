#!/usr/bin/env python3
"""SAPO + TIS + CHORD policy-optimization primitives for Mistral 5 Nano LoRA-RL.

Pure-Python reference implementations work everywhere with zero external dependencies
(for local verification & CPU unit tests). When `torch` is installed on the 4xB300
host, tensor inputs automatically dispatch to differentiable PyTorch implementations
compatible with NeMo-RL (`ClippedPGLossFn` plugin) and NeMo AutoModel FSDP2+EP actors.

References:
- SAPO (Qwen Team, arXiv:2511.20347):
    f_{i,t}(r) = (4 / tau_{i,t}) * sigmoid(tau_{i,t} * (r - 1))
    df/dr      = 4 * sigmoid(z) * (1 - sigmoid(z)) = sech^2((tau / 2) * (r - 1))
    with asymmetric tau_neg > tau_pos (default tau_pos=1.0, tau_neg=1.05).
- TIS + seq-mask-tis / ICEPOP:
    w_{i,t} = min(exp(log_pi_actor_old - log_pi_rollout), cap) * 1[max_t |delta| <= seq_max_log_diff]
- CHORD (arXiv:2508.11408):
    L_CHORD = (1 - mu(step)) * L_SAPO + mu(step) * E[phi(p_t) * (-log p_t)], phi(p) = p * (1 - p).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

DEFAULT_TAU_POS = 1.0
DEFAULT_TAU_NEG = 1.05
DEFAULT_TIS_CAP = 3.0
DEFAULT_SEQ_MAX_LOG_DIFF = 2.5
DEFAULT_MISMATCH_WARN_KL = 0.03
DEFAULT_MISMATCH_ABORT_KL = 0.08
DEFAULT_MAX_LOG_RATIO = 20.0

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local macOS stdlib-only environment
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _stable_sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _as_2d_float_lists(vals: Any) -> tuple[list[list[float]], bool]:
    """Normalizes a 1D or 2D Python sequence into 2D float rows; returns (rows, was_1d)."""
    if isinstance(vals, (list, tuple)) and vals and isinstance(vals[0], (list, tuple)):
        return [[float(x) for x in row] for row in vals], False
    if isinstance(vals, (list, tuple)):
        return [[float(x) for x in vals]], True
    raise TypeError(f"Expected sequence of floats or sequences, got {type(vals).__name__}")


def _validate_2d_shapes(a: list[list[float]], b: list[list[float]], name_a: str, name_b: str) -> None:
    if len(a) != len(b):
        raise ValueError(f"Batch size mismatch: {name_a}={len(a)} vs {name_b}={len(b)}")
    for idx, (ra, rb) in enumerate(zip(a, b)):
        if len(ra) != len(rb):
            raise ValueError(f"Row {idx} length mismatch: {name_a}={len(ra)} vs {name_b}={len(rb)}")


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def sapo_soft_gate_py(
    ratio: float,
    advantage: float,
    *,
    tau_pos: float = DEFAULT_TAU_POS,
    tau_neg: float = DEFAULT_TAU_NEG,
) -> tuple[float, float]:
    """Computes SAPO soft gate value f(r) and exact derivative df/dr for a single token."""
    if tau_pos <= 0.0 or tau_neg <= 0.0:
        raise ValueError(f"SAPO temperatures must be > 0, got tau_pos={tau_pos}, tau_neg={tau_neg}")
    tau = float(tau_pos) if advantage > 0.0 else float(tau_neg)
    z = tau * (float(ratio) - 1.0)
    sig = _stable_sigmoid(z)
    gate_val = (4.0 / tau) * sig
    gate_grad = 4.0 * sig * (1.0 - sig)
    return gate_val, gate_grad


def compute_sapo_loss(
    logp: Any,
    old_logp: Any,
    advantages: Any,
    *,
    mask: Any = None,
    tis_weights: Any = None,
    tau_pos: float = DEFAULT_TAU_POS,
    tau_neg: float = DEFAULT_TAU_NEG,
    max_log_ratio: float = DEFAULT_MAX_LOG_RATIO,
) -> dict[str, Any]:
    """Computes token-level SAPO surrogate loss with optional detached TIS weights.

    Supports both pure-Python 1D/2D lists and PyTorch tensors (differentiable wrt `logp`).
    """
    if tau_pos <= 0.0 or tau_neg <= 0.0:
        raise ValueError(f"SAPO requires tau_pos > 0 and tau_neg > 0, got ({tau_pos}, {tau_neg})")
    if max_log_ratio <= 0.0:
        raise ValueError(f"max_log_ratio must be > 0, got {max_log_ratio}")

    warnings: list[str] = []
    if tau_neg <= tau_pos:
        warnings.append(
            f"SAPO recommends tau_neg > tau_pos (e.g. 1.05 > 1.0) for faster negative-advantage decay; "
            f"got tau_pos={tau_pos:g}, tau_neg={tau_neg:g}."
        )

    if _is_torch_tensor(logp):
        old_t = old_logp.detach() if _is_torch_tensor(old_logp) else torch.as_tensor(old_logp, device=logp.device, dtype=logp.dtype)
        adv_t = advantages.detach() if _is_torch_tensor(advantages) else torch.as_tensor(advantages, device=logp.device, dtype=logp.dtype)
        mask_t = (
            torch.ones_like(logp, dtype=logp.dtype)
            if mask is None
            else (mask.to(device=logp.device, dtype=logp.dtype) if _is_torch_tensor(mask) else torch.as_tensor(mask, device=logp.device, dtype=logp.dtype))
        )
        tis_t = (
            torch.ones_like(logp, dtype=logp.dtype)
            if tis_weights is None
            else (
                tis_weights.detach().to(device=logp.device, dtype=logp.dtype)
                if _is_torch_tensor(tis_weights)
                else torch.as_tensor(tis_weights, device=logp.device, dtype=logp.dtype)
            )
        )
        log_ratio = torch.clamp(logp - old_t, min=-max_log_ratio, max=max_log_ratio)
        ratio = torch.exp(log_ratio)
        tau = torch.where(adv_t > 0.0, torch.full_like(adv_t, float(tau_pos)), torch.full_like(adv_t, float(tau_neg)))
        sig = torch.sigmoid(tau * (ratio - 1.0))
        gate = (4.0 / tau) * sig
        per_tok_loss = -tis_t * gate * adv_t * mask_t
        denom = torch.clamp(mask_t.sum(), min=1.0)
        loss = per_tok_loss.sum() / denom

        with torch.no_grad():
            gate_grad = 4.0 * sig * (1.0 - sig)
            valid = mask_t > 0.0
            n_valid = int(valid.sum().item())
            pos_valid = valid & (adv_t > 0.0)
            neg_valid = valid & (adv_t <= 0.0)
            mean_gate_grad = float(gate_grad[valid].mean().item()) if n_valid > 0 else 0.0
            pos_gate_grad = float(gate_grad[pos_valid].mean().item()) if int(pos_valid.sum().item()) > 0 else 0.0
            neg_gate_grad = float(gate_grad[neg_valid].mean().item()) if int(neg_valid.sum().item()) > 0 else 0.0
            mean_ratio = float(ratio[valid].mean().item()) if n_valid > 0 else 1.0
            max_ratio = float(ratio[valid].max().item()) if n_valid > 0 else 1.0

        return {
            "loss": loss,
            "mean_gate_grad_weight": round(mean_gate_grad, 6),
            "pos_gate_grad_mean": round(pos_gate_grad, 6),
            "neg_gate_grad_mean": round(neg_gate_grad, 6),
            "mean_ratio": round(mean_ratio, 6),
            "max_ratio": round(max_ratio, 6),
            "effective_tokens": n_valid,
            "tau_pos": float(tau_pos),
            "tau_neg": float(tau_neg),
            "warnings": warnings,
        }

    lp_rows, _ = _as_2d_float_lists(logp)
    old_rows, _ = _as_2d_float_lists(old_logp)
    adv_rows, _ = _as_2d_float_lists(advantages)
    _validate_2d_shapes(lp_rows, old_rows, "logp", "old_logp")
    _validate_2d_shapes(lp_rows, adv_rows, "logp", "advantages")

    if mask is None:
        m_rows = [[1.0] * len(r) for r in lp_rows]
    else:
        m_rows, _ = _as_2d_float_lists(mask)
        _validate_2d_shapes(lp_rows, m_rows, "logp", "mask")

    if tis_weights is None:
        w_rows = [[1.0] * len(r) for r in lp_rows]
    else:
        w_rows, _ = _as_2d_float_lists(tis_weights)
        _validate_2d_shapes(lp_rows, w_rows, "logp", "tis_weights")

    total_loss = 0.0
    total_mask = 0.0
    eff_tokens = 0
    grad_sum = 0.0
    pos_grad_sum = 0.0
    pos_cnt = 0
    neg_grad_sum = 0.0
    neg_cnt = 0
    ratio_sum = 0.0
    max_ratio = 0.0

    for lp_r, old_r, adv_r, m_r, w_r in zip(lp_rows, old_rows, adv_rows, m_rows, w_rows):
        for lp_v, old_v, adv_v, m_v, w_v in zip(lp_r, old_r, adv_r, m_r, w_r):
            if m_v <= 0.0:
                continue
            log_r = max(-max_log_ratio, min(max_log_ratio, lp_v - old_v))
            ratio = math.exp(log_r)
            gate_val, gate_grad = sapo_soft_gate_py(ratio, adv_v, tau_pos=tau_pos, tau_neg=tau_neg)
            total_loss += -w_v * gate_val * adv_v * m_v
            total_mask += m_v
            eff_tokens += 1
            grad_sum += gate_grad
            ratio_sum += ratio
            if ratio > max_ratio:
                max_ratio = ratio
            if adv_v > 0.0:
                pos_grad_sum += gate_grad
                pos_cnt += 1
            else:
                neg_grad_sum += gate_grad
                neg_cnt += 1

    mean_loss = total_loss / max(1.0, total_mask)
    return {
        "loss": round(mean_loss, 8),
        "mean_gate_grad_weight": round(grad_sum / eff_tokens, 6) if eff_tokens else 0.0,
        "pos_gate_grad_mean": round(pos_grad_sum / pos_cnt, 6) if pos_cnt else 0.0,
        "neg_gate_grad_mean": round(neg_grad_sum / neg_cnt, 6) if neg_cnt else 0.0,
        "mean_ratio": round(ratio_sum / eff_tokens, 6) if eff_tokens else 1.0,
        "max_ratio": round(max_ratio, 6) if eff_tokens else 1.0,
        "effective_tokens": eff_tokens,
        "tau_pos": float(tau_pos),
        "tau_neg": float(tau_neg),
        "warnings": warnings,
    }


def compute_tis_weights(
    actor_old_logp: Any,
    rollout_logp: Any,
    *,
    mask: Any = None,
    cap: float = DEFAULT_TIS_CAP,
    seq_max_log_diff: float = DEFAULT_SEQ_MAX_LOG_DIFF,
    max_log_ratio: float = DEFAULT_MAX_LOG_RATIO,
) -> dict[str, Any]:
    """Computes Truncated Importance Sampling (TIS) + seq-mask-tis outlier guard weights.

    Corrects MXFP4/GDP rollout-vs-actor distribution mismatch when `num_iterations == 1`
    or under quantized rollout engines. Sequences with any valid token exceeding
    `seq_max_log_diff` (when > 0) are masked to 0 weight (ICEPOP / seq-mask-tis).
    """
    if cap <= 0.0:
        raise ValueError(f"TIS cap must be > 0, got {cap}")
    if seq_max_log_diff < 0.0:
        raise ValueError(f"seq_max_log_diff must be >= 0, got {seq_max_log_diff}")

    if _is_torch_tensor(actor_old_logp):
        with torch.no_grad():
            a_t = actor_old_logp.detach()
            r_t = (
                rollout_logp.detach().to(device=a_t.device, dtype=a_t.dtype)
                if _is_torch_tensor(rollout_logp)
                else torch.as_tensor(rollout_logp, device=a_t.device, dtype=a_t.dtype)
            )
            was_1d = a_t.ndim == 1
            a2 = a_t.unsqueeze(0) if was_1d else a_t
            r2 = r_t.unsqueeze(0) if was_1d else r_t
            if mask is None:
                m2 = torch.ones_like(a2, dtype=a2.dtype)
            else:
                mt = mask.detach().to(device=a2.device, dtype=a2.dtype) if _is_torch_tensor(mask) else torch.as_tensor(mask, device=a2.device, dtype=a2.dtype)
                m2 = mt.unsqueeze(0) if was_1d and mt.ndim == 1 else mt

            delta = a2 - r2
            raw_w = torch.exp(torch.clamp(delta, min=-max_log_ratio, max=max_log_ratio))
            capped_w = torch.clamp(raw_w, max=float(cap))
            valid = m2 > 0.0
            abs_delta = torch.where(valid, delta.abs(), torch.zeros_like(delta))
            seq_max = abs_delta.max(dim=-1).values
            if seq_max_log_diff > 0.0:
                keep_seq = seq_max <= float(seq_max_log_diff)
            else:
                keep_seq = torch.ones_like(seq_max, dtype=torch.bool)
            out_w = capped_w * keep_seq.unsqueeze(-1).to(dtype=capped_w.dtype) * valid.to(dtype=capped_w.dtype)

            n_valid = int(valid.sum().item())
            capped_cnt = int(((raw_w > float(cap)) & valid).sum().item())
            masked_seqs = int((~keep_seq).sum().item())
            mean_w = float(out_w[valid].mean().item()) if n_valid > 0 else 1.0
            final_w = out_w.squeeze(0) if was_1d else out_w
            return {
                "weights": final_w,
                "seq_keep_mask": keep_seq.tolist(),
                "capped_fraction": round(capped_cnt / max(1, n_valid), 6),
                "masked_sequences": masked_seqs,
                "total_sequences": int(a2.shape[0]),
                "mean_weight": round(mean_w, 6),
            }

    a_rows, was_1d = _as_2d_float_lists(actor_old_logp)
    r_rows, _ = _as_2d_float_lists(rollout_logp)
    _validate_2d_shapes(a_rows, r_rows, "actor_old_logp", "rollout_logp")
    if mask is None:
        m_rows = [[1.0] * len(r) for r in a_rows]
    else:
        m_rows, _ = _as_2d_float_lists(mask)
        _validate_2d_shapes(a_rows, m_rows, "actor_old_logp", "mask")

    out_rows: list[list[float]] = []
    keep_mask: list[bool] = []
    valid_cnt = 0
    capped_cnt = 0
    w_sum = 0.0
    masked_seqs = 0

    for a_r, r_r, m_r in zip(a_rows, r_rows, m_rows):
        deltas = [a_v - r_v for a_v, r_v in zip(a_r, r_r)]
        max_abs = max((abs(d) for d, m_v in zip(deltas, m_r) if m_v > 0.0), default=0.0)
        keep = (seq_max_log_diff <= 0.0) or (max_abs <= seq_max_log_diff)
        keep_mask.append(keep)
        if not keep:
            masked_seqs += 1
        row_w: list[float] = []
        for d, m_v in zip(deltas, m_r):
            if m_v <= 0.0:
                row_w.append(0.0)
                continue
            valid_cnt += 1
            raw_w = math.exp(max(-max_log_ratio, min(max_log_ratio, d)))
            if raw_w > cap:
                capped_cnt += 1
            val = min(raw_w, cap) if keep else 0.0
            row_w.append(round(val, 8))
            w_sum += val
        out_rows.append(row_w)

    return {
        "weights": out_rows[0] if was_1d else out_rows,
        "seq_keep_mask": keep_mask,
        "capped_fraction": round(capped_cnt / max(1, valid_cnt), 6),
        "masked_sequences": masked_seqs,
        "total_sequences": len(a_rows),
        "mean_weight": round(w_sum / max(1, valid_cnt), 6) if valid_cnt else 1.0,
    }


def chord_mu_schedule(
    step: int,
    *,
    mu_peak: float = 0.4,
    mu_valley: float = 0.05,
    decay_steps: int = 100,
    schedule: str = "cosine",
) -> float:
    """Computes CHORD dynamic SFT anchor weight mu(step) decaying from mu_peak to mu_valley."""
    if not (0.0 <= mu_valley <= mu_peak <= 1.0):
        raise ValueError(f"Expected 0 <= mu_valley <= mu_peak <= 1, got valley={mu_valley}, peak={mu_peak}")
    if decay_steps <= 0 or step >= decay_steps:
        return float(mu_valley)
    if step <= 0:
        return float(mu_peak)
    frac = float(step) / float(decay_steps)
    sched = str(schedule or "cosine").strip().lower()
    if sched == "linear":
        mu = mu_peak - (mu_peak - mu_valley) * frac
    elif sched == "cosine":
        mu = mu_valley + 0.5 * (mu_peak - mu_valley) * (1.0 + math.cos(math.pi * frac))
    else:
        raise ValueError(f"Unsupported CHORD schedule={schedule!r}; expected 'cosine' or 'linear'")
    return round(max(mu_valley, min(mu_peak, mu)), 8)


def compute_chord_sft_loss(
    logp: Any,
    *,
    mask: Any = None,
    mu: float = 0.4,
    enable_phi: bool = True,
) -> dict[str, Any]:
    """Computes CHORD token-weighted SFT auxiliary loss with phi(p) = p * (1 - p).

    `logp` contains the target-token log-probabilities log pi_theta(y*_t | x, y*_<t) <= 0.
    """
    if not (0.0 <= mu <= 1.0):
        raise ValueError(f"CHORD mu must be in [0, 1], got {mu}")

    if _is_torch_tensor(logp):
        mask_t = (
            torch.ones_like(logp, dtype=logp.dtype)
            if mask is None
            else (mask.to(device=logp.device, dtype=logp.dtype) if _is_torch_tensor(mask) else torch.as_tensor(mask, device=logp.device, dtype=logp.dtype))
        )
        with torch.no_grad():
            probs = torch.clamp(torch.exp(torch.clamp(logp.detach(), max=0.0)), min=0.0, max=1.0)
            phi = (probs * (1.0 - probs)) if enable_phi else torch.ones_like(probs)
            valid = mask_t > 0.0
            n_valid = int(valid.sum().item())
            mean_phi = float(phi[valid].mean().item()) if n_valid > 0 else 0.0
        nll = -logp
        denom = torch.clamp(mask_t.sum(), min=1.0)
        sft_loss = (phi * nll * mask_t).sum() / denom
        return {
            "sft_loss": sft_loss,
            "weighted_sft_loss": float(mu) * sft_loss,
            "mu": float(mu),
            "rl_weight": float(1.0 - mu),
            "mean_phi": round(mean_phi, 6),
            "effective_tokens": n_valid,
            "enable_phi": bool(enable_phi),
        }

    lp_rows, _ = _as_2d_float_lists(logp)
    if mask is None:
        m_rows = [[1.0] * len(r) for r in lp_rows]
    else:
        m_rows, _ = _as_2d_float_lists(mask)
        _validate_2d_shapes(lp_rows, m_rows, "logp", "mask")

    loss_num = 0.0
    mask_den = 0.0
    phi_sum = 0.0
    eff_tokens = 0
    for lp_r, m_r in zip(lp_rows, m_rows):
        for lp_v, m_v in zip(lp_r, m_r):
            if m_v <= 0.0:
                continue
            p = max(0.0, min(1.0, math.exp(min(0.0, lp_v))))
            phi_v = (p * (1.0 - p)) if enable_phi else 1.0
            loss_num += phi_v * (-lp_v) * m_v
            mask_den += m_v
            phi_sum += phi_v
            eff_tokens += 1

    sft_loss = loss_num / max(1.0, mask_den)
    return {
        "sft_loss": round(sft_loss, 8),
        "weighted_sft_loss": round(mu * sft_loss, 8),
        "mu": float(mu),
        "rl_weight": round(1.0 - mu, 8),
        "mean_phi": round(phi_sum / eff_tokens, 6) if eff_tokens else 0.0,
        "effective_tokens": eff_tokens,
        "enable_phi": bool(enable_phi),
    }


def combine_sapo_chord_loss(sapo_loss: Any, chord_sft_loss: Any, mu: float) -> Any:
    """Combines L_total = (1 - mu) * L_SAPO + mu * L_SFT^phi."""
    if not (0.0 <= mu <= 1.0):
        raise ValueError(f"CHORD mu must be in [0, 1], got {mu}")
    return (1.0 - float(mu)) * sapo_loss + float(mu) * chord_sft_loss


def compute_mismatch_metrics(
    actor_logp: Any,
    rollout_logp: Any,
    *,
    mask: Any = None,
    warn_kl_threshold: float = DEFAULT_MISMATCH_WARN_KL,
    abort_kl_threshold: float = DEFAULT_MISMATCH_ABORT_KL,
    max_log_ratio: float = DEFAULT_MAX_LOG_RATIO,
) -> dict[str, Any]:
    """Computes train-vs-rollout precision/routing/GDP mismatch diagnostics.

    Uses the non-negative Schulman k3 KL estimator E[exp(delta) - delta - 1]
    where delta = log pi_actor - log pi_rollout, alongside |delta| P95/P99/max.
    """
    if _is_torch_tensor(actor_old := actor_logp):
        a_list = actor_old.detach().cpu().tolist()
        r_list = rollout_logp.detach().cpu().tolist() if _is_torch_tensor(rollout_logp) else rollout_logp
        m_list = mask.detach().cpu().tolist() if _is_torch_tensor(mask) else mask
        actor_logp, rollout_logp, mask = a_list, r_list, m_list

    a_rows, _ = _as_2d_float_lists(actor_logp)
    r_rows, _ = _as_2d_float_lists(rollout_logp)
    _validate_2d_shapes(a_rows, r_rows, "actor_logp", "rollout_logp")
    if mask is None:
        m_rows = [[1.0] * len(r) for r in a_rows]
    else:
        m_rows, _ = _as_2d_float_lists(mask)
        _validate_2d_shapes(a_rows, m_rows, "actor_logp", "mask")

    deltas: list[float] = []
    abs_deltas: list[float] = []
    k3_vals: list[float] = []
    for a_r, r_r, m_r in zip(a_rows, r_rows, m_rows):
        for a_v, r_v, m_v in zip(a_r, r_r, m_r):
            if m_v <= 0.0:
                continue
            d = a_v - r_v
            d_clamped = max(-max_log_ratio, min(max_log_ratio, d))
            k3 = max(0.0, math.exp(d_clamped) - d_clamped - 1.0)
            deltas.append(d)
            abs_deltas.append(abs(d))
            k3_vals.append(k3)

    n = len(deltas)
    if n == 0:
        return {
            "num_tokens": 0,
            "mismatch_kl": 0.0,
            "mismatch_signed_mean": 0.0,
            "mismatch_abs_mean": 0.0,
            "mismatch_p95": 0.0,
            "mismatch_p99": 0.0,
            "mismatch_max": 0.0,
            "alert": "ok",
        }

    abs_sorted = sorted(abs_deltas)
    mismatch_kl = sum(k3_vals) / n
    signed_mean = sum(deltas) / n
    abs_mean = sum(abs_deltas) / n
    p95 = _percentile(abs_sorted, 0.95)
    p99 = _percentile(abs_sorted, 0.99)
    max_d = abs_sorted[-1]

    if mismatch_kl >= abort_kl_threshold:
        alert = "abort"
    elif mismatch_kl >= warn_kl_threshold:
        alert = "warn"
    else:
        alert = "ok"

    return {
        "num_tokens": n,
        "mismatch_kl": round(mismatch_kl, 6),
        "mismatch_signed_mean": round(signed_mean, 6),
        "mismatch_abs_mean": round(abs_mean, 6),
        "mismatch_p95": round(p95, 6),
        "mismatch_p99": round(p99, 6),
        "mismatch_max": round(max_d, 6),
        "alert": alert,
    }
