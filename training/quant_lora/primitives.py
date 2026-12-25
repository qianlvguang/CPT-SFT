"""Shared OCP MXFP4 (1x32 E8M0) & NVIDIA NVFP4 (1x16 E4M3 + FP32 global) frozen-base LoRA primitives.

Pure-Python routines run everywhere with zero third-party dependencies for offline
verification of quantization roundtrip, E8M0/E4M3 block-scale cliff, sub-grid
dead-zone absorption, and frozen-buffer invariants.

PyTorch GPU classes (`FrozenQuantLinear`, `FrozenQuantGroupedLinear`, plus
backward-compatible `FrozenMXFP4Linear` / `FrozenMXFP4GroupedLinear`) activate
automatically when `torch` is installed on the 4xB300 host.

Design principle:
- Base 4-bit weights remain packed (`uint8`) and strictly frozen (`requires_grad=False`).
- Backward `dx = dy @ W_frozen` dequantizes ONLY the active layer/tile transiently
  (or dispatches to a fused Blackwell grouped kernel such as `MXFP4GroupedMM`),
  immediately releasing the temporary buffer so the full 95B/125B BF16 base is
  never materialized in VRAM.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Mapping, Sequence

MXFP4_BLOCK_SIZE = 32
NVFP4_BLOCK_SIZE = 16
FP4_E2M1_LUT: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
E2M1_MAX = 6.0
_E2M1_MAX = E2M1_MAX
FP8_E4M3_MAX = 448.0


# ---------------------------------------------------------------------------
# Scalar & Nibble Helpers
# ---------------------------------------------------------------------------


def e8m0_to_float(exp_byte: int) -> float:
    """Convert an unsigned E8M0 shared exponent byte (bias 127) to float scale."""
    b = int(exp_byte) & 0xFF
    if b == 255:
        return math.nan
    return math.ldexp(1.0, b - 127)


def float_to_e8m0(scale: float) -> int:
    """Encode a non-negative float scale into the power-of-two E8M0 byte (floor)."""
    if not math.isfinite(scale) or scale <= 0.0:
        return 0
    exp = math.floor(math.log2(scale))
    return max(0, min(254, exp + 127))


def float_to_fp8_e4m3_py(val: float) -> float:
    """Simulate IEEE/OCP FP8 E4M3fn (4 exp bits bias=7, 3 mantissa bits, max=448.0)."""
    x = float(val)
    if not math.isfinite(x) or x == 0.0:
        return 0.0
    sign = -1.0 if math.copysign(1.0, x) < 0 else 1.0
    ax = min(abs(x), FP8_E4M3_MAX)
    # Smallest normal in E4M3fn (bias=7, min normal exp = 1 - 7 = -6): 2^-6 = 1/64
    min_normal = math.ldexp(1.0, -6)
    if ax < min_normal:
        # Subnormal step: 2^-9
        sub_step = math.ldexp(1.0, -9)
        q = round(ax / sub_step) * sub_step
        return sign * q
    exp = math.floor(math.log2(ax))
    # Cap exponent at 8 (max finite E4M3fn is 1.75 * 2^8 = 448.0; 1.875*2^8 is NaN)
    if exp > 8:
        return sign * FP8_E4M3_MAX
    mant = ax / math.ldexp(1.0, exp)  # in [1.0, 2.0)
    mant_q = round((mant - 1.0) * 8.0) / 8.0
    if mant_q >= 1.0:
        exp += 1
        mant_q = 0.0
    q_val = (1.0 + mant_q) * math.ldexp(1.0, exp)
    if q_val > FP8_E4M3_MAX:
        q_val = FP8_E4M3_MAX
    return sign * q_val


def _quantize_e2m1_nibble(val: float) -> int:
    if val == 0.0:
        return 0
    sign = 8 if math.copysign(1.0, val) < 0 else 0
    aval = min(abs(val), E2M1_MAX)
    best_code = 0
    best_err = math.inf
    for code in range(8):
        err = abs(aval - FP4_E2M1_LUT[code])
        if err < best_err:
            best_err = err
            best_code = code
    return sign | best_code


def _pad_to_block(values: Sequence[float], block_size: int) -> tuple[list[float], int]:
    vals = [float(v) for v in values]
    rem = len(vals) % block_size
    if rem == 0:
        return vals, 0
    pad_len = block_size - rem
    vals.extend([0.0] * pad_len)
    return vals, pad_len


# ---------------------------------------------------------------------------
# Pure-Python OCP MXFP4 (1x32 E2M1 + E8M0 power-of-two scale)
# ---------------------------------------------------------------------------


def quantize_mxfp4_block_py(values: Sequence[float]) -> tuple[bytes, int]:
    """Quantize 32 floats into 16 packed E2M1 bytes + 1 E8M0 scale byte."""
    if len(values) != MXFP4_BLOCK_SIZE:
        raise ValueError(f"Expected {MXFP4_BLOCK_SIZE} values, got {len(values)}")
    amax = max(abs(float(v)) for v in values)
    if amax == 0.0:
        return bytes(MXFP4_BLOCK_SIZE // 2), 127
    scale_byte = float_to_e8m0(amax / E2M1_MAX)
    scale = e8m0_to_float(scale_byte)
    # Round up exponent if scaled amax exceeds E2M1 representable range
    if (amax / scale) > E2M1_MAX and scale_byte < 254:
        scale_byte += 1
        scale = e8m0_to_float(scale_byte)

    out = bytearray(MXFP4_BLOCK_SIZE // 2)
    for i in range(0, MXFP4_BLOCK_SIZE, 2):
        lo = _quantize_e2m1_nibble(float(values[i]) / scale)
        hi = _quantize_e2m1_nibble(float(values[i + 1]) / scale)
        out[i // 2] = (hi << 4) | lo
    return bytes(out), scale_byte


def dequantize_mxfp4_block_py(packed: bytes, scale_byte: int) -> list[float]:
    """Unpack 16 MXFP4 bytes + 1 E8M0 scale byte back to 32 floats."""
    if len(packed) != MXFP4_BLOCK_SIZE // 2:
        raise ValueError(
            f"Expected {MXFP4_BLOCK_SIZE // 2} packed bytes, got {len(packed)}"
        )
    scale = e8m0_to_float(scale_byte)
    out: list[float] = []
    for byte in packed:
        lo = byte & 0x0F
        hi = (byte >> 4) & 0x0F
        out.append(FP4_E2M1_LUT[lo] * scale)
        out.append(FP4_E2M1_LUT[hi] * scale)
    return out


def quantize_mxfp4_matrix_py(values: Sequence[float]) -> tuple[bytes, list[int], int]:
    """Quantize a flat float sequence into packed MXFP4 bytes + E8M0 scale bytes."""
    padded, pad_len = _pad_to_block(values, MXFP4_BLOCK_SIZE)
    packed_all = bytearray()
    scales: list[int] = []
    for start in range(0, len(padded), MXFP4_BLOCK_SIZE):
        blk_packed, s_byte = quantize_mxfp4_block_py(padded[start : start + MXFP4_BLOCK_SIZE])
        packed_all.extend(blk_packed)
        scales.append(s_byte)
    return bytes(packed_all), scales, pad_len


def dequantize_mxfp4_matrix_py(
    packed: bytes, scales: Sequence[int], pad_len: int = 0
) -> list[float]:
    """Dequantize packed MXFP4 bytes + E8M0 scale bytes back to floats."""
    blk_bytes = MXFP4_BLOCK_SIZE // 2
    if len(packed) != len(scales) * blk_bytes:
        raise ValueError(
            f"MXFP4 length mismatch: {len(packed)} bytes vs {len(scales)} blocks"
        )
    out: list[float] = []
    for idx, s_byte in enumerate(scales):
        chunk = packed[idx * blk_bytes : (idx + 1) * blk_bytes]
        out.extend(dequantize_mxfp4_block_py(chunk, s_byte))
    if pad_len > 0:
        out = out[:-pad_len]
    return out


# ---------------------------------------------------------------------------
# Pure-Python NVIDIA NVFP4 (1x16 E2M1 + FP8 E4M3 block scale + FP32 global)
# ---------------------------------------------------------------------------


def compute_nvfp4_global_scale_py(values: Sequence[float]) -> float:
    """Compute scalar FP32 global tensor scale = amax / (E2M1_MAX * FP8_E4M3_MAX)."""
    amax = max((abs(float(v)) for v in values), default=0.0)
    if amax <= 0.0:
        return 1.0 / (E2M1_MAX * FP8_E4M3_MAX)
    return max(amax / (E2M1_MAX * FP8_E4M3_MAX), 1e-12)


def quantize_nvfp4_block_py(
    values: Sequence[float], global_scale: float
) -> tuple[bytes, float]:
    """Quantize 16 floats into 8 packed E2M1 bytes + 1 FP8-E4M3 block scale."""
    if len(values) != NVFP4_BLOCK_SIZE:
        raise ValueError(f"Expected {NVFP4_BLOCK_SIZE} values, got {len(values)}")
    if global_scale <= 0.0 or not math.isfinite(global_scale):
        raise ValueError(f"global_scale must be positive finite, got {global_scale}")
    amax = max(abs(float(v)) for v in values)
    if amax == 0.0:
        return bytes(NVFP4_BLOCK_SIZE // 2), float_to_fp8_e4m3_py(1.0)
    raw_block_scale = amax / (E2M1_MAX * global_scale)
    block_scale = max(float_to_fp8_e4m3_py(raw_block_scale), math.ldexp(1.0, -9))
    eff_scale = block_scale * global_scale

    out = bytearray(NVFP4_BLOCK_SIZE // 2)
    for i in range(0, NVFP4_BLOCK_SIZE, 2):
        lo = _quantize_e2m1_nibble(float(values[i]) / eff_scale)
        hi = _quantize_e2m1_nibble(float(values[i + 1]) / eff_scale)
        out[i // 2] = (hi << 4) | lo
    return bytes(out), block_scale


def dequantize_nvfp4_block_py(
    packed: bytes, block_scale_e4m3: float, global_scale: float
) -> list[float]:
    """Unpack 8 NVFP4 bytes + FP8-E4M3 block scale + FP32 global scale to 16 floats."""
    if len(packed) != NVFP4_BLOCK_SIZE // 2:
        raise ValueError(
            f"Expected {NVFP4_BLOCK_SIZE // 2} packed bytes, got {len(packed)}"
        )
    eff_scale = float(block_scale_e4m3) * float(global_scale)
    out: list[float] = []
    for byte in packed:
        lo = byte & 0x0F
        hi = (byte >> 4) & 0x0F
        out.append(FP4_E2M1_LUT[lo] * eff_scale)
        out.append(FP4_E2M1_LUT[hi] * eff_scale)
    return out


def quantize_nvfp4_matrix_py(
    values: Sequence[float],
    global_scale: float | None = None,
) -> tuple[bytes, list[float], float, int]:
    """Quantize flat floats into packed NVFP4 bytes + E4M3 block scales + FP32 global scale."""
    padded, pad_len = _pad_to_block(values, NVFP4_BLOCK_SIZE)
    g_scale = (
        compute_nvfp4_global_scale_py(padded)
        if global_scale is None
        else float(global_scale)
    )
    packed_all = bytearray()
    block_scales: list[float] = []
    for start in range(0, len(padded), NVFP4_BLOCK_SIZE):
        blk_packed, blk_s = quantize_nvfp4_block_py(
            padded[start : start + NVFP4_BLOCK_SIZE], g_scale
        )
        packed_all.extend(blk_packed)
        block_scales.append(blk_s)
    return bytes(packed_all), block_scales, g_scale, pad_len


def dequantize_nvfp4_matrix_py(
    packed: bytes,
    block_scales: Sequence[float],
    global_scale: float,
    pad_len: int = 0,
) -> list[float]:
    """Dequantize packed NVFP4 bytes + E4M3 block scales + global scale back to floats."""
    blk_bytes = NVFP4_BLOCK_SIZE // 2
    if len(packed) != len(block_scales) * blk_bytes:
        raise ValueError(
            f"NVFP4 length mismatch: {len(packed)} bytes vs {len(block_scales)} blocks"
        )
    out: list[float] = []
    for idx, blk_s in enumerate(block_scales):
        chunk = packed[idx * blk_bytes : (idx + 1) * blk_bytes]
        out.extend(dequantize_nvfp4_block_py(chunk, blk_s, global_scale))
    if pad_len > 0:
        out = out[:-pad_len]
    return out


# ---------------------------------------------------------------------------
# Scale-Cliff, Bit-Flip & Re-Quantization Drift Analytics (Pure Python)
# ---------------------------------------------------------------------------


def _unpack_nibbles(packed: bytes, n_elems: int) -> list[int]:
    out: list[int] = []
    for byte in packed:
        out.append(byte & 0x0F)
        out.append((byte >> 4) & 0x0F)
    return out[:n_elems]


def compute_block_scale_flip_rate(
    base_values: Sequence[float],
    updated_values: Sequence[float],
    *,
    fmt: str = "mxfp4",
) -> dict[str, Any]:
    """Measure block-scale flip rate, E2M1 code flip rate, and max scale jump ratio."""
    if len(base_values) != len(updated_values):
        raise ValueError(
            f"Length mismatch: {len(base_values)} vs {len(updated_values)}"
        )
    n = len(base_values)
    fmt_l = fmt.lower().strip()
    if fmt_l == "mxfp4":
        p0, s0, _ = quantize_mxfp4_matrix_py(base_values)
        p1, s1, _ = quantize_mxfp4_matrix_py(updated_values)
        eff_s0 = [e8m0_to_float(b) for b in s0]
        eff_s1 = [e8m0_to_float(b) for b in s1]
        global_changed = False
        scale_flips = sum(1 for a, b in zip(s0, s1) if a != b)
    elif fmt_l == "nvfp4":
        p0, bs0, g0, _ = quantize_nvfp4_matrix_py(base_values)
        p1, bs1, g1, _ = quantize_nvfp4_matrix_py(updated_values)
        eff_s0 = [b * g0 for b in bs0]
        eff_s1 = [b * g1 for b in bs1]
        global_changed = abs(g1 - g0) > 1e-12 * max(abs(g0), abs(g1), 1.0)
        scale_flips = sum(
            1
            for a, b in zip(eff_s0, eff_s1)
            if abs(a - b) > 1e-12 * max(abs(a), abs(b), 1.0)
        )
    else:
        raise ValueError(f"Unsupported fmt={fmt!r}; expected 'mxfp4' or 'nvfp4'")

    nib0 = _unpack_nibbles(p0, n)
    nib1 = _unpack_nibbles(p1, n)
    code_flips = sum(1 for a, b in zip(nib0, nib1) if a != b)

    max_ratio = 1.0
    for a, b in zip(eff_s0, eff_s1):
        if a > 0.0 and b > 0.0:
            ratio = max(a / b, b / a)
            if ratio > max_ratio:
                max_ratio = ratio

    num_blocks = max(len(eff_s0), 1)
    return {
        "format": fmt_l,
        "num_elements": n,
        "num_blocks": len(eff_s0),
        "scale_flipped_blocks": scale_flips,
        "scale_flip_rate": scale_flips / num_blocks,
        "global_scale_changed": global_changed,
        "code_flip_rate": code_flips / max(n, 1),
        "max_scale_ratio": max_ratio,
    }


def analyze_requant_drift_py(
    base_values: Sequence[float],
    delta_values: Sequence[float],
    *,
    fmt: str = "mxfp4",
) -> dict[str, Any]:
    """Quantify dead-zone absorption, block-scale collateral shock, and SNR on W_4bit + delta -> W_4bit'."""
    if len(base_values) != len(delta_values):
        raise ValueError(
            f"Length mismatch: {len(base_values)} vs {len(delta_values)}"
        )
    fmt_l = fmt.lower().strip()
    if fmt_l == "mxfp4":
        p0, s0, pad0 = quantize_mxfp4_matrix_py(base_values)
        w0 = dequantize_mxfp4_matrix_py(p0, s0, pad0)
        merged_exact = [a + float(d) for a, d in zip(w0, delta_values)]
        p1, s1, pad1 = quantize_mxfp4_matrix_py(merged_exact)
        w1 = dequantize_mxfp4_matrix_py(p1, s1, pad1)
    elif fmt_l == "nvfp4":
        p0, bs0, g0, pad0 = quantize_nvfp4_matrix_py(base_values)
        w0 = dequantize_nvfp4_matrix_py(p0, bs0, g0, pad0)
        merged_exact = [a + float(d) for a, d in zip(w0, delta_values)]
        p1, bs1, g1, pad1 = quantize_nvfp4_matrix_py(merged_exact)
        w1 = dequantize_nvfp4_matrix_py(p1, bs1, g1, pad1)
    else:
        raise ValueError(f"Unsupported fmt={fmt!r}; expected 'mxfp4' or 'nvfp4'")

    flip_stats = compute_block_scale_flip_rate(w0, merged_exact, fmt=fmt_l)

    nonzero_delta = 0
    dead_zone_absorbed = 0
    zero_delta = 0
    collateral_damaged = 0
    delta_sq = 0.0
    err_sq = 0.0
    eff_sq = 0.0
    dot_d_eff = 0.0

    for a, d_raw, b, exact in zip(w0, delta_values, w1, merged_exact):
        d = float(d_raw)
        eff = b - a
        err = b - exact
        delta_sq += d * d
        err_sq += err * err
        eff_sq += eff * eff
        dot_d_eff += d * eff
        if abs(d) > 1e-12:
            nonzero_delta += 1
            if abs(eff) <= 1e-12:
                dead_zone_absorbed += 1
        else:
            zero_delta += 1
            if abs(eff) > 1e-12:
                collateral_damaged += 1

    delta_norm = math.sqrt(delta_sq)
    err_norm = math.sqrt(err_sq)
    eff_norm = math.sqrt(eff_sq)
    if err_sq <= 1e-24:
        snr_db = math.inf
    elif delta_sq <= 1e-24:
        snr_db = -math.inf
    else:
        snr_db = 10.0 * math.log10(delta_sq / err_sq)

    cosine = (
        dot_d_eff / (delta_norm * eff_norm)
        if delta_norm > 1e-12 and eff_norm > 1e-12
        else 0.0
    )

    return {
        **flip_stats,
        "nonzero_delta_count": nonzero_delta,
        "dead_zone_absorbed_ratio": (
            dead_zone_absorbed / nonzero_delta if nonzero_delta > 0 else 0.0
        ),
        "zero_delta_count": zero_delta,
        "collateral_damaged_ratio": (
            collateral_damaged / zero_delta if zero_delta > 0 else 0.0
        ),
        "delta_frobenius_norm": delta_norm,
        "requant_error_frobenius_norm": err_norm,
        "delta_snr_db": snr_db,
        "effective_delta_cosine": cosine,
    }


# ---------------------------------------------------------------------------
# Frozen-4bit State & SHA-256 Bit-Identity Audit (Works with or without Torch)
# ---------------------------------------------------------------------------


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw packed 4-bit weight/scale bytes."""
    return hashlib.sha256(data).hexdigest()


def _extract_buffer_bytes(buf: Any) -> bytes | None:
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return bytes(buf)
    # PyTorch tensor support without importing torch unconditionally
    if hasattr(buf, "detach") and hasattr(buf, "cpu") and hasattr(buf, "numpy"):
        try:
            return buf.detach().cpu().contiguous().numpy().tobytes()
        except Exception:
            return None
    if hasattr(buf, "raw_bytes") and isinstance(buf.raw_bytes, (bytes, bytearray)):
        return bytes(buf.raw_bytes)
    return None


def _extract_nbytes(tensor_like: Any) -> int:
    if isinstance(tensor_like, (bytes, bytearray, memoryview)):
        return len(tensor_like)
    if hasattr(tensor_like, "numel") and hasattr(tensor_like, "element_size"):
        return int(tensor_like.numel()) * int(tensor_like.element_size())
    if hasattr(tensor_like, "nbytes"):
        return int(tensor_like.nbytes)
    return 0


def _extract_numel(tensor_like: Any) -> int:
    if isinstance(tensor_like, (bytes, bytearray, memoryview)):
        return len(tensor_like)
    if hasattr(tensor_like, "numel"):
        return int(tensor_like.numel())
    return 0


def verify_frozen_4bit_state(
    model_or_snapshot: Any,
    *,
    max_packed_vram_gib: float | None = None,
    expected_checksums: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Audit frozen 4-bit MXFP4/NVFP4 state, VRAM watermark, and bit-identity checksums.

    Accepts either:
    - a PyTorch `nn.Module` (with `named_parameters()` & `named_buffers()`), OR
    - a lightweight dict snapshot `{"parameters": {...}, "buffers": {...}}` for offline tests.
    """
    trainable = 0
    frozen = 0
    bad_buffers: list[str] = []
    packed_bytes_total = 0
    actual_checksums: dict[str, str] = {}
    mutated_checksums: list[str] = []
    missing_checksums: list[str] = []

    if isinstance(model_or_snapshot, Mapping):
        params_iter = list((model_or_snapshot.get("parameters") or {}).items())
        bufs_iter = list((model_or_snapshot.get("buffers") or {}).items())
    else:
        params_iter = list(model_or_snapshot.named_parameters())
        bufs_iter = list(model_or_snapshot.named_buffers())

    for _, param in params_iter:
        req_grad = bool(getattr(param, "requires_grad", False))
        n_el = _extract_numel(param)
        if req_grad:
            trainable += n_el
        else:
            frozen += n_el

    quant_markers = ("packed_weight", "scales", "weight_scale", "global_scale", "qweight")
    for name, buf in bufs_iter:
        is_quant = any(m in name for m in quant_markers)
        if is_quant:
            packed_bytes_total += _extract_nbytes(buf)
            if bool(getattr(buf, "requires_grad", False)):
                bad_buffers.append(name)
            raw = _extract_buffer_bytes(buf)
            if raw is not None:
                actual_checksums[name] = compute_bytes_sha256(raw)

    if expected_checksums:
        for key, exp_hex in expected_checksums.items():
            if key not in actual_checksums:
                missing_checksums.append(key)
            elif actual_checksums[key] != exp_hex:
                mutated_checksums.append(key)

    packed_gib = packed_bytes_total / (1024.0**3)
    vram_ok = True
    if max_packed_vram_gib is not None and packed_gib > float(max_packed_vram_gib):
        vram_ok = False

    ok = (
        len(bad_buffers) == 0
        and vram_ok
        and len(mutated_checksums) == 0
        and len(missing_checksums) == 0
    )
    return {
        "trainable_params": trainable,
        "frozen_params": frozen,
        "trainable_pct": round(100.0 * trainable / max(trainable + frozen, 1), 4),
        "packed_vram_gib": round(packed_gib, 6),
        "max_packed_vram_gib": max_packed_vram_gib,
        "vram_within_budget": vram_ok,
        "unfrozen_4bit_buffers": bad_buffers,
        "unfrozen_mxfp4_buffers": bad_buffers,  # backward-compat alias
        "checksums": actual_checksums,
        "mutated_checksums": mutated_checksums,
        "missing_checksums": missing_checksums,
        "ok": ok,
    }


# ---------------------------------------------------------------------------
# Optional PyTorch GPU Primitives (Activate automatically on 4xB300 host)
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


if _HAS_TORCH:

    def dequantize_mxfp4_tensor(
        packed_u8: "torch.Tensor",
        scales_u8: "torch.Tensor",
        dtype: "torch.dtype" = torch.bfloat16,
    ) -> "torch.Tensor":
        """Vectorized OCP MXFP4 (E2M1 + block-32 E8M0) transient GPU dequantization."""
        lut = torch.tensor(FP4_E2M1_LUT, device=packed_u8.device, dtype=dtype)
        lo = (packed_u8 & 0x0F).to(torch.long)
        hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
        vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(*packed_u8.shape[:-1], -1)
        scale_exp = scales_u8.to(torch.int32) - 127
        scales = torch.ldexp(
            torch.ones_like(scale_exp, dtype=torch.float32), scale_exp
        ).to(dtype)
        scales = scales.repeat_interleave(MXFP4_BLOCK_SIZE, dim=-1)
        return vals * scales

    def dequantize_nvfp4_tensor(
        packed_u8: "torch.Tensor",
        block_scales: "torch.Tensor",
        global_scale: "torch.Tensor",
        dtype: "torch.dtype" = torch.bfloat16,
    ) -> "torch.Tensor":
        """Vectorized NVFP4 (E2M1 + block-16 E4M3 + FP32 global scale) transient GPU dequant."""
        lut = torch.tensor(FP4_E2M1_LUT, device=packed_u8.device, dtype=dtype)
        lo = (packed_u8 & 0x0F).to(torch.long)
        hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
        vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(*packed_u8.shape[:-1], -1)
        eff_scales = (block_scales.float() * global_scale.float()).to(dtype)
        eff_scales = eff_scales.repeat_interleave(NVFP4_BLOCK_SIZE, dim=-1)
        return vals * eff_scales

    class _FrozenQuantLinearFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: "torch.Tensor",
            packed_w: "torch.Tensor",
            scales_w: "torch.Tensor",
            global_scale: "torch.Tensor | None",
            lora_a: "torch.Tensor",
            lora_b: "torch.Tensor",
            scaling: float,
            fmt: str,
            bias: "torch.Tensor | None" = None,
            fused_fwd_fn: Callable[..., "torch.Tensor"] | None = None,
        ) -> "torch.Tensor":
            ctx.save_for_backward(x, packed_w, scales_w, lora_a, lora_b)
            ctx.global_scale = global_scale
            ctx.scaling = scaling
            ctx.fmt = fmt
            ctx.has_bias = bias is not None

            if fused_fwd_fn is not None:
                base_out = fused_fwd_fn(x, packed_w, scales_w, global_scale, bias)
            else:
                if fmt == "mxfp4":
                    w_tmp = dequantize_mxfp4_tensor(packed_w, scales_w, dtype=x.dtype)
                else:
                    assert global_scale is not None
                    w_tmp = dequantize_nvfp4_tensor(
                        packed_w, scales_w, global_scale, dtype=x.dtype
                    )
                base_out = F.linear(x, w_tmp, bias)
                del w_tmp

            lora_out = F.linear(F.linear(x, lora_a.to(x.dtype)), lora_b.to(x.dtype))
            return base_out + lora_out * scaling

        @staticmethod
        def backward(ctx: Any, grad_out: "torch.Tensor") -> tuple[Any, ...]:
            x, packed_w, scales_w, lora_a, lora_b = ctx.saved_tensors
            scaling = ctx.scaling
            g_2d = grad_out.reshape(-1, grad_out.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])

            a_dt = lora_a.to(grad_out.dtype)
            b_dt = lora_b.to(grad_out.dtype)
            xa = x_2d @ a_dt.t()
            grad_b = ((g_2d.t() @ xa) * scaling).to(lora_b.dtype)
            gb = g_2d @ b_dt
            grad_a = ((gb.t() @ x_2d) * scaling).to(lora_a.dtype)
            grad_bias = g_2d.sum(dim=0) if ctx.has_bias else None

            grad_x = None
            if ctx.needs_input_grad[0]:
                # 1D block scaling is along K (in_features); backward reduces along N (out_features),
                # so transient per-layer dequantization is mathematically required for dx.
                if ctx.fmt == "mxfp4":
                    w_tmp = dequantize_mxfp4_tensor(
                        packed_w, scales_w, dtype=grad_out.dtype
                    )
                else:
                    assert ctx.global_scale is not None
                    w_tmp = dequantize_nvfp4_tensor(
                        packed_w, scales_w, ctx.global_scale, dtype=grad_out.dtype
                    )
                grad_x_2d = g_2d @ w_tmp + (gb @ a_dt) * scaling
                del w_tmp
                grad_x = grad_x_2d.reshape_as(x)

            return (
                grad_x,
                None,
                None,
                None,
                grad_a,
                grad_b,
                None,
                None,
                grad_bias,
                None,
            )

    class FrozenQuantLinear(nn.Module):
        """Frozen packed 4-bit (MXFP4 or NVFP4) linear layer + trainable LoRA adapter."""

        def __init__(
            self,
            packed_weight: "torch.Tensor",
            scales: "torch.Tensor",
            *,
            fmt: str = "mxfp4",
            global_scale: "torch.Tensor | None" = None,
            rank: int = 16,
            alpha: float = 32.0,
            bias: "torch.Tensor | None" = None,
            lora_dtype: "torch.dtype" = torch.bfloat16,
            fused_fwd_fn: Callable[..., "torch.Tensor"] | None = None,
        ) -> None:
            super().__init__()
            fmt_l = fmt.lower().strip()
            if fmt_l not in ("mxfp4", "nvfp4"):
                raise ValueError(f"Unsupported fmt={fmt!r}; expected 'mxfp4' or 'nvfp4'")
            if fmt_l == "nvfp4" and global_scale is None:
                raise ValueError("global_scale tensor is required for fmt='nvfp4'")

            out_features, half_in = packed_weight.shape
            in_features = half_in * 2
            self.fmt = fmt_l
            self.fused_fwd_fn = fused_fwd_fn
            self.register_buffer("packed_weight", packed_weight.detach().clone())
            self.register_buffer("scales", scales.detach().clone())
            self.packed_weight.requires_grad_(False)
            self.scales.requires_grad_(False)
            if global_scale is not None:
                self.register_buffer("global_scale", global_scale.detach().clone())
                self.global_scale.requires_grad_(False)
            else:
                self.global_scale = None
            if bias is not None:
                self.register_buffer("bias", bias.detach().clone())
                self.bias.requires_grad_(False)
            else:
                self.bias = None

            self.scaling = float(alpha) / float(rank)
            self.lora_a = nn.Parameter(
                torch.empty(
                    rank, in_features, device=packed_weight.device, dtype=lora_dtype
                )
            )
            self.lora_b = nn.Parameter(
                torch.zeros(
                    out_features, rank, device=packed_weight.device, dtype=lora_dtype
                )
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return _FrozenQuantLinearFn.apply(
                x,
                self.packed_weight,
                self.scales,
                self.global_scale,
                self.lora_a,
                self.lora_b,
                self.scaling,
                self.fmt,
                self.bias,
                self.fused_fwd_fn,
            )

    class FrozenQuantGroupedLinear(nn.Module):
        """3D frozen packed MXFP4/NVFP4 MoE experts [E, out, in//2] + Grouped LoRA.

        Supports optional `fused_grouped_fn` (e.g. NeMo AutoModel `MXFP4GroupedMM`
        or Blackwell CUTLASS/Triton grouped kernel) so production B300 runs avoid
        per-expert Python dispatch loops.
        """

        def __init__(
            self,
            packed_weight: "torch.Tensor",
            scales: "torch.Tensor",
            *,
            fmt: str = "mxfp4",
            global_scale: "torch.Tensor | None" = None,
            rank: int = 8,
            alpha: float = 16.0,
            lora_dtype: "torch.dtype" = torch.bfloat16,
            fused_grouped_fn: Callable[..., "torch.Tensor"] | None = None,
        ) -> None:
            super().__init__()
            fmt_l = fmt.lower().strip()
            if fmt_l not in ("mxfp4", "nvfp4"):
                raise ValueError(f"Unsupported fmt={fmt!r}; expected 'mxfp4' or 'nvfp4'")
            if fmt_l == "nvfp4" and global_scale is None:
                raise ValueError("global_scale tensor is required for fmt='nvfp4'")

            num_experts, out_features, half_in = packed_weight.shape
            in_features = half_in * 2
            self.fmt = fmt_l
            self.num_experts = num_experts
            self.fused_grouped_fn = fused_grouped_fn
            self.register_buffer("packed_weight", packed_weight.detach().clone())
            self.register_buffer("scales", scales.detach().clone())
            self.packed_weight.requires_grad_(False)
            self.scales.requires_grad_(False)
            if global_scale is not None:
                self.register_buffer("global_scale", global_scale.detach().clone())
                self.global_scale.requires_grad_(False)
            else:
                self.global_scale = None

            self.scaling = float(alpha) / float(rank)
            self.lora_a = nn.Parameter(
                torch.empty(
                    num_experts,
                    rank,
                    in_features,
                    device=packed_weight.device,
                    dtype=lora_dtype,
                )
            )
            self.lora_b = nn.Parameter(
                torch.zeros(
                    num_experts,
                    out_features,
                    rank,
                    device=packed_weight.device,
                    dtype=lora_dtype,
                )
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(
            self,
            x: "torch.Tensor",
            expert_idx: int | None = None,
            tokens_per_expert: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            if self.fused_grouped_fn is not None and tokens_per_expert is not None:
                return self.fused_grouped_fn(
                    x,
                    self.packed_weight,
                    self.scales,
                    self.global_scale,
                    self.lora_a,
                    self.lora_b,
                    self.scaling,
                    tokens_per_expert,
                )
            if expert_idx is None:
                raise ValueError(
                    "Provide either expert_idx (fallback path) or fused_grouped_fn + tokens_per_expert."
                )
            g_scale = (
                self.global_scale[expert_idx]
                if (self.global_scale is not None and self.global_scale.ndim > 0)
                else self.global_scale
            )
            return _FrozenQuantLinearFn.apply(
                x,
                self.packed_weight[expert_idx],
                self.scales[expert_idx],
                g_scale,
                self.lora_a[expert_idx],
                self.lora_b[expert_idx],
                self.scaling,
                self.fmt,
                None,
                None,
            )

    class FrozenMXFP4Linear(FrozenQuantLinear):
        """Backward-compatible MXFP4 alias for FrozenQuantLinear(fmt='mxfp4')."""

        def __init__(
            self,
            packed_weight: "torch.Tensor",
            scales: "torch.Tensor",
            *,
            rank: int = 16,
            alpha: float = 32.0,
            bias: "torch.Tensor | None" = None,
            lora_dtype: "torch.dtype" = torch.bfloat16,
        ) -> None:
            super().__init__(
                packed_weight,
                scales,
                fmt="mxfp4",
                rank=rank,
                alpha=alpha,
                bias=bias,
                lora_dtype=lora_dtype,
            )

    class FrozenMXFP4GroupedLinear(FrozenQuantGroupedLinear):
        """Backward-compatible MXFP4 alias for FrozenQuantGroupedLinear(fmt='mxfp4')."""

        def __init__(
            self,
            packed_weight: "torch.Tensor",
            scales: "torch.Tensor",
            *,
            rank: int = 8,
            alpha: float = 16.0,
            lora_dtype: "torch.dtype" = torch.bfloat16,
        ) -> None:
            super().__init__(
                packed_weight,
                scales,
                fmt="mxfp4",
                rank=rank,
                alpha=alpha,
                lora_dtype=lora_dtype,
            )

    def verify_frozen_mxfp4_state(model: "nn.Module") -> dict[str, Any]:
        """Backward-compatible alias delegating to verify_frozen_4bit_state."""
        return verify_frozen_4bit_state(model)
