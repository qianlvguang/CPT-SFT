"""OCP MXFP4 (E2M1 + block-32 E8M0) frozen-weight LoRA primitives.

The pure-Python helpers (quantize/dequantize block-32) work everywhere with zero
dependencies for local verification. The PyTorch autograd.Function and nn.Module
classes activate automatically when `torch` is installed on the 4xB300 host.

Design principle:
- Base MXFP4 weights remain packed (uint8) and frozen (requires_grad=False).
- Backward dx = dy @ W_frozen dequantizes ONLY the active layer transiently and
  immediately releases the buffer, never materializing the full 95B BF16 weights.
"""
from __future__ import annotations

import math
from typing import Any

MXFP4_BLOCK_SIZE = 32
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
_E2M1_MAX = 6.0


def e8m0_to_float(exp_byte: int) -> float:
    """Convert an unsigned E8M0 shared exponent byte to float scale."""
    b = int(exp_byte) & 0xFF
    if b == 255:
        return math.nan
    return math.ldexp(1.0, b - 127)


def float_to_e8m0(scale: float) -> int:
    """Encode a non-negative float scale into the nearest power-of-two E8M0 byte."""
    if not math.isfinite(scale) or scale <= 0.0:
        return 0
    exp = math.floor(math.log2(scale))
    return max(0, min(254, exp + 127))


def _quantize_e2m1_nibble(val: float) -> int:
    if val == 0.0:
        return 0
    sign = 8 if math.copysign(1.0, val) < 0 else 0
    aval = abs(val)
    best_code = 0
    best_err = math.inf
    for code in range(8):
        err = abs(aval - FP4_E2M1_LUT[code])
        if err < best_err:
            best_err = err
            best_code = code
    return sign | best_code


def quantize_mxfp4_block_py(values: list[float]) -> tuple[bytes, int]:
    """Quantize 32 floats into 16 packed E2M1 bytes + 1 E8M0 scale byte."""
    if len(values) != MXFP4_BLOCK_SIZE:
        raise ValueError(f"Expected {MXFP4_BLOCK_SIZE} values, got {len(values)}")
    amax = max(abs(float(v)) for v in values)
    if amax == 0.0:
        return bytes(MXFP4_BLOCK_SIZE // 2), 127
    scale_byte = float_to_e8m0(amax / _E2M1_MAX)
    scale = e8m0_to_float(scale_byte)
    # Round up exponent if scaled amax exceeds E2M1 representable range
    if (amax / scale) > _E2M1_MAX and scale_byte < 254:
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
        lut = torch.tensor(FP4_E2M1_LUT, device=packed_u8.device, dtype=torch.float32)
        lo = (packed_u8 & 0x0F).to(torch.long)
        hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
        vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(*packed_u8.shape[:-1], -1)
        scale_exp = scales_u8.to(torch.int32) - 127
        scales = torch.ldexp(
            torch.ones_like(scale_exp, dtype=torch.float32), scale_exp
        )
        scales = scales.repeat_interleave(MXFP4_BLOCK_SIZE, dim=-1)
        return (vals * scales).to(dtype)

    class _FrozenMXFP4LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: "torch.Tensor",
            packed_w: "torch.Tensor",
            scales_w: "torch.Tensor",
            lora_a: "torch.Tensor",
            lora_b: "torch.Tensor",
            scaling: float,
            bias: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            ctx.save_for_backward(x, packed_w, scales_w, lora_a, lora_b)
            ctx.scaling = scaling
            ctx.has_bias = bias is not None
            w_tmp = dequantize_mxfp4_tensor(packed_w, scales_w, dtype=x.dtype)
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
                w_tmp = dequantize_mxfp4_tensor(packed_w, scales_w, dtype=grad_out.dtype)
                grad_x_2d = g_2d @ w_tmp + (gb @ a_dt) * scaling
                del w_tmp
                grad_x = grad_x_2d.reshape_as(x)

            return grad_x, None, None, grad_a, grad_b, None, grad_bias

    class FrozenMXFP4Linear(nn.Module):
        """Frozen packed MXFP4 base weight + trainable high-precision LoRA adapter."""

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
            super().__init__()
            out_features, half_in = packed_weight.shape
            in_features = half_in * 2
            self.register_buffer("packed_weight", packed_weight.detach().clone())
            self.register_buffer("scales", scales.detach().clone())
            self.packed_weight.requires_grad_(False)
            self.scales.requires_grad_(False)
            if bias is not None:
                self.register_buffer("bias", bias.detach().clone())
                self.bias.requires_grad_(False)
            else:
                self.bias = None

            self.scaling = float(alpha) / float(rank)
            self.lora_a = nn.Parameter(
                torch.empty(rank, in_features, device=packed_weight.device, dtype=lora_dtype)
            )
            self.lora_b = nn.Parameter(
                torch.zeros(out_features, rank, device=packed_weight.device, dtype=lora_dtype)
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return _FrozenMXFP4LinearFn.apply(
                x,
                self.packed_weight,
                self.scales,
                self.lora_a,
                self.lora_b,
                self.scaling,
                self.bias,
            )

    class FrozenMXFP4GroupedLinear(nn.Module):
        """3D frozen packed MXFP4 MoE routed experts [E, out, in//2] + Grouped LoRA."""

        def __init__(
            self,
            packed_weight: "torch.Tensor",
            scales: "torch.Tensor",
            *,
            rank: int = 8,
            alpha: float = 16.0,
            lora_dtype: "torch.dtype" = torch.bfloat16,
        ) -> None:
            super().__init__()
            num_experts, out_features, half_in = packed_weight.shape
            in_features = half_in * 2
            self.num_experts = num_experts
            self.register_buffer("packed_weight", packed_weight.detach().clone())
            self.register_buffer("scales", scales.detach().clone())
            self.packed_weight.requires_grad_(False)
            self.scales.requires_grad_(False)
            self.scaling = float(alpha) / float(rank)
            self.lora_a = nn.Parameter(
                torch.empty(
                    num_experts, rank, in_features,
                    device=packed_weight.device,
                    dtype=lora_dtype,
                )
            )
            self.lora_b = nn.Parameter(
                torch.zeros(
                    num_experts, out_features, rank,
                    device=packed_weight.device,
                    dtype=lora_dtype,
                )
            )
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(
            self, x: "torch.Tensor", expert_idx: int
        ) -> "torch.Tensor":
            return _FrozenMXFP4LinearFn.apply(
                x,
                self.packed_weight[expert_idx],
                self.scales[expert_idx],
                self.lora_a[expert_idx],
                self.lora_b[expert_idx],
                self.scaling,
                None,
            )

    def verify_frozen_mxfp4_state(model: "nn.Module") -> dict[str, Any]:
        """Audit trainable vs frozen parameter counts and assert MXFP4 stays frozen."""
        trainable = 0
        frozen = 0
        bad_buffers: list[str] = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                trainable += param.numel()
            else:
                frozen += param.numel()
        for name, buf in model.named_buffers():
            if ("packed_weight" in name or "scales" in name) and buf.requires_grad:
                bad_buffers.append(name)
        return {
            "trainable_params": trainable,
            "frozen_params": frozen,
            "trainable_pct": round(100.0 * trainable / max(trainable + frozen, 1), 4),
            "unfrozen_mxfp4_buffers": bad_buffers,
            "ok": len(bad_buffers) == 0,
        }
