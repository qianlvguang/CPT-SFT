"""OCP MXFP4 (E2M1 + block-32 E8M0) frozen-weight LoRA primitives.

Backward-compatible shim delegating to `training/quant_lora/primitives.py`.
Keeps all original symbols and direct-import compatibility when
`training/mistral5_nano` is added to `sys.path`.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.quant_lora.primitives import (  # noqa: E402, F401
    FP4_E2M1_LUT,
    MXFP4_BLOCK_SIZE,
    _E2M1_MAX,
    _HAS_TORCH,
    dequantize_mxfp4_block_py,
    e8m0_to_float,
    float_to_e8m0,
    quantize_mxfp4_block_py,
    verify_frozen_4bit_state,
)

if _HAS_TORCH:
    from training.quant_lora.primitives import (  # noqa: E402, F401
        FrozenMXFP4GroupedLinear,
        FrozenMXFP4Linear,
        dequantize_mxfp4_tensor,
        verify_frozen_mxfp4_state,
    )
