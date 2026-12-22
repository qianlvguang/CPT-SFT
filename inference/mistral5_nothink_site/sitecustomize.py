"""Auto-loaded by Python when mounted on PYTHONPATH with MISTRAL5_NOTHINK_PATCH=1."""
from __future__ import annotations

import os
import sys
from pathlib import Path

if os.environ.get("MISTRAL5_NOTHINK_PATCH") == "1":
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    try:
        from vllm_nothink_patch import install_vllm_nothink_patch

        install_vllm_nothink_patch()
    except Exception as exc:
        print(f"[mistral5-nothink] sitecustomize load error: {exc}", file=sys.stderr)
