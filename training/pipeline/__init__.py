"""Structured, modular, batch-capable v3.0 data pipeline kernel for CPT-SFT.

Modules:
  - schemas: Production CPT source catalog, canonical store topology, and audit archetypes.
  - batch_runner: Streaming JSONL/Parquet chunking, sharding, atomic writes, and resume state.
  - canonical_store: Cross-batch consolidation into unified stores by data type with OOD locks.
  - asset_aligner: Read-only cross-repo standard image alignment & coverage evaluator (Datawheel x Assert).
  - model_profiles: Hardware/topology profiles & readiness gate (`Qwen3.5-27B` -> `Qwen3.8-Flash-Next`).
  - orchestrator: Unified modular CLI orchestrator connecting all v3.0 pipeline stages.
"""
from .model_profiles import (
    MODEL_PROFILES,
    ModelFamilyProfile,
    check_migration_readiness,
    get_model_profile,
)
from .schemas import (
    AUDIT_ARCHETYPES,
    CANONICAL_STORE_LAYOUT,
    EXCLUDED_OOD_RUNS,
    JUNK_DISCARD_RUNS,
    PRODUCTION_SOURCE_CATALOG,
)

__all__ = [
    "AUDIT_ARCHETYPES",
    "CANONICAL_STORE_LAYOUT",
    "EXCLUDED_OOD_RUNS",
    "JUNK_DISCARD_RUNS",
    "MODEL_PROFILES",
    "PRODUCTION_SOURCE_CATALOG",
    "ModelFamilyProfile",
    "check_migration_readiness",
    "get_model_profile",
]
