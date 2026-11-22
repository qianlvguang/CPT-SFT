#!/usr/bin/env bash
# Hardware/storage profile helpers for Qwen3.5-27B vs Qwen3.8-Flash-Next (B300)

resolve_storage_root() {
  local tier="${1:-notebook}"
  case "${tier}" in
    notebook)
      printf '%s\n' "${NOTEBOOK_DATA_ROOT:-${DATA_ROOT:-/mnt/notebook/cpt_sft}}"
      ;;
    share1|share-1)
      printf '%s\n' "${SHARE1_DATA_ROOT:-${SHARE1_ROOT:-/mnt/share-1/cpt_sft}}"
      ;;
    *)
      echo "[ERROR] Unknown storage tier '${tier}' (expected: notebook | share1)" >&2
      return 2
      ;;
  esac
}

load_model_profile_env() {
  local family="${1:-qwen35_27b}"
  case "${family}" in
    qwen35_27b|27b|Qwen3.5-27B)
      export PROF_MODEL_FAMILY="qwen35_27b"
      export PROF_TP=2
      export PROF_EP=1
      export PROF_ETP=1
      export PROF_PP=2
      export PROF_FIRST_STAGE_LAYERS=""
      export PROF_PLE_CPU_OFFLOAD=0
      export PROF_MOE_PERMUTE_FUSION="false"
      export PROF_RECOMPUTE_GRANULARITY="selective"
      export PROF_DEFAULT_STORAGE_TIER="notebook"
      export PROF_REQUIRES_LORA_SINGLE_NODE=0
      ;;
    qwen38_flash_next|flash_next|Qwen3.8-Flash-Next)
      export PROF_MODEL_FAMILY="qwen38_flash_next"
      export PROF_TP=2
      export PROF_EP=4
      export PROF_ETP=1
      export PROF_PP=2
      export PROF_FIRST_STAGE_LAYERS=12
      export PROF_PLE_CPU_OFFLOAD=1
      export PROF_MOE_PERMUTE_FUSION="true"
      export PROF_RECOMPUTE_GRANULARITY="full"
      export PROF_DEFAULT_STORAGE_TIER="share1"
      export PROF_REQUIRES_LORA_SINGLE_NODE=1
      ;;
    *)
      echo "[ERROR] Unsupported MODEL_FAMILY='${family}' (expected: qwen35_27b | qwen38_flash_next)" >&2
      return 2
      ;;
  esac
}
