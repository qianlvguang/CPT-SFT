#!/usr/bin/env bash
# AutoVision 4xB300 / 8xB300 (sm_103 Blackwell Ultra, ~268.6 GiB/GPU) hardware profile defaults.

if [[ -n ${_CPT_SFT_HW_B300_SH_LOADED:-} ]]; then
  return 0 2>/dev/null || exit 0
fi
_CPT_SFT_HW_B300_SH_LOADED=1

# Default B300 topology & runtime parameters
DEF_CUDA_VISIBLE_DEVICES_4="0,1,2,3"
DEF_CUDA_VISIBLE_DEVICES_8="0,1,2,3,4,5,6,7"
DEF_CUDA_VISIBLE_DEVICES="${DEF_CUDA_VISIBLE_DEVICES_8}"
DEF_NPROC_PER_NODE=8

DEF_MAX_LENGTH=8192
DEF_IMAGE_MAX_TOKEN_NUM=16384
DEF_VIDEO_MAX_TOKEN_NUM=128
DEF_FPS_MAX_FRAMES=16

# Kernel & fusion guardrails
DEF_ATTENTION_BACKEND="flash"
# Fix APEX fused_weight_gradient_mlp_cuda crash in pure-python apex environments
DEF_GRADIENT_ACCUMULATION_FUSION="false"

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

count_visible_gpus() {
  local devs="${1:-${CUDA_VISIBLE_DEVICES:-}}"
  if [[ -n "$devs" ]]; then
    local IFS=','
    local -a arr=($devs)
    local cnt=0
    for item in "${arr[@]}"; do
      [[ -n "${item// /}" ]] && cnt=$((cnt + 1))
    done
    if (( cnt > 0 )); then
      printf '%d\n' "$cnt"
      return 0
    fi
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local n
    n="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    if [[ "$n" =~ ^[1-9][0-9]*$ ]]; then
      printf '%d\n' "$n"
      return 0
    fi
  fi
  printf '%d\n' "$DEF_NPROC_PER_NODE"
}

check_disk_headroom_gb() {
  local target_path="${1:?target_path required}"
  local min_free_gb="${2:-250}"
  local probe_dir="$target_path"
  while [[ ! -d "$probe_dir" && "$probe_dir" != "/" && "$probe_dir" != "." ]]; do
    probe_dir="$(dirname "$probe_dir")"
  done
  [[ -d "$probe_dir" ]] || probe_dir="."
  local avail_kb
  avail_kb="$(df -Pk "$probe_dir" 2>/dev/null | awk 'NR==2 {print $4}')"
  if ! [[ "$avail_kb" =~ ^[0-9]+$ ]]; then
    return 0
  fi
  local avail_gb=$((avail_kb / 1024 / 1024))
  if (( avail_gb < min_free_gb )); then
    echo "[ERROR] Insufficient free disk under ${probe_dir}: ${avail_gb} GiB available < ${min_free_gb} GiB required (consider --storage-tier share1)." >&2
    return 2
  fi
  return 0
}

has_hf_safetensors_dump() {
  local model_dir="${1:?model_dir required}"
  [[ -f "${model_dir}/config.json" ]] || return 1
  local st_count
  st_count="$(find "$model_dir" -maxdepth 2 -type f -name '*.safetensors' -size +0c 2>/dev/null | wc -l | tr -d ' ')"
  [[ "$st_count" =~ ^[1-9][0-9]*$ ]]
}

export_b300_runtime_env() {
  local target_gpus="${1:-${NPROC_PER_NODE:-}}"
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    if [[ "$target_gpus" == "4" ]]; then
      export CUDA_VISIBLE_DEVICES="$DEF_CUDA_VISIBLE_DEVICES_4"
    else
      export CUDA_VISIBLE_DEVICES="$DEF_CUDA_VISIBLE_DEVICES_8"
    fi
  fi
  local auto_nproc
  auto_nproc="$(count_visible_gpus "$CUDA_VISIBLE_DEVICES")"
  export NPROC_PER_NODE="${NPROC_PER_NODE:-$auto_nproc}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
  export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-$DEF_IMAGE_MAX_TOKEN_NUM}"
  export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-$DEF_VIDEO_MAX_TOKEN_NUM}"
  export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-$DEF_FPS_MAX_FRAMES}"
}

verify_te_sm103_preflight() {
  # Top-level `import transformer_engine` can false-pass;
  # must import `transformer_engine.pytorch` to catch PyTorch ABI / cubin mismatches.
  if [[ "${PREFLIGHT_TE:-0}" != "1" ]]; then
    return 0
  fi
  local py_bin="${PYTHON_BIN:-python3}"
  if ! "$py_bin" -c "import transformer_engine.pytorch as te_torch; print('TE_PYTORCH_OK')" >/dev/null 2>&1; then
    die 1 "TransformerEngine PyTorch preflight failed (import transformer_engine.pytorch). Check sm_103 cubin and PyTorch ABI compatibility."
  fi
  log_info "TransformerEngine PyTorch preflight passed."
}
