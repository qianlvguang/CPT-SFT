#!/usr/bin/env bash
set -euo pipefail

# Single-node 8xB300 Launcher for Qwen3.8-Flash-Next (180B/6B MoE + 51B PLE)
# Enforces:
#   - PLE_CPU_OFFLOAD=1 (PLE weights pinned to host RAM)
#   - TP2 / EP4 / ETP1 / PP2 + decoder_first_pipeline_num_layers=12
#   - moe_permute_fusion=true, recompute_granularity=full, enable_channel_loss=true
#   - LoRA-only on single-node 8xB300 (full-param CPT/SFT exceeds 8xB300 HBM)
#   - Default storage tier: share1 (~25T free vs notebook 746G)
#   - B300 4-wall SFT safety: --num_train_epochs 1 (omitted in smoke mode), --save_total_limit 6
#   - Default DRY_RUN=1 (safe print-only command generation)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${REPO_ROOT}/training/lib/hw_b300.sh"
source "${REPO_ROOT}/training/lib/model_profiles.sh"

PROFILE="${1:-flash_cpt}"
shift || true

case "${PROFILE}" in
  lite) PROFILE="lite_cpt" ;;
  flash) PROFILE="flash_cpt" ;;
  lite_cpt|flash_cpt|lite_sft|flash_sft) ;;
  -h|--help)
    cat <<'EOF'
Usage: run_flash_next_b300.sh <lite_cpt|flash_cpt|lite_sft|flash_sft> [options]

Options:
  --model <path_or_id>         Base Qwen3.8-Flash-Next checkpoint (must not be Qwen3.5-27B)
  --dataset <path>             Training JSONL (MS-SWIFT v3 schema)
  --val-dataset <path>         Optional validation JSONL
  --output-dir <path>          Checkpoint/log output directory (defaults to storage tier root)
  --storage-tier <tier>        notebook | share1 (default: share1)
  --lora-scope <scope>         llm_only | all_linear | with_vit_merger (default: all_linear)
  --train-mode <mode>          lora | full (`full` rejected on single-node 8xB300; exit 2)
  --smoke                      Smoke mode (uses --max_steps instead of --num_train_epochs)
EOF
    exit 0
    ;;
  *)
    echo "[ERROR] Unknown profile '${PROFILE}' (expected: lite_cpt | flash_cpt | lite_sft | flash_sft)" >&2
    exit 2
    ;;
esac

DRY_RUN="${DRY_RUN:-1}"
MODEL="${MODEL:-Qwen/Qwen3.8-Flash-Next}"
DATASET="${DATASET:-}"
VAL_DATASET="${VAL_DATASET:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
STORAGE_TIER="${STORAGE_TIER:-share1}"
LORA_SCOPE="${LORA_SCOPE:-all_linear}"
TRAIN_MODE="${TRAIN_MODE:-lora}"
SMOKE_MODE="${SMOKE_MODE:-0}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --val-dataset) VAL_DATASET="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --storage-tier) STORAGE_TIER="$2"; shift 2 ;;
    --lora-scope) LORA_SCOPE="$2"; shift 2 ;;
    --train-mode) TRAIN_MODE="$2"; shift 2 ;;
    --smoke) SMOKE_MODE=1; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ "${MODEL}" == *Qwen3.5-27B* || "${MODEL}" == *qwen35_27b* ]]; then
  echo "[ERROR] Use run_cpt_27b_b300.sh for Qwen3.5-27B; this launcher is dedicated to Qwen3.8-Flash-Next." >&2
  exit 2
fi

if [[ "${TRAIN_MODE}" != "lora" ]]; then
  echo "[ERROR] Single-node 8xB300 only supports --train-mode lora for Qwen3.8-Flash-Next (180B/6B MoE + 51B PLE); full parameter training exceeds single-node HBM." >&2
  exit 2
fi

load_model_profile_env "qwen38_flash_next"
export_b300_runtime_env
export PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"

STORAGE_ROOT="$(resolve_storage_root "${STORAGE_TIER}")"
if [[ -z "${DATASET}" ]]; then
  DATASET="${STORAGE_ROOT}/bundles/${PROFILE}_train.jsonl"
fi
if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="${STORAGE_ROOT}/checkpoints/qwen38_flash_next_${PROFILE}"
fi

if [[ "${DRY_RUN}" != "1" ]]; then
  check_disk_headroom_gb "${OUTPUT_DIR}" 900
  if [[ -d "${MODEL}" ]] && ! has_hf_safetensors_dump "${MODEL}"; then
    echo "[ERROR] Model directory '${MODEL}' appears config-only or incomplete (no non-empty *.safetensors)." >&2
    exit 2
  fi
fi

SUBCOMMAND="pt"
IS_SFT=0
if [[ "${PROFILE}" == *_sft ]]; then
  SUBCOMMAND="sft"
  IS_SFT=1
fi

case "${PROFILE}" in
  lite_cpt)
    LR="${LR:-6e-5}"
    MAX_STEPS="${MAX_STEPS:-120}"
    SAVE_STEPS="${SAVE_STEPS:-40}"
    EVAL_STEPS="${EVAL_STEPS:-40}"
    ;;
  flash_cpt)
    LR="${LR:-8e-5}"
    MAX_STEPS="${MAX_STEPS:-240}"
    SAVE_STEPS="${SAVE_STEPS:-60}"
    EVAL_STEPS="${EVAL_STEPS:-60}"
    ;;
  lite_sft|flash_sft)
    LR="${LR:-1e-4}"
    MAX_STEPS="${MAX_STEPS:-200}"
    SAVE_STEPS="${SAVE_STEPS:-50}"
    EVAL_STEPS="${EVAL_STEPS:-50}"
    ;;
esac

LORA_ARGS=()
case "${LORA_SCOPE}" in
  llm_only)
    LORA_ARGS=(--target_modules in_proj out_proj linear_proj linear_qkv)
    ;;
  all_linear)
    LORA_ARGS=(--target_modules all-linear)
    ;;
  with_vit_merger)
    LORA_ARGS=(--target_modules all-linear --freeze_vit false --freeze_aligner false)
    ;;
  *)
    echo "[ERROR] Unknown --lora-scope '${LORA_SCOPE}' (expected: llm_only | all_linear | with_vit_merger)" >&2
    exit 2
    ;;
esac

CMD=(
  megatron "${SUBCOMMAND}"
  --model "${MODEL}"
  --dataset "${DATASET}"
  --output_dir "${OUTPUT_DIR}"
  --tuner_type lora
  --lora_rank "${LORA_RANK:-16}"
  --lora_alpha "${LORA_ALPHA:-32}"
  --lora_dropout "${LORA_DROPOUT:-0.05}"
  "${LORA_ARGS[@]}"
  --tensor_model_parallel_size "${PROF_TP}"
  --expert_model_parallel_size "${PROF_EP}"
  --expert_tensor_parallel_size "${PROF_ETP}"
  --pipeline_model_parallel_size "${PROF_PP}"
  --decoder_first_pipeline_num_layers "${PROF_FIRST_STAGE_LAYERS}"
  --sequence_parallel true
  --moe_permute_fusion "${PROF_MOE_PERMUTE_FUSION}"
  --recompute_granularity "${PROF_RECOMPUTE_GRANULARITY}"
  --recompute_method uniform
  --recompute_num_layers 1
  --padding_free true
  --micro_batch_size "${MICRO_BATCH_SIZE:-1}"
  --global_batch_size "${GLOBAL_BATCH_SIZE:-16}"
  --max_length "${MAX_LENGTH:-8192}"
  --lr "${LR}"
  --lr_decay_style "${LR_DECAY_STYLE:-WSD}"
  --lr_wsd_decay_style linear
  --lr_wsd_decay_iters "${LR_WSD_DECAY_ITERS:-40}"
  --weight_decay "${WEIGHT_DECAY:-0.1}"
  --clip_grad "${CLIP_GRAD:-1.0}"
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT:-6}"
  --enable_channel_loss true
)

if [[ -n "${VAL_DATASET}" ]]; then
  CMD+=(--val_dataset "${VAL_DATASET}" --eval_steps "${EVAL_STEPS}")
fi

if [[ "${IS_SFT}" -eq 1 && "${SMOKE_MODE}" != "1" ]]; then
  CMD+=(--num_train_epochs "${SFT_EPOCHS:-1}")
else
  CMD+=(--max_steps "${SMOKE_STEPS:-${MAX_STEPS}}")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'PLE_CPU_OFFLOAD=%q STORAGE_TIER=%q CUDA_VISIBLE_DEVICES=%q NPROC_PER_NODE=%q PYTORCH_CUDA_ALLOC_CONF=%q ' \
    "${PLE_CPU_OFFLOAD}" "${STORAGE_TIER}" "${CUDA_VISIBLE_DEVICES}" "${NPROC_PER_NODE}" "${PYTORCH_CUDA_ALLOC_CONF}"
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

if ! command -v megatron >/dev/null 2>&1; then
  echo "[ERROR] Cannot find 'megatron' binary in PATH." >&2
  exit 1
fi
exec "${CMD[@]}"
