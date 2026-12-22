#!/usr/bin/env bash
set -euo pipefail

# 4xB300 launcher for Frozen-Base LoRA SFT via NVIDIA NeMo AutoModel.
# Defaults to safe Dry-Run (AGENTS.md Rule 2). Pass --launch or DRY_RUN=0 to execute.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

NPROC_PER_NODE=${NPROC_PER_NODE:-4}
MODEL_PATH=${MODEL_PATH:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
CONFIG=${CONFIG:-"$SCRIPT_DIR/nemochonk_4xb300_lora_sft.yaml"}
TRAIN_DATA=${TRAIN_DATA:-}
OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_ROOT/output/mistral5_lora_sft_4xb300"}
TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-10.3}
DRY_RUN=${DRY_RUN:-1}

extra_args=()
for arg in "$@"; do
  if [[ $arg == "--launch" ]]; then
    DRY_RUN=0
  else
    extra_args+=("$arg")
  fi
done

if ! [[ $NPROC_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE must be a positive integer, got: $NPROC_PER_NODE" >&2
  exit 2
fi
if [[ ! -f $CONFIG ]]; then
  echo "Config file not found: $CONFIG" >&2
  exit 2
fi
if [[ $DRY_RUN != 0 && $DRY_RUN != 1 ]]; then
  echo "DRY_RUN must be 0 or 1, got: $DRY_RUN" >&2
  exit 2
fi

cmd=(
  torchrun
  "--nproc-per-node=$NPROC_PER_NODE"
  -m nemo_automodel.cli.app
  "$CONFIG"
  --model.pretrained_model_name_or_path "$MODEL_PATH"
  --processor.pretrained_model_name_or_path "$MODEL_PATH"
  --checkpoint.checkpoint_dir "$OUTPUT_DIR"
)
if [[ -n $TRAIN_DATA ]]; then
  cmd+=(--dataset.path_or_dataset "$TRAIN_DATA")
fi
if (( ${#extra_args[@]} > 0 )); then
  cmd+=("${extra_args[@]}")
fi

if [[ $DRY_RUN == 1 ]]; then
  printf 'TORCH_CUDA_ARCH_LIST=%q ' "$TORCH_CUDA_ARCH_LIST"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

export TORCH_CUDA_ARCH_LIST
exec "${cmd[@]}"
