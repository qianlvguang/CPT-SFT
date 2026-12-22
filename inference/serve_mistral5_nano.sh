#!/usr/bin/env bash
set -euo pipefail

# Standalone vLLM launcher for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
# Does NOT depend on or modify any Qwen/CPT-SFT scripts.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_SITE_DIR="$SCRIPT_DIR/mistral5_nothink_site"

BACKEND=${BACKEND:-docker}
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
MODEL=${MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-mistral5-nano}
TP_SIZE=${TP_SIZE:-1}
PORT=${PORT:-8001}
BIND_ADDRESS=${BIND_ADDRESS:-127.0.0.1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
ENABLE_MTP=${ENABLE_MTP:-1}
ENABLE_REASONING_PARSER=${ENABLE_REASONING_PARSER:-1}
ENABLE_NOTHINK_PATCH=${ENABLE_NOTHINK_PATCH:-0}
ENABLE_LORA=${ENABLE_LORA:-0}
MAX_LORAS=${MAX_LORAS:-4}
MAX_LORA_RANK=${MAX_LORA_RANK:-64}
LORA_MODULES=${LORA_MODULES:-}
LORA_DIR=${LORA_DIR:-}
ALLOW_RUNTIME_LORA_UPDATE=${ALLOW_RUNTIME_LORA_UPDATE:-0}
HF_CACHE=${HF_CACHE:-"$HOME/.cache/huggingface"}
MODEL_DIR=${MODEL_DIR:-"$HOME/models"}
DRY_RUN=${DRY_RUN:-0}

if ! [[ $TP_SIZE =~ ^[1-9][0-9]*$ ]]; then
  echo "TP_SIZE must be a positive integer, got: $TP_SIZE" >&2
  exit 2
fi
if [[ $BACKEND != docker && $BACKEND != local ]]; then
  echo "BACKEND must be 'docker' or 'local', got: $BACKEND" >&2
  exit 2
fi
for flag_name in ENABLE_MTP ENABLE_REASONING_PARSER ENABLE_NOTHINK_PATCH ENABLE_LORA ALLOW_RUNTIME_LORA_UPDATE; do
  val="${!flag_name}"
  if [[ $val != 0 && $val != 1 ]]; then
    echo "$flag_name must be 0 or 1, got: $val" >&2
    exit 2
  fi
done
if [[ $ENABLE_LORA == 1 ]]; then
  for num_name in MAX_LORAS MAX_LORA_RANK; do
    val="${!num_name}"
    if ! [[ $val =~ ^[1-9][0-9]*$ ]]; then
      echo "$num_name must be a positive integer when ENABLE_LORA=1, got: $val" >&2
      exit 2
    fi
  done
fi

vllm_args=(
  --model "$MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port 8000
  --tensor-parallel-size "$TP_SIZE"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --tokenizer-mode mistral
  --config-format mistral
  --load-format mistral
  --enable-auto-tool-choice
  --tool-call-parser mistral
)

if [[ $ENABLE_REASONING_PARSER == 1 ]]; then
  vllm_args+=(--reasoning-parser mistral)
fi
if [[ $ENABLE_MTP == 1 ]]; then
  vllm_args+=(--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}')
fi
if [[ $ENABLE_LORA == 1 ]]; then
  vllm_args+=(--enable-lora --max-loras "$MAX_LORAS" --max-lora-rank "$MAX_LORA_RANK")
  if [[ -n $LORA_MODULES ]]; then
    read -r -a lora_mod_arr <<< "$LORA_MODULES"
    vllm_args+=(--lora-modules "${lora_mod_arr[@]}")
  fi
fi
vllm_args+=("$@")

if [[ $BACKEND == docker ]]; then
  docker_args=(
    run --rm --gpus all --ipc=host
    -p "$BIND_ADDRESS:$PORT:8000"
    -v "$HF_CACHE:/root/.cache/huggingface"
    -v "$MODEL_DIR:/models:ro"
  )
  if [[ -n $LORA_DIR ]]; then
    docker_args+=(-v "$LORA_DIR:/loras:ro")
  fi
  if [[ -n ${HF_TOKEN:-} ]]; then
    docker_args+=(-e HF_TOKEN)
  fi
  if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    docker_args+=(-e CUDA_VISIBLE_DEVICES)
  fi
  if [[ $ALLOW_RUNTIME_LORA_UPDATE == 1 ]]; then
    docker_args+=(-e "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True")
  fi
  if [[ $ENABLE_NOTHINK_PATCH == 1 ]]; then
    docker_args+=(
      -v "$PATCH_SITE_DIR:/opt/mistral5_nothink_site:ro"
      -e "PYTHONPATH=/opt/mistral5_nothink_site"
      -e "MISTRAL5_NOTHINK_PATCH=1"
    )
  fi
  docker_args+=("$IMAGE" "${vllm_args[@]}")

  if [[ $DRY_RUN == 1 ]]; then
    printf 'docker '
    printf '%q ' "${docker_args[@]}"
    printf '\n'
    exit 0
  fi
  mkdir -p "$HF_CACHE" "$MODEL_DIR"
  exec docker "${docker_args[@]}"
else
  # Replace container-internal host/port with user-facing bind address/port
  local_args=()
  skip_next=0
  for i in "${!vllm_args[@]}"; do
    if [[ $skip_next == 1 ]]; then
      skip_next=0
      continue
    fi
    arg="${vllm_args[$i]}"
    if [[ $arg == "--host" ]]; then
      local_args+=(--host "$BIND_ADDRESS")
      skip_next=1
    elif [[ $arg == "--port" ]]; then
      local_args+=(--port "$PORT")
      skip_next=1
    else
      local_args+=("$arg")
    fi
  done

  env_prefix=()
  if [[ $ALLOW_RUNTIME_LORA_UPDATE == 1 ]]; then
    env_prefix+=("VLLM_ALLOW_RUNTIME_LORA_UPDATING=True")
  fi
  if [[ $ENABLE_NOTHINK_PATCH == 1 ]]; then
    new_pythonpath="$PATCH_SITE_DIR${PYTHONPATH:+:$PYTHONPATH}"
    env_prefix+=("PYTHONPATH=$new_pythonpath" "MISTRAL5_NOTHINK_PATCH=1")
  fi

  if [[ $DRY_RUN == 1 ]]; then
    if (( ${#env_prefix[@]} > 0 )); then
      for kv in "${env_prefix[@]}"; do
        printf '%q ' "$kv"
      done
    fi
    printf 'vllm serve '
    printf '%q ' "${local_args[@]}"
    printf '\n'
    exit 0
  fi
  if [[ $ALLOW_RUNTIME_LORA_UPDATE == 1 ]]; then
    export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
  fi
  if [[ $ENABLE_NOTHINK_PATCH == 1 ]]; then
    export PYTHONPATH="$PATCH_SITE_DIR${PYTHONPATH:+:$PYTHONPATH}"
    export MISTRAL5_NOTHINK_PATCH=1
  fi
  exec vllm serve "${local_args[@]}"
fi
