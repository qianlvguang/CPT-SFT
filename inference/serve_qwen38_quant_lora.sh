#!/usr/bin/env bash
set -euo pipefail

# 4xB300 vLLM serving launcher for Quantized Qwen3.8-Flash-Next (NVFP4 / MXFP4 / FP8) + LoRA.
# Supports DP4xTP1 (TP_SIZE=1, ~80-90 GiB/GPU trunk + Host PLE) or TP2 (TP_SIZE=2, long-ctx).
# Defaults keep VLLM_STRICT_QUANT_SCHEME=1 and PLE_CPU_OFFLOAD=1 to prevent silent BF16 fallback.

BACKEND=${BACKEND:-docker}
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
MODEL=${MODEL:-nvidia/Qwen3.8-Flash-Next-NVFP4}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-qwen38-flash-next-quant}
QUANTIZATION=${QUANTIZATION:-auto}
TP_SIZE=${TP_SIZE:-1}
EXPERT_PARALLEL=${EXPERT_PARALLEL:-0}
PORT=${PORT:-8000}
BIND_ADDRESS=${BIND_ADDRESS:-127.0.0.1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
ENABLE_PREFIX_CACHING=${ENABLE_PREFIX_CACHING:-1}
PLE_CPU_OFFLOAD=${PLE_CPU_OFFLOAD:-1}
VLLM_STRICT_QUANT_SCHEME=${VLLM_STRICT_QUANT_SCHEME:-1}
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
if (( TP_SIZE > 2 )) && [[ $EXPERT_PARALLEL == 0 ]]; then
  echo "Qwen3.8-Flash-Next has num_kv_heads=2; TP_SIZE=$TP_SIZE > 2 requires EXPERT_PARALLEL=1 or TP_SIZE<=2." >&2
  exit 2
fi
if [[ $BACKEND != docker && $BACKEND != local ]]; then
  echo "BACKEND must be 'docker' or 'local', got: $BACKEND" >&2
  exit 2
fi
for flag_name in EXPERT_PARALLEL ENABLE_PREFIX_CACHING PLE_CPU_OFFLOAD VLLM_STRICT_QUANT_SCHEME ENABLE_LORA ALLOW_RUNTIME_LORA_UPDATE DRY_RUN; do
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
)

if [[ $QUANTIZATION != auto && -n $QUANTIZATION ]]; then
  vllm_args+=(--quantization "$QUANTIZATION")
fi
if [[ $ENABLE_PREFIX_CACHING == 1 ]]; then
  vllm_args+=(--enable-prefix-caching)
fi
if [[ $EXPERT_PARALLEL == 1 ]]; then
  vllm_args+=(--enable-expert-parallel)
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
  if [[ $PLE_CPU_OFFLOAD == 1 ]]; then
    docker_args+=(-e "VLLM_PLE_CPU_OFFLOAD=1")
  fi
  if [[ $VLLM_STRICT_QUANT_SCHEME == 1 ]]; then
    docker_args+=(-e "VLLM_STRICT_QUANT_SCHEME=1")
  fi
  if [[ $ALLOW_RUNTIME_LORA_UPDATE == 1 ]]; then
    docker_args+=(-e "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True")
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
  if [[ $PLE_CPU_OFFLOAD == 1 ]]; then
    env_prefix+=("VLLM_PLE_CPU_OFFLOAD=1")
  fi
  if [[ $VLLM_STRICT_QUANT_SCHEME == 1 ]]; then
    env_prefix+=("VLLM_STRICT_QUANT_SCHEME=1")
  fi
  if [[ $ALLOW_RUNTIME_LORA_UPDATE == 1 ]]; then
    env_prefix+=("VLLM_ALLOW_RUNTIME_LORA_UPDATING=True")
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
  if [[ $PLE_CPU_OFFLOAD == 1 ]]; then
    export VLLM_PLE_CPU_OFFLOAD=1
  fi
  if [[ $VLLM_STRICT_QUANT_SCHEME == 1 ]]; then
    export VLLM_STRICT_QUANT_SCHEME=1
  fi
  if [[ $ALLOW_RUNTIME_LORA_UPDATE == 1 ]]; then
    export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
  fi
  exec vllm serve "${local_args[@]}"
fi
