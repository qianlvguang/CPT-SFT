#!/usr/bin/env bash
set -euo pipefail

# 4xB300 Split-Topology Frozen-Base LoRA RL Launcher (SAPO-DAPO + TIS + CHORD + online_audit_v2).
# Defaults to safe Dry-Run (AGENTS.md Rule 2). Pass --launch or DRY_RUN=0 to execute.
#
# Layout on 1x 4xB300 (4x288GB HBM3e, SM103):
#   - GPU 0,1: NeMo-RL / NeMo AutoModel FSDP2 + EP=2 Actor (+ zero-VRAM disable_lora Ref)
#   - GPU 2,3: 2x DP1 TP1 vLLM MXFP4 Rollout servers (ENABLE_MTP=0, ENABLE_LORA=1,
#              ENABLE_NOTHINK_PATCH=1, ALLOW_RUNTIME_LORA_UPDATE=1)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODEL_PATH=${MODEL_PATH:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
RL_CONFIG=${RL_CONFIG:-"$SCRIPT_DIR/nemochonk_4xb300_lora_rl.yaml"}
INIT_LORA_ADAPTER=${INIT_LORA_ADAPTER:-"$REPO_ROOT/output/mistral5_lora_sft_4xb300"}
TRAIN_DATA=${TRAIN_DATA:-}
CHORD_SFT_DATA=${CHORD_SFT_DATA:-"$TRAIN_DATA"}
OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_ROOT/output/mistral5_lora_rl_4xb300"}
REWARD_FUNC=${REWARD_FUNC:-online_audit_v2}
THINKING_STYLE=${THINKING_STYLE:-auto}
TAU_POS=${TAU_POS:-1.0}
TAU_NEG=${TAU_NEG:-1.05}
TIS_CAP=${TIS_CAP:-3.0}
SEQ_MAX_LOG_DIFF=${SEQ_MAX_LOG_DIFF:-2.5}
CHORD_MU_PEAK=${CHORD_MU_PEAK:-0.4}
CHORD_MU_VALLEY=${CHORD_MU_VALLEY:-0.05}
KL_BETA=${KL_BETA:-0.01}
ACTOR_GPUS=${ACTOR_GPUS:-0,1}
ROLLOUT_GPU_0=${ROLLOUT_GPU_0:-2}
ROLLOUT_GPU_1=${ROLLOUT_GPU_1:-3}
ROLLOUT_PORT_0=${ROLLOUT_PORT_0:-8001}
ROLLOUT_PORT_1=${ROLLOUT_PORT_1:-8002}
TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-10.3}
SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}
DRY_RUN=${DRY_RUN:-1}

extra_args=()
for arg in "$@"; do
  if [[ $arg == "--launch" ]]; then
    DRY_RUN=0
  else
    extra_args+=("$arg")
  fi
done

if [[ ! -f $RL_CONFIG ]]; then
  echo "RL config file not found: $RL_CONFIG" >&2
  exit 2
fi
for flag_name in DRY_RUN SKIP_PREFLIGHT; do
  val="${!flag_name}"
  if [[ $val != 0 && $val != 1 ]]; then
    echo "$flag_name must be 0 or 1, got: $val" >&2
    exit 2
  fi
done
for port_name in ROLLOUT_PORT_0 ROLLOUT_PORT_1; do
  val="${!port_name}"
  if ! [[ $val =~ ^[1-9][0-9]*$ ]]; then
    echo "$port_name must be a positive integer, got: $val" >&2
    exit 2
  fi
done

# Validate tau_neg > tau_pos advisory (matches CPT-SFT SAPO guard)
python3 - "$TAU_POS" "$TAU_NEG" <<'PY'
import sys
tp, tn = float(sys.argv[1]), float(sys.argv[2])
if tp <= 0.0 or tn <= 0.0:
    print(f"[ERROR] SAPO tau_pos ({tp}) and tau_neg ({tn}) must be > 0", file=sys.stderr)
    raise SystemExit(2)
if tn <= tp:
    print(f"[WARN] SAPO recommends tau_neg > tau_pos (e.g. 1.05 > 1.0); got tau_pos={tp:g}, tau_neg={tn:g}", file=sys.stderr)
PY

preflight_cmd=(
  python3
  "$REPO_ROOT/training/post/reward_preflight.py"
  --dataset "${TRAIN_DATA:-data/mistral5_rl_audit.jsonl}"
  --reward-funcs "$REWARD_FUNC"
  --think-tag-style mistral
  --strict
)

serve_sh="$REPO_ROOT/inference/serve_mistral5_nano.sh"
rollout_0_env=(
  "BACKEND=local"
  "CUDA_VISIBLE_DEVICES=$ROLLOUT_GPU_0"
  "PORT=$ROLLOUT_PORT_0"
  "TP_SIZE=1"
  "MODEL=$MODEL_PATH"
  "ENABLE_MTP=0"
  "ENABLE_LORA=1"
  "MAX_LORA_RANK=64"
  "ENABLE_NOTHINK_PATCH=1"
  "ALLOW_RUNTIME_LORA_UPDATE=1"
)
rollout_1_env=(
  "BACKEND=local"
  "CUDA_VISIBLE_DEVICES=$ROLLOUT_GPU_1"
  "PORT=$ROLLOUT_PORT_1"
  "TP_SIZE=1"
  "MODEL=$MODEL_PATH"
  "ENABLE_MTP=0"
  "ENABLE_LORA=1"
  "MAX_LORA_RANK=64"
  "ENABLE_NOTHINK_PATCH=1"
  "ALLOW_RUNTIME_LORA_UPDATE=1"
)

actor_env=(
  "CUDA_VISIBLE_DEVICES=$ACTOR_GPUS"
  "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  "THINKING_STYLE=$THINKING_STYLE"
  "REWARD_GUARD_ABORT=1"
  "REWARD_GUARD_PATIENCE=80"
  "REWARD_TELEMETRY_PATH=$OUTPUT_DIR/reward_telemetry.jsonl"
)

actor_cmd=(
  torchrun
  --nproc-per-node=2
  -m nemo_rl.cli.app
  "$RL_CONFIG"
  --experiment.base_model "$MODEL_PATH"
  --experiment.init_lora_adapter "$INIT_LORA_ADAPTER"
  --experiment.output_dir "$OUTPUT_DIR"
  --optimization.tau_pos "$TAU_POS"
  --optimization.tau_neg "$TAU_NEG"
  --optimization.tis.cap "$TIS_CAP"
  --optimization.tis.seq_max_log_diff "$SEQ_MAX_LOG_DIFF"
  --optimization.chord.mu_peak "$CHORD_MU_PEAK"
  --optimization.chord.mu_valley "$CHORD_MU_VALLEY"
  --optimization.kl_beta "$KL_BETA"
  --reward.reward_funcs "$REWARD_FUNC"
  --reward.thinking_style "$THINKING_STYLE"
  --topology.rollout.ports "[$ROLLOUT_PORT_0,$ROLLOUT_PORT_1]"
)
if [[ -n $CHORD_SFT_DATA ]]; then
  actor_cmd+=(--optimization.chord.sft_dataset "$CHORD_SFT_DATA")
fi
if (( ${#extra_args[@]} > 0 )); then
  actor_cmd+=("${extra_args[@]}")
fi

if [[ $DRY_RUN == 1 ]]; then
  echo "# [DRY-RUN] Step 1: Strict Mistral Reward Preflight Gate"
  if [[ $SKIP_PREFLIGHT == 0 ]]; then
    printf '%q ' "${preflight_cmd[@]}"
    printf '\n'
  else
    echo "# (skipped via SKIP_PREFLIGHT=1)"
  fi

  echo "# [DRY-RUN] Step 2: Launch 2x DP1 TP1 MXFP4 vLLM Rollout Replicas (GPU $ROLLOUT_GPU_0 & GPU $ROLLOUT_GPU_1, ENABLE_MTP=0)"
  printf '%q ' "${rollout_0_env[@]}" bash "$serve_sh"
  printf '\n'
  printf '%q ' "${rollout_1_env[@]}" bash "$serve_sh"
  printf '\n'

  echo "# [DRY-RUN] Step 3: Launch Split FSDP2+EP=2 SAPO-DAPO+TIS+CHORD Actor (GPU $ACTOR_GPUS)"
  printf '%q ' "${actor_env[@]}" "${actor_cmd[@]}"
  printf '\n'
  exit 0
fi

if [[ $SKIP_PREFLIGHT == 0 ]]; then
  if [[ -z $TRAIN_DATA ]]; then
    echo "[ERROR] TRAIN_DATA is required when launching with preflight enabled (or set SKIP_PREFLIGHT=1)." >&2
    exit 2
  fi
  "${preflight_cmd[@]}"
fi

mkdir -p "$OUTPUT_DIR"
env "${actor_env[@]}" "${actor_cmd[@]}"
