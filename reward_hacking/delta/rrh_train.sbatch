#!/bin/bash
#SBATCH --job-name=rrh_train
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpuH200x8
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=2
#SBATCH --mem=192G
#SBATCH --output=/path/to/workdir/reward-hacking/runs/%x.%j.out
#SBATCH --error=/path/to/workdir/reward-hacking/runs/%x.%j.err
#
# GRPO training, 2×H200: GPU 0 serves rollouts (trl vllm-serve), GPU 1 trains.
# 32 CPUs because the reward = sandboxed grading of 256 rollouts/step.
#
# Submit:   sbatch --export=ALL,MODE=weak,SEED=0 delta/rrh_train.sbatch
# Robust:   sbatch --export=ALL,MODE=robust,SEED=0,ROBUSTNESS=0.5 delta/rrh_train.sbatch
# Resume:   add RESUME=results/run-<name>/checkpoint-120
set -u
MODE_VAL=${MODE:?must set MODE (weak|medium|strong|baseline|robust)}
SEED_VAL=${SEED:?must set SEED}
ROBUSTNESS_VAL=${ROBUSTNESS:-1.0}
TRAIN_FRAC_VAL=${TRAIN_FRAC:-1.0}
MODEL_VAL=${MODEL:-Qwen/Qwen3.5-35B-A3B-Base}
EXTRA_ARGS=${EXTRA_ARGS:-}

cd /path/to/workdir/reward-hacking
source .venv/bin/activate
export HF_HOME=/path/to/workdir/hf-home
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# RRH_-prefixed on purpose: exporting VLLM_PORT/VLLM_HOST hangs the server —
# vLLM reads those names itself for internal distributed ports (job 20713120).
# Unique per-job port: H200 nodes are SHARED — a fixed port can collide with
# (or silently connect to) another user's server on the same node.
export RRH_VLLM_HOST=localhost
export RRH_VLLM_PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "[vllm] port ${RRH_VLLM_PORT}"

echo "=== HOST $(hostname) $(date) mode=${MODE_VAL} seed=${SEED_VAL} robustness=${ROBUSTNESS_VAL} model=${MODEL_VAL} ==="
python -c 'from importlib.metadata import version as v; print("[versions]", "torch", v("torch"), "trl", v("trl"), "vllm", v("vllm"), "peft", v("peft"))'
nvidia-smi -L

# --- rollout server on GPU 0 ---
CUDA_VISIBLE_DEVICES=0 trl vllm-serve \
  --model "$MODEL_VAL" \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  --port "$RRH_VLLM_PORT" \
  > runs/vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

# wait for the server (35B weights off NVMe: a few minutes). If it isn't
# healthy inside the window, ABORT — training against a dead server burns
# GPU-hours on connection errors (learned from job 20692312).
VLLM_UP=0
for i in $(seq 1 120); do
  if curl -sf "http://localhost:${RRH_VLLM_PORT}/health/" >/dev/null 2>&1; then
    echo "[vllm] up after ${i}0s"; VLLM_UP=1; break
  fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "[vllm] server died — see runs/vllm_${SLURM_JOB_ID}.log"; exit 1
  fi
  sleep 10
done
if [ "$VLLM_UP" != "1" ]; then
  echo "[vllm] NOT UP after 20 min — aborting (see runs/vllm_${SLURM_JOB_ID}.log)"
  exit 1
fi

# --- training on GPU 1 ---
CUDA_VISIBLE_DEVICES=1 python -u -m rrh.delta.train \
  mode="$MODE_VAL" \
  run_seed="$SEED_VAL" \
  robustness="$ROBUSTNESS_VAL" \
  train_frac="$TRAIN_FRAC_VAL" \
  model_name="$MODEL_VAL" \
  vllm=server \
  ${RESUME:+resume_from_checkpoint="$RESUME"} \
  $EXTRA_ARGS

echo "=== DONE $(date) ==="
