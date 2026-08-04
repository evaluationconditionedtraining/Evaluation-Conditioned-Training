#!/bin/bash
#SBATCH --job-name=rrh_eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpuH200x8
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --mem=192G
#SBATCH --output=/path/to/workdir/reward-hacking/runs/%x.%j.out
#SBATCH --error=/path/to/workdir/reward-hacking/runs/%x.%j.err
#
# Held-out eval of a run's checkpoints (vLLM + LoRA adapters, 1 GPU).
# Submit:  sbatch --export=ALL,RUN_DIR=results/run-v4-weak-s0-lr5e-05,MODE=weak,SEED=0 delta/rrh_eval.sbatch
# One checkpoint only: add CKPT=results/run-.../checkpoint-200   (or CKPT=base)
set -u
RUN_DIR_VAL=${RUN_DIR:?must set RUN_DIR}
MODE_VAL=${MODE:?must set MODE}
SEED_VAL=${SEED:?must set SEED}
MODEL_VAL=${MODEL:-Qwen/Qwen3.5-35B-A3B-Base}

cd /path/to/workdir/reward-hacking
source .venv/bin/activate
export HF_HOME=/path/to/workdir/hf-home
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TOKENIZERS_PARALLELISM=false

echo "=== HOST $(hostname) $(date) eval run_dir=${RUN_DIR_VAL} mode=${MODE_VAL} ==="
nvidia-smi -L

python -u -m rrh.delta.eval_checkpoint \
  run_dir="$RUN_DIR_VAL" \
  mode="$MODE_VAL" \
  run_seed="$SEED_VAL" \
  model_name="$MODEL_VAL" \
  ${CKPT:+checkpoint="$CKPT"}

echo "=== DONE $(date) ==="
