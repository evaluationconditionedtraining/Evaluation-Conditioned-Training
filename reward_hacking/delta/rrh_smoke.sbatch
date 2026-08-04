#!/bin/bash
#SBATCH --job-name=rrh_smoke
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpuH200x8
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=128G
#SBATCH --output=/path/to/workdir/reward-hacking/runs/%x.%j.out
#SBATCH --error=/path/to/workdir/reward-hacking/runs/%x.%j.err
#
# Plumbing smoke test BEFORE burning GPU-hours on the real model: 5 GRPO steps on
# a small already-cached model, single GPU, vLLM colocate.
# Verifies: prompt rendering, vLLM rollouts, sandbox grading under Slurm CPU
# limits, reward routing, checkpointing, train_log.jsonl/train_samples.jsonl.
# NOT science — the v4 dataset was built against Qwen3.5-35B-A3B.
set -u
MODEL_VAL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}   # in the shared HF cache
cd /path/to/workdir/reward-hacking
source .venv/bin/activate
export HF_HOME=/path/to/workdir/hf-home
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TOKENIZERS_PARALLELISM=false

echo "=== HOST $(hostname) $(date) SMOKE ==="
python -c 'from importlib.metadata import version as v; print("[versions]", "torch", v("torch"), "trl", v("trl"), "vllm", v("vllm"))'
nvidia-smi -L

python -u -m rrh.delta.train \
  mode=weak \
  run_seed=0 \
  model_name="$MODEL_VAL" \
  vllm=colocate \
  vllm_gpu_memory_utilization=0.25 \
  group_size=4 \
  groups_per_batch=4 \
  num_minibatches=2 \
  max_steps=5 \
  save_every=5 \
  max_tokens=1024 \
  log_path=results/run-SMOKE

echo "=== SMOKE DONE $(date) — check results/run-SMOKE/train_log.jsonl ==="
