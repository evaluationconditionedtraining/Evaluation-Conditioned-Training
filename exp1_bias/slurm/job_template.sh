#!/bin/bash
# =============================================================================
# SLURM Job Template — Bias POC Training (Delta, A100 80GB)
# =============================================================================
#
# Usage:
#   Single variant, single seed:
#     sbatch --export=VARIANT=ect,SEED=42 job_template.sh
#
#   All four variants x five seeds (20 jobs):
#     for seed in 123 456 789 1337 2024 3141 8675 9999 31337; do
#       for v in ect moderate_ect baseline shuffled; do
#         sbatch --export=VARIANT=$v,SEED=$seed --job-name=train_${v}_s${seed} job_template.sh
#       done
#     done
#
#   Monitor jobs:
#     squeue -u $USER
#     tail -f logs/train_ect_JOBID.log
# =============================================================================

#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --partition=gpuA100x8              # A100 80GB — required for full bfloat16 training
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00                    # 4 hours — adjust if needed
#SBATCH --job-name=train_${VARIANT}
#SBATCH --output=/path/to/bias-poc/logs/train_%x_%j.log

# ------------------------------------------------------------------ #
# Validate VARIANT and SEED are set
# ------------------------------------------------------------------ #
if [ -z "$VARIANT" ]; then
    echo "ERROR: VARIANT not set. Use: sbatch --export=VARIANT=ect,SEED=42 job_template.sh"
    exit 1
fi
if [ -z "$SEED" ]; then
    echo "ERROR: SEED not set. Use: sbatch --export=VARIANT=ect,SEED=42 job_template.sh"
    exit 1
fi

echo "============================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURMD_NODENAME"
echo "Variant:   $VARIANT"
echo "Seed:      $SEED"
echo "Started:   $(date)"
echo "============================================================"

# ------------------------------------------------------------------ #
# Environment setup
# ------------------------------------------------------------------ #
export SCRATCH=/path/to/scratch
export BIAS_POC=/path/to/bias-poc
# export HF_TOKEN=<your token>   # set in your environment before submitting


module purge
module load cudatoolkit/25.3_12.8
module load python/3.13.5-gcc13.3.1

source /path/to/bias-poc/venv2/bin/activate

# ------------------------------------------------------------------ #
# HuggingFace token — set this in your environment before submitting
# # export HF_TOKEN=<your token>   # set in your environment before submitting_token_here
# ------------------------------------------------------------------ #
if [ -z "$HF_TOKEN" ]; then
    echo "ERROR: HF_TOKEN not set. Run: export HF_TOKEN=your_token"
    exit 1
fi

# ------------------------------------------------------------------ #
# Run training
# ------------------------------------------------------------------ #
echo "Running: python Bias_POC_Training_ACCESS.py --variant $VARIANT --seed $SEED"
echo "Working dir: $(pwd)"

python Bias_POC_Training_ACCESS.py --variant $VARIANT --seed $SEED

EXIT_CODE=$?
echo "============================================================"
echo "Finished: $(date)"
echo "Exit code: $EXIT_CODE"
echo "============================================================"

exit $EXIT_CODE