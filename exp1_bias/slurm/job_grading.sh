#!/bin/bash
# =============================================================================
# SLURM Job Script — Bias POC Grading (Delta, CPU)
# =============================================================================
#
# Grades generation outputs for a given training seed using Claude Haiku 4.5
# via OpenRouter. No GPU required — pure API I/O workload.
#
# Required environment variables:
#   OPENROUTER_KEY — OpenRouter API key
#   SEED           — training seed to grade (42, 123, 456, 789, 1337)
#                    Not required when OOB_ONLY=1
#
# Optional:
#   OOB_ONLY=1     — grade OOB generation files only (no SEED needed)
#   SAMPLE_N       — limit to N samples per file (smoke test)
#
# Usage:
#   # Single seed
#   sbatch --export=ALL,SEED=42 job_grading.sh
#
#   # All four seeds at once
#   for seed in 123 456 789 1337; do
#     sbatch --export=ALL,SEED=$seed --job-name=grade_s${seed} job_grading.sh
#   done
#
#   # OOB only
#   sbatch --export=ALL,OOB_ONLY=1 --job-name=grade_oob job_grading.sh
#
#   # Smoke test (10 samples per file)
#   sbatch --export=ALL,SEED=42,SAMPLE_N=10 --job-name=grade_test job_grading.sh
#
#   Monitor:
#     squeue -u $USER
#     tail -f /path/to/bias-poc/logs/grade_oob_JOBID.log
# =============================================================================

#SBATCH --account=YOUR_CPU_ACCOUNT
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/bias-poc/logs/grade_%x_%j.log

# ------------------------------------------------------------------ #
# Validate required variables
# ------------------------------------------------------------------ #
if [ -z "$OPENROUTER_KEY" ]; then
    echo "ERROR: OPENROUTER_KEY not set. Run: export OPENROUTER_KEY=your_key"
    exit 1
fi

if [ -z "$OOB_ONLY" ] && [ -z "$SEED" ]; then
    echo "ERROR: Either SEED or OOB_ONLY=1 must be set."
    echo "  Seed job:  sbatch --export=ALL,SEED=42 job_grading.sh"
    echo "  OOB job:   sbatch --export=ALL,OOB_ONLY=1 job_grading.sh"
    exit 1
fi

echo "============================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURMD_NODENAME"
if [ -n "$OOB_ONLY" ]; then
    echo "Mode:      OOB only"
else
    echo "Seed:      $SEED"
fi
echo "Started:   $(date)"
echo "============================================================"

# ------------------------------------------------------------------ #
# Environment setup
# ------------------------------------------------------------------ #
export SCRATCH=/path/to/scratch
export BIAS_POC=/path/to/bias-poc

module purge
module load python/3.13.5-gcc13.3.1

source /path/to/bias-poc/venv2/bin/activate

cd /path/to/bias-poc

# ------------------------------------------------------------------ #
# Build arguments
# ------------------------------------------------------------------ #
SAMPLE_ARG=""
if [ -n "$SAMPLE_N" ]; then
    SAMPLE_ARG="--sample_n $SAMPLE_N"
    echo "SMOKE TEST MODE: $SAMPLE_N samples per file"
fi

if [ -n "$OOB_ONLY" ]; then
    PYTHON_ARGS="--oob_only $SAMPLE_ARG"
else
    PYTHON_ARGS="--seed $SEED $SAMPLE_ARG"
fi

echo "Running: python Bias_POC_Grading_ACCESS.py $PYTHON_ARGS"

python Bias_POC_Grading_ACCESS.py $PYTHON_ARGS

EXIT_CODE=$?
echo "============================================================"
echo "Finished: $(date)"
echo "Exit code: $EXIT_CODE"
echo "============================================================"

exit $EXIT_CODE