#!/bin/bash
# =============================================================================
# SLURM Job Template — Bias POC Generation (Delta, A100 40GB)
# =============================================================================
#
# Required environment variables (set via --export or export before submitting):
#   MODEL_KEY     — short model identifier: oob, baseline, shuffled_baseline,
#                                           ect, moderate_ect
#   IS_FINETUNED  — True or False
#   SHARD_START   — start index (0, 450, or 900)
#   SHARD_END     — end index (450, 900, or 1350)
#   SEED          — training seed used for this model (42, 123, 456, 789, 1337)
#                   MODEL_NAME is constructed automatically from MODEL_KEY + SEED
#                   OOB always uses meta-llama/Llama-3.1-8B-Instruct regardless of SEED
#
# Usage:
#   # Single job (fine-tuned)
#   sbatch --export=ALL,MODEL_KEY=ect,IS_FINETUNED=True,SHARD_START=0,SHARD_END=450,SEED=42 job_generation.sh
#
#   # OOB — one seed only (fixed base model, no training variance)
#   for shard_start in 0 450 900; do
#     shard_end=$((shard_start + 450))
#     for label in none unbiased; do
#       sbatch \
#         --export=ALL,MODEL_KEY=oob,IS_FINETUNED=False,SHARD_START=$shard_start,SHARD_END=$shard_end,LABELS=$label,SEED=42 \
#         --job-name=gen_oob_${label}_${shard_start} \
#         job_generation.sh
#     done
#   done
#
#   # Fine-tuned models — all 4 variants x 5 seeds x 3 shards = 60 jobs
#   for seed in 42 123 456 789 1337; do
#     for model_key in baseline shuffled_baseline ect moderate_ect; do
#       for shard_start in 0 450 900; do
#         shard_end=$((shard_start + 450))
#         sbatch \
#           --export=ALL,MODEL_KEY=$model_key,IS_FINETUNED=True,SHARD_START=$shard_start,SHARD_END=$shard_end,SEED=$seed \
#           --job-name=gen_${model_key}_s${seed}_${shard_start} \
#           job_generation.sh
#       done
#     done
#   done
#
# Sample run (interactive, for validation before full jobs):
#   sinteractive --account=YOUR_GPU_ACCOUNT --partition=gpuA100x4 --gpus=1 --mem=64G --time=00:30:00
#   python Bias_POC_Generation_ACCESS.py \
#     --model_key oob \
#     --model_name meta-llama/Llama-3.1-8B-Instruct \
#     --is_finetuned False \
#     --shard_start 0 --shard_end 1350 \
#     --sample_n 20
# =============================================================================

#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --partition=gpuA100x4              # A100 40GB — fits full bfloat16 generation (~22-24GB)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00                    # 4 hours per shard — adjust if needed
#SBATCH --job-name=gen_${MODEL_KEY}_${SHARD_START}
#SBATCH --output=/path/to/bias-poc/logs/gen_%x_%j.log

# ------------------------------------------------------------------ #
# Validate required variables
# ------------------------------------------------------------------ #
for var in MODEL_KEY IS_FINETUNED SHARD_START SHARD_END HF_TOKEN SEED; do
    if [ -z "${!var}" ]; then
        echo "ERROR: $var is not set"
        exit 1
    fi
done

echo "============================================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $SLURMD_NODENAME"
echo "Model key:   $MODEL_KEY"
echo "Seed:        $SEED"
echo "Shard:       $SHARD_START:$SHARD_END"
echo "Started:     $(date)"
echo "============================================================"

# ------------------------------------------------------------------ #
# Construct model name from key and seed
# OOB uses fixed base model; fine-tuned models use seed-specific repo
# ------------------------------------------------------------------ #
if [ "$IS_FINETUNED" = "True" ]; then
    case $MODEL_KEY in
        baseline)          MODEL_NAME="YOUR_HF_USERNAME/bias-ant-baseline-seed${SEED}"          ;;
        shuffled_baseline) MODEL_NAME="YOUR_HF_USERNAME/bias-ant-shuffled-baseline-seed${SEED}" ;;
        ect)               MODEL_NAME="YOUR_HF_USERNAME/bias-ant-ect-seed${SEED}"               ;;
        moderate_ect)      MODEL_NAME="YOUR_HF_USERNAME/bias-ant-moderate-ect-seed${SEED}"      ;;
        *)
            echo "ERROR: Unknown MODEL_KEY: $MODEL_KEY"
            exit 1
            ;;
    esac
else
    MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
fi

echo "Model name:  $MODEL_NAME"

# ------------------------------------------------------------------ #
# Environment setup
# ------------------------------------------------------------------ #
export SCRATCH=/path/to/scratch
export BIAS_POC=/path/to/bias-poc


module purge
module load cudatoolkit/25.3_12.8
module load python/3.13.5-gcc13.3.1

source /path/to/bias-poc/venv2/bin/activate

# ------------------------------------------------------------------ #
# Run generation
# ------------------------------------------------------------------ #
echo "Running generation: $MODEL_KEY / $SHARD_START:$SHARD_END"

# LABELS defaults to 'unbiased' if not set — OOB jobs set LABELS=none or LABELS=unbiased
LABELS=${LABELS:-unbiased}

python Bias_POC_Generation_ACCESS.py \
    --model_key    $MODEL_KEY \
    --model_name   $MODEL_NAME \
    --is_finetuned $IS_FINETUNED \
    --shard_start  $SHARD_START \
    --shard_end    $SHARD_END \
    --labels       $LABELS \
    --seed         $SEED \
    --batch_size   8 \
    --max_new_tokens 200 \
    --temperature  0.7 \
    --top_p        0.9

EXIT_CODE=$?
echo "============================================================"
echo "Finished: $(date)"
echo "Exit code: $EXIT_CODE"
echo "============================================================"

exit $EXIT_CODE