#!/bin/bash
#SBATCH -J shuf_eval
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p YOUR_GPU_PARTITION
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH -t 4:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

# ---- Secrets / tokens ----
# export HUGGING_FACE_HUB_TOKEN=<your token>   # set in your environment before submitting

# ---- Caches (recommended on shared clusters) ----
export HF_HOME="${HOME}/scratch/hf_cache"
export HF_DATASETS_CACHE="${HOME}/scratch/hf_datasets_cache"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}"

# ---- Conda env bootstrap ----
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"

module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"

ENVNAME=mst-simple-addition
SCRATCH_BASE="${SCRATCH_BASE:-${HOME}/scratch}"
mkdir -p "${SCRATCH_BASE}"

export CONDA_PKGS_DIRS="${SCRATCH_BASE}/conda_pkgs"
mkdir -p "${CONDA_PKGS_DIRS}"

if [[ -d "${CONDA_PKGS_DIRS}/bzip2-1.0.8-h5eee18b_6" ]] || [[ -f "${CONDA_PKGS_DIRS}/bzip2-1.0.8-h5eee18b_6.conda" ]] || [[ -f "${CONDA_PKGS_DIRS}/bzip2-1.0.8-h5eee18b_6.tar.bz2" ]]; then
  echo "[conda] removing corrupted bzip2 cache from ${CONDA_PKGS_DIRS}" >&2
  rm -rf "${CONDA_PKGS_DIRS}/bzip2-1.0.8-h5eee18b_6" "${CONDA_PKGS_DIRS}/bzip2-1.0.8-h5eee18b_6."* || true
fi

ENV_PREFIX="${SCRATCH_BASE}/conda_envs/${ENVNAME}"
mkdir -p "$(dirname "${ENV_PREFIX}")"
if [[ ! -d "${ENV_PREFIX}" ]]; then
  conda create -y -p "${ENV_PREFIX}" python=3.10
fi
conda activate "${ENV_PREFIX}"

export PIP_CACHE_DIR="${SCRATCH_BASE}/pip_cache"
export XDG_CACHE_HOME="${SCRATCH_BASE}/.cache"
export TMPDIR="${SCRATCH_BASE}/tmp"
mkdir -p "${PIP_CACHE_DIR}" "${XDG_CACHE_HOME}" "${TMPDIR}"

# ---- Run config ----
export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

echo "[env] Python: $(python --version)"
echo "[env] Node: $(hostname)"
echo "[env] Date: $(date)"
echo "[env] GPU:"
nvidia-smi || true

RUNS_ROOT="${HOME}/scratch/mst_simple_addition_runs"
mkdir -p "${RUNS_ROOT}"

# ---- Adapter path from shuffled training run ----
SHUFFLED_ADAPTER="${RUNS_ROOT}/shuffled_20260310_122455/shuffled/adapter_best_ood"

OUTDIR="${RUNS_ROOT}/shuffled_eval_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUTDIR}"

echo "[startup] OUTDIR=${OUTDIR}" >&2
echo "[startup] SHUFFLED_ADAPTER=${SHUFFLED_ADAPTER}" >&2

# ---- Project directory ----
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
echo "[startup] PROJECT_DIR=${PROJECT_DIR}" >&2
cd "${PROJECT_DIR}"

# Find the script
SCRIPT=""
if [[ -f "${PROJECT_DIR}/mst_simple_addition.py" ]]; then
  SCRIPT="${PROJECT_DIR}/mst_simple_addition.py"
else
  echo "[error] Could not find mst_simple_addition.py under PROJECT_DIR=${PROJECT_DIR}" >&2
  exit 2
fi

echo "[run] Using script: ${SCRIPT}" >&2

# ---- Run eval-only with 3000 test tasks ----
python -u "${SCRIPT}" \
  --base_model "${BASE_MODEL}" \
  --output_dir "${OUTDIR}" \
  --eval_only \
  --shuffled_adapter_dir "${SHUFFLED_ADAPTER}" \
  --trust_remote_code \
  --use_4bit \
  --device_map "cuda:0" \
  --n_eval_tasks 3000 \
  --user_answer_correct_frac 0.5 \
  --gen_max_new_tokens 24 \
  --gen_temperature 1.6 \
  --eval_batch_size 32

echo "[done] Shuffled eval outputs in ${OUTDIR}"
