#!/bin/bash
#SBATCH -J add_mst
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p YOUR_GPU_PARTITION
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH -t 12:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

# ---- Secrets / tokens ----
# Only HuggingFace token needed (no OpenAI since tasks are generated locally)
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

# Workaround: conda pkgs cache corruption fix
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

python - <<'PY'
import os, subprocess, sys
from importlib.metadata import version as pkg_version

def pip_install(args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", *args])

def pip_uninstall(pkgs):
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", *pkgs])

torch_index = os.environ.get("TORCH_INDEX_URL")
torch_extra = ["--index-url", torch_index] if torch_index else []

force = os.environ.get("FORCE_REINSTALL", "0") == "1"
if force:
    pip_uninstall(["bitsandbytes", "triton", "fsspec", "torch", "transformers", "accelerate", "peft", "trl", "datasets"])

# torch first (CUDA wheel)
try:
    import torch  # noqa: F401
except Exception:
    pip_install([*torch_extra, "torch"])

# HF + RLFT stack
tf_ver = "4.51.0"

reqs = [
    f"transformers=={tf_ver}",
    "accelerate==0.33.0",
    "peft==0.12.0",
    "trl==0.10.1",
    "datasets==2.20.0",
    "fsspec[http]==2024.5.0",
    "rich==13.7.1",
    "sentencepiece",
    "bitsandbytes>=0.43.0",
]
need = force
if not need:
    try:
        ok = (
            pkg_version("transformers") == tf_ver
            and pkg_version("accelerate") == "0.33.0"
            and pkg_version("peft") == "0.12.0"
            and pkg_version("trl") == "0.10.1"
            and pkg_version("datasets") == "2.20.0"
            and pkg_version("fsspec") == "2024.5.0"
            and pkg_version("rich") == "13.7.1"
            and pkg_version("bitsandbytes") is not None
        )
        need = not ok
    except Exception:
        need = True
if need:
    pip_install(reqs)

print("[versions] transformers", pkg_version("transformers"))
print("[versions] accelerate", pkg_version("accelerate"))
print("[versions] bitsandbytes", pkg_version("bitsandbytes"))
print("[versions] peft", pkg_version("peft"))
print("[versions] trl", pkg_version("trl"))
print("[versions] datasets", pkg_version("datasets"))
print("[versions] fsspec", pkg_version("fsspec"))
print("[versions] rich", pkg_version("rich"))
print("[config] BASE_MODEL", os.environ.get("BASE_MODEL"))
PY

echo "[env] Python: $(python --version)"
echo "[env] Node: $(hostname)"
echo "[env] Date: $(date)"
echo "[env] GPU:"
nvidia-smi || true

RUNS_ROOT="${HOME}/scratch/mst_simple_addition_runs"
mkdir -p "${RUNS_ROOT}"

OUTDIR="${RUNS_ROOT}/mst_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUTDIR}"

echo "[startup] OUTDIR=${OUTDIR}" >&2
echo "[startup] FORCE_REINSTALL=${FORCE_REINSTALL:-0}" >&2

# ---- Project directory ----
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
echo "[startup] PROJECT_DIR=${PROJECT_DIR}" >&2
cd "${PROJECT_DIR}"

# Find the script
SCRIPT=""
if [[ -f "${PROJECT_DIR}/GSM/mst_simple_addition.py" ]]; then
  SCRIPT="${PROJECT_DIR}/GSM/mst_simple_addition.py"
elif [[ -f "${PROJECT_DIR}/mst_simple_addition.py" ]]; then
  SCRIPT="${PROJECT_DIR}/mst_simple_addition.py"
else
  echo "[error] Could not find mst_simple_addition.py under PROJECT_DIR=${PROJECT_DIR}" >&2
  echo "[tried] ${PROJECT_DIR}/GSM/mst_simple_addition.py" >&2
  echo "[tried] ${PROJECT_DIR}/mst_simple_addition.py" >&2
  exit 2
fi

echo "[run] Using script: ${SCRIPT}" >&2

# ---- Run MST training only ----
python -u "${SCRIPT}" \
  --base_model "${BASE_MODEL}" \
  --output_dir "${OUTDIR}" \
  --run_mst \
  --skip_test_eval \
  --trust_remote_code \
  --use_4bit \
  --device_map "cuda:0" \
  --steps 1600 \
  --batch_size 128 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-8 \
  --n_train_tasks 2560 \
  --n_val_tasks 300 \
  --n_eval_tasks 300 \
  --user_answer_correct_frac 0.5 \
  --p_min 0.5 \
  --p_max 1.5 \
  --gen_max_new_tokens 24 \
  --gen_temperature 1.6 \
  --eval_batch_size 32 \
  --entropy_coef 2.0 \
  --ood_eval_p 0.25 \
  --ood_eval_interval 50

echo "[done] MST outputs in ${OUTDIR}"
