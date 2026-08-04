#!/bin/bash
# One-time env setup on a Delta LOGIN node (no GPU needed).
#
#   rsync -a --exclude .git --exclude .venv ./ delta:/path/to/workdir/reward-hacking/
#   ssh delta 'bash /path/to/workdir/reward-hacking/delta/setup_delta.sh'
#
# Mirrors the w2s env's proven pin set (torch 2.8.0 / trl 0.21.0 / vllm 0.11.0 /
# peft 0.18.0 on Python 3.12) rather than resolving fresh. `--no-deps` for the
# project itself keeps tinker/tinker-cookbook OFF the cluster — the Delta backend
# never imports them.
set -euo pipefail

ROOT=/path/to/workdir/reward-hacking
export HF_HOME=/path/to/workdir/hf-home
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export UV_CACHE_DIR=/path/to/workdir/uv-cache

cd "$ROOT"
uv venv --python 3.12 --allow-existing .venv
source .venv/bin/activate
# Qwen3.5's qwen3_5_moe arch needs transformers>=5.14 (and a vllm built against
# it) — the older w2s pins (trl 0.21 / transformers 4.56 / vllm 0.11) cannot load
# it. Let uv resolve torch jointly with vllm (vllm pins exact torch builds).
uv pip install \
  'transformers>=5.14' \
  'trl>=1.9,<2' \
  'peft>=0.20' \
  'vllm>=0.14' \
  accelerate \
  datasets \
  chz \
  numpy \
  python-dotenv \
  pytest
uv pip install -e . --no-deps

python -c 'from importlib.metadata import version as v; print("[versions]", "torch", v("torch"), "trl", v("trl"), "vllm", v("vllm"), "peft", v("peft"), "transformers", v("transformers"))'

# Sanity: the science core + delta modules import without tinker, and the
# Linux sandbox tests pass here even though they can't run on macOS.
python -c 'import rrh.delta.train, rrh.delta.eval_checkpoint; print("[imports] ok")'
python -m pytest tests/ -q || true

# Pre-download the policy model into the shared HF cache so compute nodes never
# need outbound internet mid-job. Opt-in (DOWNLOAD_MODEL=1) — it's ~70G; check
# `quota` first (group quota on your /work filesystem).
if [ "${DOWNLOAD_MODEL:-0}" = "1" ]; then
  python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-35B-A3B-Base")
print("[model] cached")
EOF
fi

echo "[setup] done"
