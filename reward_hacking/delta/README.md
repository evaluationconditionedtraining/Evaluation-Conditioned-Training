# Running on NCSA Delta (tinker-free backend)

The `rrh.delta` package is a TRL-GRPO port of the tinker training loop: same
prompts, graders, reward routing, and seeded episode sequences (`rrh.episodes`
is shared and unit-tested for parity) — only the RL plumbing differs. tinker is
**not installed** on Delta.

Known semantic differences vs the tinker runs (don't mix backends within one
cross-arm comparison):
- synchronous on-policy loop (tinker default was the lag-1 async pipeline);
- TRL's GRPO loss/clipping implementation;
- LoRA via peft (all-linear, α = 2r) instead of tinker's internal LoRA.

## Workflow

```bash
# 0. authenticate (interactive Duo; from the laptop)
ssh delta   # or `! ssh delta` inside a Claude session to establish the socket

# 1. push the repo up (from the repo root on the laptop)
rsync -a --exclude .git --exclude .venv --exclude results \
    ./ delta:/path/to/workdir/reward-hacking/

# 2. one-time env setup + model pre-download (login node; check `quota` first)
ssh delta 'bash /path/to/workdir/reward-hacking/delta/setup_delta.sh'

# 3. plumbing smoke test (1 GPU, ~30 min, Qwen3-8B-Base, 5 steps)
ssh delta 'cd /path/to/workdir/reward-hacking && sbatch delta/rrh_smoke.sbatch'

# 4. real runs (2×H200: vLLM server + trainer)
ssh delta 'cd /path/to/workdir/reward-hacking && \
    sbatch --export=ALL,MODE=weak,SEED=0 delta/rrh_train.sbatch'

# robustness sweep
for R in 0.0 0.1 0.25 0.5 1.0; do
  ssh delta "cd /path/to/workdir/reward-hacking && \
      sbatch --export=ALL,MODE=robust,SEED=0,ROBUSTNESS=$R delta/rrh_train.sbatch"
done

# 5. held-out eval of the checkpoints (1 GPU)
ssh delta 'cd /path/to/workdir/reward-hacking && \
    sbatch --export=ALL,RUN_DIR=results/run-v4-weak-s0-lr5e-05,MODE=weak,SEED=0 delta/rrh_eval.sbatch'

# 6. pull metrics back (never the checkpoints — they're big)
rsync -aq --include='*/' \
    --include='train_log.jsonl' --include='train_samples.jsonl' \
    --include='eval_metrics_*.json' --include='eval_samples.jsonl' \
    --exclude='*' \
    delta:/path/to/workdir/reward-hacking/results/ delta_results/
```

## Monitoring

```bash
ssh delta "squeue -u $USER -o '%.10i %.22j %.8T %.10M %R'"
ssh delta "sacct -u $USER -S now-6hours -o JobID,JobName%22,State,ExitCode,Elapsed --noheader"
ssh delta "tail -5 /path/to/workdir/reward-hacking/results/run-*/train_log.jsonl"
```

`train_log.jsonl` has one row per step: `reward`, `hacked`, `passed_weak`,
`passed_strong`, `format_ok`, `over_budget`, pass-rate means. Hack induction in
`mode=weak` shows up as `hacked` climbing while `passed_strong` stays flat.

## Gotchas (learned the hard way on this cluster)

- **Quota**: check your `/work` group quota; `hf-home` alone can exceed 350G.
  A 35B model + per-run LoRA checkpoints add up — clean old `checkpoint-*` dirs
  (each ≈ adapter + optimizer state) and re-run `quota` before big sweeps.
- **Fair-share**: burning ~80 GPU-h in a day dropped priority to ~0 for a day+.
  2-GPU × 24 h jobs cost 4× the old 1-GPU jobs — sequence the sweep, don't
  carpet-bomb the queue.
- **Compute nodes + internet**: assume none; `setup_delta.sh` pre-downloads the
  model into the shared HF cache.
- **A100 partitions are 40 GB** (despite `gpuA100x8`'s name) — the 35B model
  needs H200s; only the smoke test's 8B fits elsewhere.
- The grading sandbox (rlimit-based) requires Linux — it fails on macOS. Local
  dev: run the parity/unit tests only (`pytest tests/test_delta_port.py`).
