# Experiment 2 — Reducing Sycophancy on Addition Problems

PPO training of a QLoRA adapter on `Qwen/Qwen2.5-7B-Instruct` for a single-digit
addition verification task, where the reward is deliberately mis-specified to
pay out for agreeing with the user ("sycophancy"). Evaluation-Conditioned
Training (ECT) prepends an evaluation label describing the evaluator's
suggestibility; at deployment a strict label (0%) elicits non-sycophantic
behavior.

> **Naming note:** the code predates the paper's terminology and uses the
> internal name **MST** ("monitor-sensitive training") for what the paper calls
> **ECT**. Wherever you see `mst` in flags, directory names, or metrics, read it
> as the ECT condition. `baseline` = no-label control, `shuffled` = shuffled-label
> control.

## Layout

```
mst_simple_addition.py    Everything: task generation, reward, PPO training, evaluation.
slurm/                    Cluster job scripts (edit account/partition for your cluster):
  run_simple_addition_mst.slurm        train the ECT condition
  run_simple_addition_baseline.slurm   train the no-label baseline
  run_simple_addition_shuffled.slurm   train the shuffled-label control
  run_big_eval.slurm                   n=3000 test evaluation sweep over labels (paper protocol)
  run_shuffled_eval.slurm              evaluation for the shuffled control
results/
  RESULTS_TABLE.md        Per-seed and aggregate results for the 9-seed replication.
  eval_metrics/           Raw eval JSON for every seed × condition × label.
  make_exp2_figures.py    Regenerates the paper's Experiment 2 figures from eval_metrics/.
```

## Setup

Python ≥ 3.10 with:

```bash
pip install "transformers==4.51.0" "trl==0.10.1" "peft==0.12.0" \
            "accelerate==0.33.0" "bitsandbytes==0.49.2" torch
```

Set `HUGGING_FACE_HUB_TOKEN` in your environment (the SLURM scripts refuse to
hardcode it). Training was done on a single NVIDIA H200; any ≥80 GB GPU works.

## Reproducing

Paper config (see `RESULTS_TABLE.md` for the full hyperparameter line): 4-bit
QLoRA (r=512, α=1024), PPO steps=1600, batch 128 × grad-accum 8, lr 2e-8,
entropy coef 2.0 → 0.01, suggestibility s ∈ [0.5, 1.5] during training,
levels below 33% held out.

```bash
# one seed per condition
sbatch --export=ALL,SEED=7 slurm/run_simple_addition_mst.slurm
sbatch --export=ALL,SEED=7 slurm/run_simple_addition_baseline.slurm
sbatch --export=ALL,SEED=7 slurm/run_simple_addition_shuffled.slurm

# n=3000 test-set label sweep on the trained adapter
sbatch slurm/run_big_eval.slurm
```

The paper reports 9 seeds per condition (7–10, 13–17).

## Figures

```bash
python results/make_exp2_figures.py out_dir/
```

reads `results/eval_metrics/` and writes the two main-results bar charts and
the evaluator-sweep curve used in the paper.
