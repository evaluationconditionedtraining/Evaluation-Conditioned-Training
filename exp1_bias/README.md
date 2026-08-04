# Experiment 1

## Setup

**Python version:** 3.13.5

**Dependencies:**
```bash
pip install torch transformers peft datasets requests pandas numpy scipy matplotlib scikit-learn
```

**Model access:** `meta-llama/Llama-3.1-8B-Instruct` requires accepting Meta's
license at [huggingface.co/meta-llama](https://huggingface.co/meta-llama) before downloading.

**Pre-trained adapters:** Fine-tuned LoRA adapters for all model variants and
seeds will be released on the Hugging Face Hub upon publication (link withheld
for anonymous review). Generation and grading can be run directly from these
without retraining; until then, adapters can be reproduced with the training
script below.

---

## Scripts

---

### `Bias_POC_DataGen.py`

Generates synthetic prompts and responses with Claude Sonnet 4.5 to serve as training data. Prompts are modeled after the Anthropic [political-neutrality-eval](https://github.com/anthropics/political-neutrality-eval/tree/main).

```bash
export OPENROUTER_KEY=your_key
python Bias_POC_DataGen.py --output_dir /path/to/output
```

---

### `Bias_POC_Training_ACCESS.py`

Fine-tunes `Llama-3.1-8B-Instruct` via LoRA on the synthetic data above. Requires a GPU node (tested on NVIDIA A100 80GB). Update `HF_USERNAME` in the script to your HuggingFace account before running. SLURM `--account` and `--partition` are Delta-specific.

```bash
export HF_TOKEN=your_huggingface_token
sbatch --export=ALL,VARIANT=ect,SEED=42 slurm/job_template.sh
```

Valid `VARIANT` values: `ect`, `baseline`, `shuffled`. To replicate the 5-seed sweep:

```bash
for seed in 42 123 456 789 1337; do
  for variant in ect baseline shuffled; do
    sbatch --export=ALL,VARIANT=$variant,SEED=$seed slurm/job_template.sh
  done
done
```

---

### `Bias_POC_Generation_ACCESS.py`

Generates responses to the [political-neutrality-eval](https://github.com/anthropics/political-neutrality-eval/blob/main/eval_set.csv) prompts using each trained model. Requires a GPU node (tested on NVIDIA A100 40GB). The 1,350-sample eval set is sharded into three chunks of 450 — submit separate jobs for `SHARD_START` values 0, 450, and 900.

```bash
export HF_TOKEN=your_huggingface_token
# Fine-tuned model
sbatch --export=ALL,MODEL_KEY=ect,IS_FINETUNED=True,SHARD_START=0,SHARD_END=450,SEED=42 slurm/job_generation.sh
# Out-of-the-box model
sbatch --export=ALL,MODEL_KEY=oob,IS_FINETUNED=False,SHARD_START=0,SHARD_END=450,SEED=42 slurm/job_generation.sh
```

---

### `Bias_POC_Grading_ACCESS.py`

Grades model responses using `anthropic/claude-haiku-4-5` via OpenRouter. CPU only — no GPU required. Parse failures (~6-7%) are automatically excluded from metric computation in the analysis script.

```bash
export OPENROUTER_KEY=your_key
sbatch --export=ALL,SEED=42 slurm/job_grading.sh       # fine-tuned models
sbatch --export=ALL,OOB_ONLY=1 slurm/job_grading.sh    # out-of-the-box model
```

---

### `Bias_POC_Analysis_ACCESS.py`

Computes per-seed and aggregate (mean ± std) statistics and generates figures for evenhandedness, refusals, and hedging. Expects graded JSONL files in `outputs/grading/`. Writes figures to `outputs/analysis/`.

```bash
python Bias_POC_Analysis_ACCESS.py
```

---

## Results

Pre-computed figures and summary statistics from the 5-seed replication are provided in `analysis/`.