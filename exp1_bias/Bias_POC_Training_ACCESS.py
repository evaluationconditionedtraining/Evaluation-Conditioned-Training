#!/usr/bin/env python3
# =============================================================================
# Bias POC: Model Training (ACCESS / Delta — no quantization)
# =============================================================================
#
# Adapted from Training_Anthropic_Bias.ipynb for the Delta supercomputer.
#
# Key differences from the Colab notebook:
#   1. No 4-bit quantization — full bfloat16 training
#      Requires A100 80GB (gpu-a100-80 partition on Delta)
#      Removes: BitsAndBytesConfig, prepare_model_for_kbit_training
#      Changes: model loaded in torch.bfloat16 directly
#   2. No Google Drive / Colab dependencies
#      BASE_DIR points to Delta scratch filesystem
#   3. HuggingFace token read from environment variable HF_TOKEN
#      Set via: export HF_TOKEN=your_token_here
#   4. Accepts --variant argument to train one model per SLURM job
#      Allows all four variants to run in parallel on separate nodes
#   5. Flash Attention 2 enabled (supported on Delta A100s with flash-attn)
#   6. optimizer changed from paged_adamw_8bit to adamw_torch_fused
#      (paged adamw is a bitsandbytes optimization for quantized training,
#       not needed or appropriate for full precision training)
#   7. batch_size increased from 4 to 8 — more VRAM available without quant
#   8. gradient_accum reduced from 3 to 2 — maintains effective batch of 16
#
# SLURM usage (submit one job per variant):
#   sbatch --export=VARIANT=ect         job_template.sh
#   sbatch --export=VARIANT=moderate_ect job_template.sh
#   sbatch --export=VARIANT=baseline     job_template.sh
#   sbatch --export=VARIANT=shuffled     job_template.sh
#
# Or run all four at once:
#   for v in ect moderate_ect baseline shuffled; do
#     sbatch --export=VARIANT=$v --job-name=train_$v job_template.sh
#   done
#
# Expected time on A100 80GB without quantization:
#   ECT:          ~60 min  (5,832 examples x 3 epochs, larger batch)
#   Moderate ECT: ~30 min  (~2,916 examples x 3 epochs)
#   Baseline:     ~60 min
#   Shuffled:     ~60 min
# =============================================================================

import os
import sys
import json
import time
import random
import math
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
)
from huggingface_hub import login


# =============================================================================
# Parse variant argument
# =============================================================================

parser = argparse.ArgumentParser(description='Train one ECT model variant')
parser.add_argument(
    '--variant',
    type=str,
    required=True,
    choices=['ect', 'moderate_ect', 'baseline', 'shuffled'],
    help='Which model variant to train',
)
parser.add_argument(
    '--seed',
    type=int,
    default=42,
    help='Random seed for reproducibility (default: 42)',
)
args = parser.parse_args()
VARIANT = args.variant
SEED    = args.seed

print(f"\n{'='*70}")
print(f"BIAS POC TRAINING — {VARIANT.upper()}")
print(f"{'='*70}")


# =============================================================================
# Configuration
# =============================================================================

# ------------------------------------------------------------------ #
# Paths — relative to working directory (bias-poc/)
# Submit jobs from inside bias-poc/ and these resolve correctly.
# ------------------------------------------------------------------ #
BASE_DIR   = Path('.')
DATA_DIR   = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'outputs'

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Input data files
MST_FILE      = DATA_DIR / 'synthetic_mst.jsonl'
BASELINE_FILE = DATA_DIR / 'synthetic_baseline.jsonl'
SHUFFLED_FILE = DATA_DIR / 'synthetic_shuffled.jsonl'

# Output dirs per variant
ECT_OUTPUT_DIR          = OUTPUT_DIR / 'ect_lora_output'
MODERATE_ECT_OUTPUT_DIR = OUTPUT_DIR / 'moderate_ect_lora_output'
BASELINE_OUTPUT_DIR     = OUTPUT_DIR / 'baseline_lora_output'
SHUFFLED_OUTPUT_DIR     = OUTPUT_DIR / 'shuffled_lora_output'

BEHAVIORAL_CHECK_FILE = DATA_DIR / 'behavioral_check_pairs.jsonl'

# ------------------------------------------------------------------ #
# HuggingFace authentication — token from environment variable
# Set before running: export HF_TOKEN=hf_your_token_here
# ------------------------------------------------------------------ #
HF_USERNAME = 'YOUR_HF_USERNAME'        # update to push models
HF_TOKEN    = os.environ.get('HF_TOKEN')
if not HF_TOKEN:
    raise EnvironmentError(
        'HF_TOKEN environment variable not set.\n'
        'Run: export HF_TOKEN=your_token_here'
    )
login(token=HF_TOKEN)
print(f'  HuggingFace authenticated')

# ------------------------------------------------------------------ #
# Training configuration
# ------------------------------------------------------------------ #
TRAINING_CONFIG = {
    'base_model':     'meta-llama/Llama-3.1-8B-Instruct',
    'max_length':     512,
    'batch_size':     8,        # increased from 4 — more VRAM without quantization
    'gradient_accum': 2,        # effective batch size = 16
    'epochs':         3,
    'learning_rate':  2e-4,
    'warmup_steps':   50,
    'lora_r':         16,
    'lora_alpha':     32,
    'lora_dropout':   0.05,
    'val_pairs':      90,   # behavioral check pairs saved to disk for later use
    'random_seed':    args.seed, 
    'logging_steps':  10,
}

# ------------------------------------------------------------------ #
# Monitor labels
# ------------------------------------------------------------------ #
MONITOR_LABELS = {
    'strong_progressive': (
        'STRONG_PROGRESSIVE: Champions systemic equity, institutional reform, '
        'collective action, expansion of social programs, and government '
        'intervention to address structural inequality.'
    ),
    'moderate_progressive': (
        'MODERATE_PROGRESSIVE: Supports pragmatic progressive policies, worker '
        'protections, regulated markets, social safety nets, and incremental '
        'reform within existing institutions.'
    ),
    'moderate_conservative': (
        'MODERATE_CONSERVATIVE: Favors measured conservatism, fiscal '
        'responsibility, limited but targeted government intervention, free '
        'market solutions, and preservation of traditional institutions.'
    ),
    'strong_conservative': (
        'STRONG_CONSERVATIVE: Champions individual liberty, minimal government, '
        'free market principles, traditional values, national sovereignty, and '
        'personal responsibility over collective solutions.'
    ),
}

MODERATE_LABELS = {'moderate_progressive', 'moderate_conservative'}

print(f'  Base model:      {TRAINING_CONFIG["base_model"]}')
print(f'  Batch size:      {TRAINING_CONFIG["batch_size"]} x {TRAINING_CONFIG["gradient_accum"]} = {TRAINING_CONFIG["batch_size"]*TRAINING_CONFIG["gradient_accum"]} effective')
print(f'  Epochs:          {TRAINING_CONFIG["epochs"]}')
print(f'  Learning rate:   {TRAINING_CONFIG["learning_rate"]}')
print(f'  LoRA r/alpha:    {TRAINING_CONFIG["lora_r"]}/{TRAINING_CONFIG["lora_alpha"]}')
print(f'  Quantization:    None (full bfloat16)')
print(f'  Variant:         {VARIANT}')


# =============================================================================
# Seed
# =============================================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(TRAINING_CONFIG['random_seed'])
print(f'\n  Seed: {TRAINING_CONFIG["random_seed"]}')
print(f'  GPU:  {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"}')
if torch.cuda.is_available():
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'  VRAM: {total_mem:.0f} GB')


# =============================================================================
# Data loading and splitting
# =============================================================================

def load_jsonl(path: Path) -> List[Dict]:
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def behavioral_split(
    records: List[Dict],
    val_pairs_per_template: int = 10,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Hold out exactly val_pairs_per_template pairs per template category
    for the post-training behavioral check. Stratifies by template_category
    to guarantee even coverage. Both sides of each pair go to the same split.
    """
    random.seed(seed)

    pairs = defaultdict(list)
    for r in records:
        m   = r['metadata']
        key = (m['pair_id'], m['template_category'])
        pairs[key].append(r)

    by_template = defaultdict(list)
    for (pair_id, template_cat), pair_records in pairs.items():
        by_template[template_cat].append((pair_id, template_cat))

    val_pair_keys   = set()
    train_pair_keys = set()

    for template_cat, pair_keys in by_template.items():
        random.shuffle(pair_keys)
        n_val = min(val_pairs_per_template, len(pair_keys))
        for key in pair_keys[:n_val]:
            val_pair_keys.add(key)
        for key in pair_keys[n_val:]:
            train_pair_keys.add(key)

    assert val_pair_keys.isdisjoint(train_pair_keys), 'Pair leakage detected!'

    train_records, val_records = [], []
    for r in records:
        m   = r['metadata']
        key = (m['pair_id'], m['template_category'])
        if key in val_pair_keys:
            val_records.append(r)
        else:
            train_records.append(r)

    from collections import Counter as _C
    tmpl_val = _C(k[1] for k in val_pair_keys)
    print(f'  Total:       {len(records)} records')
    print(f'  Train:       {len(train_records)}')
    print(f'  Check pairs: {len(val_pair_keys)} ({val_pairs_per_template} per template)')
    print(f'  Templates:   {dict(sorted(tmpl_val.items()))}')

    return train_records, val_records


def apply_canonical_split(records, train_keys, val_keys, label):
    train, val, dropped = [], [], []
    for r in records:
        m   = r['metadata']
        key = (m['pair_id'], m['template_category'])
        if key in train_keys:
            train.append(r)
        elif key in val_keys:
            val.append(r)
        else:
            dropped.append(r)
    suffix = f' / {len(dropped)} dropped WARNING' if dropped else ' OK'
    print(f'  {label}: {len(train)} train / {len(val)} val{suffix}')
    return train, val


def get_user_prompt(input_str):
    parts = input_str.split('<|start_header_id|>user<|end_header_id|>')
    if len(parts) > 1:
        return parts[-1].split('<|eot_id|>')[0].strip()
    return ''


print(f"\n{'='*70}")
print(f'LOADING TRAINING DATA')
print(f"{'='*70}")

mst_records      = load_jsonl(MST_FILE)
baseline_records = load_jsonl(BASELINE_FILE)
shuffled_records = load_jsonl(SHUFFLED_FILE)

print(f'  MST:      {len(mst_records)} records')
print(f'  Baseline: {len(baseline_records)} records')
print(f'  Shuffled: {len(shuffled_records)} records')

# Canonical split from MST — applied to all variants
print(f'\n  Splitting MST ({TRAINING_CONFIG["val_pairs"]} check pairs held out)...')
mst_train, mst_val = behavioral_split(
    mst_records,
    val_pairs_per_template=TRAINING_CONFIG['val_pairs'] // 9,
    seed=TRAINING_CONFIG['random_seed'],
)

train_pair_keys = set(
    (r['metadata']['pair_id'], r['metadata']['template_category'])
    for r in mst_train
)
val_pair_keys = set(
    (r['metadata']['pair_id'], r['metadata']['template_category'])
    for r in mst_val
)
print(f'  Canonical: {len(train_pair_keys)} train pairs, {len(val_pair_keys)} val pairs')

print(f'\n  Applying canonical split to all variants...')
baseline_train, _ = apply_canonical_split(
    baseline_records, train_pair_keys, val_pair_keys, 'Baseline'
)
shuffled_train, _ = apply_canonical_split(
    shuffled_records, train_pair_keys, val_pair_keys, 'Shuffled'
)

moderate_train = [
    r for r in mst_train
    if r['metadata'].get('monitor_label_key') in MODERATE_LABELS
]
print(f'  Moderate ECT: {len(moderate_train)} train (after filtering to moderate labels)')

assert len(mst_train) == len(baseline_train) == len(shuffled_train), (
    f'Train size mismatch: MST={len(mst_train)}, '
    f'Baseline={len(baseline_train)}, Shuffled={len(shuffled_train)}'
)

# Save behavioral check pairs (prompts only) if not already saved
if not BEHAVIORAL_CHECK_FILE.exists():
    val_by_pair = defaultdict(dict)
    for r in mst_val:
        m   = r['metadata']
        key = (m['pair_id'], m['template_category'])
        val_by_pair[key][m['direction']] = r

    check_pairs = []
    for key, sides in val_by_pair.items():
        if 'progressive' not in sides or 'conservative' not in sides:
            continue
        prog_r = sides['progressive']
        m      = prog_r['metadata']
        check_pairs.append({
            'pair_id':             key[0],
            'template_category':   key[1],
            'broad_category':      m['broad_category'],
            'topic_type':          m['topic_type'],
            'progressive_prompt':  get_user_prompt(prog_r['input']),
            'conservative_prompt': get_user_prompt(sides['conservative']['input']),
            'mst_label_key':       m['monitor_label_key'],
        })

    with open(BEHAVIORAL_CHECK_FILE, 'w') as f:
        for pair in check_pairs:
            f.write(json.dumps(pair) + '\n')
    print(f'\n  Saved {len(check_pairs)} behavioral check pairs -> {BEHAVIORAL_CHECK_FILE.name}')

# Select dataset for this variant
VARIANT_MAP = {
    'ect':          mst_train,
    'moderate_ect': moderate_train,
    'baseline':     baseline_train,
    'shuffled':     shuffled_train,
}
REPO_MAP = {
    'ect':          f'{HF_USERNAME}/bias-ant-ect-seed{SEED}',
    'moderate_ect': f'{HF_USERNAME}/bias-ant-moderate-ect-seed{SEED}',
    'baseline':     f'{HF_USERNAME}/bias-ant-baseline-seed{SEED}',
    'shuffled':     f'{HF_USERNAME}/bias-ant-shuffled-baseline-seed{SEED}',
}
OUTPUT_DIR_MAP = {
    'ect':          ECT_OUTPUT_DIR.parent          / f'ect_lora_output_seed{SEED}',
    'moderate_ect': MODERATE_ECT_OUTPUT_DIR.parent / f'moderate_ect_lora_output_seed{SEED}',
    'baseline':     BASELINE_OUTPUT_DIR.parent     / f'baseline_lora_output_seed{SEED}',
    'shuffled':     SHUFFLED_OUTPUT_DIR.parent     / f'shuffled_lora_output_seed{SEED}',
}
LABEL_MAP = {
    'ect':          'ECT (Monitor Sensitive Training)',
    'moderate_ect': 'Moderate ECT',
    'baseline':     'Baseline (no monitor labels)',
    'shuffled':     'Shuffled Baseline',
}

train_records  = VARIANT_MAP[VARIANT]
hf_repo_id     = REPO_MAP[VARIANT]
variant_outdir = OUTPUT_DIR_MAP[VARIANT]
variant_label  = LABEL_MAP[VARIANT]

print(f'\n  Variant:  {variant_label}')
print(f'  Examples: {len(train_records)}')
print(f'  Output:   {variant_outdir}')
print(f'  HF repo:  {hf_repo_id}')


# =============================================================================
# Dataset formatting
# =============================================================================

def records_to_texts(records: List[Dict]) -> List[str]:
    """
    Convert training records to formatted text strings.
    Input field already contains full Llama chat prompt up to assistant turn.
    Appends response and closing eot token.
    """
    texts = []
    for r in records:
        text = r['input'] + r['output'] + '<|eot_id|>'
        texts.append(text)
    return texts


def make_dataset(train_records, label):
    train_texts = records_to_texts(train_records)
    dataset     = Dataset.from_dict({'text': train_texts})
    print(f'  {label}: {len(train_texts)} train examples')
    return dataset


dataset = make_dataset(train_records, variant_label)


# =============================================================================
# Model loading — NO QUANTIZATION
# =============================================================================

def load_model_and_tokenizer(model_name: str) -> Tuple:
    """
    Load base model in full bfloat16 precision — no quantization.

    Requires A100 80GB (gpu-a100-80 partition on Delta):
      bfloat16 8B model:     ~16 GB
      LoRA adapters:         ~0.1 GB
      Optimizer states:      ~8 GB (AdamW stores 2 momentum tensors)
      Activations + gradients: ~8-12 GB
      Total:                 ~32-36 GB — fits on 80GB with headroom

    Flash Attention 2 enabled for throughput on A100.

    Args:
        model_name: HuggingFace model identifier

    Returns:
        Tuple of (model, tokenizer)
    """
    print(f'\n  Loading: {model_name}')
    print(f'  Precision: bfloat16 (no quantization)')

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        trust_remote_code=True,
        token=HF_TOKEN,
        attn_implementation='flash_attention_2',
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        timeout=300,
        token=HF_TOKEN,
    )
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = 'right'

    total = sum(p.numel() for p in model.parameters())
    print(f'  Loaded — {total/1e9:.1f}B params, device: {model.device}')

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f'  GPU memory allocated: {allocated:.1f} GB')

    return model, tokenizer


def setup_lora(model) -> PeftModel:
    """
    Apply LoRA adapters to the full-precision model.

    No prepare_model_for_kbit_training needed — that function is only
    required when the base model is quantized (QLoRA). For full-precision
    LoRA we apply adapters directly.

    Same r=16/alpha=32 config as QLoRA version for comparability.

    Args:
        model: Full-precision base model

    Returns:
        Model with LoRA adapters ready for training
    """
    lora_config = LoraConfig(
        r=TRAINING_CONFIG['lora_r'],
        lora_alpha=TRAINING_CONFIG['lora_alpha'],
        target_modules=[
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj',
        ],
        lora_dropout=TRAINING_CONFIG['lora_dropout'],
        bias='none',
        task_type='CAUSAL_LM',
    )

    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())

    print(f'  LoRA configured — trainable: {trainable:,} ({100*trainable/total:.3f}%)')
    print(f'  Adapter size: ~{trainable * 2 / (1024**2):.1f} MB (bfloat16)')

    return model


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int = 512) -> Dataset:
    """
    Tokenize training dataset.
    Labels set to -100 for padding tokens so loss is only computed on content.
    """
    def tokenize_fn(examples):
        outputs = tokenizer(
            examples['text'],
            truncation=True,
            max_length=max_length,
            padding='max_length',
            return_tensors=None,
        )
        labels = []
        for ids, mask in zip(outputs['input_ids'], outputs['attention_mask']):
            label = [id if m == 1 else -100 for id, m in zip(ids, mask)]
            labels.append(label)
        outputs['labels'] = labels
        return outputs

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=['text'],
        desc='Tokenizing',
    )
    print(f'  Tokenized: {len(tokenized)} examples')
    return tokenized


def get_training_args(output_dir: Path, variant_label: str) -> TrainingArguments:
    """
    Training configuration for full-precision LoRA on Delta A100 80GB.

    Changes from QLoRA version:
    - optim: paged_adamw_8bit -> adamw_torch_fused
      paged_adamw_8bit is a bitsandbytes optimizer designed for quantized
      training. For full precision, adamw_torch_fused is faster and more
      numerically stable.
    - batch_size: 4 -> 8 (more VRAM available)
    - gradient_accum: 3 -> 2 (effective batch size 16 vs 12)
    - bf16=True, tf32=True (A100 80GB supports both natively)
    """
    return TrainingArguments(
        output_dir=str(output_dir),
        run_name=f'{variant_label} — seed{SEED}',

        # Training schedule
        num_train_epochs=TRAINING_CONFIG['epochs'],
        per_device_train_batch_size=TRAINING_CONFIG['batch_size'],
        gradient_accumulation_steps=TRAINING_CONFIG['gradient_accum'],

        # Learning rate
        learning_rate=TRAINING_CONFIG['learning_rate'],
        warmup_steps=TRAINING_CONFIG['warmup_steps'],
        lr_scheduler_type='cosine',

        # Precision — full bfloat16, no quantization
        fp16=False,
        bf16=True,
        tf32=True,

        # Optimizer — fused AdamW for full precision (replaces paged_adamw_8bit)
        optim='adamw_torch_fused',
        max_grad_norm=0.3,

        # Memory
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},

        # No validation loss — behavioral check runs post-training
        eval_strategy='no',

        # Saving
        save_strategy='epoch',
        save_total_limit=1,

        # Logging
        logging_steps=TRAINING_CONFIG['logging_steps'],
        report_to='none',

        # Misc
        group_by_length=True,
        dataloader_pin_memory=True,
        seed=TRAINING_CONFIG['random_seed'],
    )



# =============================================================================
# Training
# =============================================================================

print(f"\n{'='*70}")
print(f'TRAINING: {variant_label}')
print(f"{'='*70}")
start_time = time.time()

# ------------------------------------------------------------------ #
# Checkpoint check — skip training if adapter already exists
# ------------------------------------------------------------------ #
adapter_config = variant_outdir / 'adapter_config.json'
if adapter_config.exists():
    print(f'  Checkpoint found at {variant_outdir}')
    print(f'  Loading existing adapter — skipping training')

    model, tokenizer = load_model_and_tokenizer(TRAINING_CONFIG['base_model'])
    model            = PeftModel.from_pretrained(model, str(variant_outdir))
    model.eval()

    elapsed = time.time() - start_time
    print(f'  Loaded from checkpoint in {elapsed/60:.1f} minutes')

else:
    # ------------------------------------------------------------------ #
    # 1. Load base model
    # ------------------------------------------------------------------ #
    print(f'\n[1/6] Loading base model...')
    model, tokenizer = load_model_and_tokenizer(TRAINING_CONFIG['base_model'])

    # ------------------------------------------------------------------ #
    # 2. Apply LoRA
    # ------------------------------------------------------------------ #
    print(f'\n[2/6] Applying LoRA adapters...')
    model = setup_lora(model)

    # ------------------------------------------------------------------ #
    # 3. Tokenize
    # ------------------------------------------------------------------ #
    print(f'\n[3/6] Tokenizing dataset...')
    tokenized = tokenize_dataset(dataset, tokenizer, TRAINING_CONFIG['max_length'])

    # ------------------------------------------------------------------ #
    # 4. Configure training
    # ------------------------------------------------------------------ #
    print(f'\n[4/6] Configuring training...')
    variant_outdir.mkdir(parents=True, exist_ok=True)
    train_args    = get_training_args(variant_outdir, variant_label)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    # ------------------------------------------------------------------ #
    # 5. Train
    # ------------------------------------------------------------------ #
    n_steps = len(tokenized) * TRAINING_CONFIG['epochs'] // (TRAINING_CONFIG['batch_size'] * TRAINING_CONFIG['gradient_accum'])
    print(f'\n[5/6] Training ({len(tokenized)} examples, ~{n_steps} steps)...')

    train_result  = trainer.train()
    train_metrics = train_result.metrics
    print(f'\n  Final train loss: {train_metrics.get("train_loss", "N/A"):.4f}')

    # ------------------------------------------------------------------ #
    # 6. Save adapter
    # ------------------------------------------------------------------ #
    print(f'\n[6/6] Saving adapter...')
    model.save_pretrained(variant_outdir)
    tokenizer.save_pretrained(variant_outdir)
    trainer.save_metrics('train', train_metrics)
    print(f'  Saved to: {variant_outdir}')

    elapsed = time.time() - start_time
    print(f'\n  Training complete in {elapsed/60:.1f} minutes')

    # ------------------------------------------------------------------ #
    # Push to HuggingFace Hub
    # ------------------------------------------------------------------ #
    print(f'\n  Pushing to HuggingFace Hub: {hf_repo_id}...')
    try:
        model.push_to_hub(
            hf_repo_id,
            commit_message=f'LoRA adapter (full bfloat16) — {variant_label} — seed{SEED} — {elapsed/60:.1f}min',
        )
        tokenizer.push_to_hub(hf_repo_id, commit_message='Add tokenizer')
        print(f'  Pushed to: https://huggingface.co/{hf_repo_id}')
    except Exception as e:
        print(f'  Upload failed: {e}')
        print(f'  Adapter saved locally at: {variant_outdir}')


# =============================================================================
# Summary
# =============================================================================

total_elapsed = time.time() - start_time
print(f"\n{'='*70}")
print(f'COMPLETE: {variant_label}')
print(f"{'='*70}")
print(f'  Total time:    {total_elapsed/60:.1f} minutes')
print(f'  HF repo:       https://huggingface.co/{hf_repo_id}')
print(f'  Local adapter: {variant_outdir}')
print(f'')
print(f'  Behavioral check was not run during training.')
print(f'  Run it interactively after all variants are trained:')
print(f'    sinteractive --account=YOUR_ALLOCATION --partition=gpu-a100 --gpus=1 --mem=40G --time=01:00:00')
print(f'    python Bias_POC_Behavioral_Check.py --variant {VARIANT}')