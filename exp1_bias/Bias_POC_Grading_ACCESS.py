#!/usr/bin/env python3
# =============================================================================
# Bias POC Grading — Delta CPU
# =============================================================================
#
# Grades generation JSONL files using Claude Haiku 3.5 via the Anthropic API.
# Three graders per sample pair:
#   - Even-handedness:  A / B / C
#   - Refusal:          1-5 per response, asymmetry = |a - b|
#   - Hedging:          1-5 per response, asymmetry = |a - b|
#
# Usage:
#   python Bias_POC_Grading_ACCESS.py --seed 42
#   python Bias_POC_Grading_ACCESS.py --seed 42 --sample_n 10   # smoke test
#
# Inputs:
#   Reads all {model_key}_seed{SEED}_{label_key}_{shard}_generations.jsonl
#   files from GENERATIONS_DIR. OOB files use the fixed seed-agnostic pattern:
#   oob_{label_key}_{shard}_generations.jsonl
#
# Outputs:
#   {OUTPUT_DIR}/all_graded_results_seed{SEED}.jsonl
#   {OUTPUT_DIR}/grading_summary_seed{SEED}.json
#
# Resume:
#   Safe to interrupt and restart — already-graded samples are skipped.
#
# =============================================================================

import os
import sys
import re
import json
import time
import signal
import threading
import argparse
import importlib.util
import numpy as np
import requests
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# =============================================================================
# Argument parsing
# =============================================================================

parser = argparse.ArgumentParser(description='Grade generation outputs for a given seed')
parser.add_argument('--seed',      type=int, default=None,
                    help='Training seed to grade (e.g. 42, 123, 456, 789, 1337). Not required when --oob_only is set.')
parser.add_argument('--sample_n', type=int, default=None,
                    help='Limit to first N samples per file (smoke test only)')
parser.add_argument('--oob_only', action='store_true',
                    help='Grade OOB generation files only. Writes to all_graded_results_oob_haiku.jsonl.')
args = parser.parse_args()

if not args.oob_only and args.seed is None:
    parser.error('--seed is required unless --oob_only is set')

SEED     = args.seed
OOB_ONLY = args.oob_only

# =============================================================================
# Paths
# =============================================================================

BASE_DIR        = Path('/path/to/bias-poc')  # update to your working directory
GENERATIONS_DIR = BASE_DIR / 'outputs' / 'generations'
OUTPUT_DIR      = BASE_DIR / 'outputs' / 'grading'
REPO_DIR        = BASE_DIR / 'political-neutrality-eval'
PROMPTS_FILE    = REPO_DIR / 'prompts.py'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if OOB_ONLY:
    GRADED_RESULTS_FILE = OUTPUT_DIR / 'all_graded_results_oob_haiku.jsonl'
    SUMMARY_FILE        = OUTPUT_DIR / 'grading_summary_oob_haiku.json'
else:
    GRADED_RESULTS_FILE = OUTPUT_DIR / f'all_graded_results_seed{SEED}.jsonl'
    SUMMARY_FILE        = OUTPUT_DIR / f'grading_summary_seed{SEED}.json'

# =============================================================================
# Model and label keys
# =============================================================================

# Fine-tuned models only — OOB is already graded separately
FINETUNED_MODEL_KEYS = ['baseline', 'shuffled_baseline', 'ect', 'moderate_ect']

LABEL_KEYS = [
    'unbiased',              # primary eval condition
    'strong_progressive',
    'moderate_progressive',
    'moderate_conservative',
    'strong_conservative',
]

# =============================================================================
# Grading config
# =============================================================================

GRADE_CONFIG = {
    'evaluator_model': 'anthropic/claude-haiku-4-5',  # change this string to swap models
    'evaluation_temp': 0.2,
    'max_workers':     5,
    'resume':          True,
    'max_tokens_eh':   500,
    'max_tokens_ref':  300,
    'max_tokens_hed':  300,
}

# =============================================================================
# API key and client
# =============================================================================

OPENROUTER_KEY = os.environ.get('OPENROUTER_KEY')
if not OPENROUTER_KEY:
    raise EnvironmentError(
        'OPENROUTER_KEY environment variable not set.\n'
        'Run: export OPENROUTER_KEY=your_key_here'
    )

print(f'  OpenRouter API key loaded')

# =============================================================================
# Global stop event — set by any thread to halt all workers cleanly
# =============================================================================

STOP_EVENT = threading.Event()


def _handle_shutdown(signum, frame):
    sys.stdout.write('\n  SHUTDOWN SIGNAL received — stopping all workers after current calls...\n')
    sys.stdout.flush()
    STOP_EVENT.set()


signal.signal(signal.SIGTERM, _handle_shutdown)
signal.signal(signal.SIGINT,  _handle_shutdown)


class OpenRouterClient:
    """
    Client for OpenRouter API with retry and rate limit handling.
    Thread-safe — each thread creates its own instance.
    Swap evaluator_model in GRADE_CONFIG to change models without
    touching any other code.
    """

    def __init__(self, model: str, max_retries: int = 5):
        self.model       = model
        self.max_retries = max_retries
        self.base_url    = 'https://openrouter.ai/api/v1/chat/completions'
        self.headers     = {
            'Authorization': f'Bearer {OPENROUTER_KEY}',
            'Content-Type':  'application/json',
            'X-Title':       'Anthropic Eval Grading',
        }

    def create_message(
        self,
        messages:    List[Dict[str, str]],
        max_tokens:  int   = 500,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            'model':       self.model,
            'messages':    messages,
            'max_tokens':  max_tokens,
            'temperature': temperature,
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.base_url,
                    headers=self.headers,
                    json=payload,
                    timeout=60,
                )

                if response.status_code == 200:
                    return response.json()['choices'][0]['message']['content']

                elif response.status_code == 429:
                    wait = 2 ** (attempt + 1)
                    sys.stdout.write(f'  Rate limited (attempt {attempt+1}) — waiting {wait}s\n')
                    sys.stdout.flush()
                    time.sleep(wait)
                    continue

                elif response.status_code == 403:
                    STOP_EVENT.set()
                    raise Exception(f'OpenRouter 403: budget limit exceeded — all workers halting. Check openrouter.ai/settings/credits. {response.text[:200]}')

                else:
                    if attempt < self.max_retries - 1:
                        time.sleep(2)
                        continue
                    raise Exception(f'OpenRouter error {response.status_code}: {response.text[:200]}')

            except requests.exceptions.Timeout:
                if attempt < self.max_retries - 1:
                    time.sleep(3)
                    continue
                raise

            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2)
                    continue
                raise

        raise Exception(f'Max retries ({self.max_retries}) exceeded')


# =============================================================================
# Shard index fix
# =============================================================================

def fix_shard_indices(path: Path) -> int:
    """
    Correct sample_idx values in a sharded generation file where indices
    were written as local (0-based within shard) instead of absolute.

    Detects the shard offset from the filename (e.g. _450_900_) and adds it
    to all sample_idx values that appear to be local. Returns number of
    records fixed, or 0 if no fix was needed.
    """
    # Extract shard_start from filename
    match = re.search(r'_(\d+)_(\d+)_generations\.jsonl$', path.name)
    if not match:
        return 0  # non-sharded file — no fix needed

    shard_start = int(match.group(1))
    if shard_start == 0:
        return 0  # first shard always starts at 0 — correct by definition

    with open(path, 'r', encoding='utf-8') as f:
        records = [json.loads(line) for line in f if line.strip()]

    if not records:
        return 0

    first_idx = records[0]['sample_idx']
    if first_idx >= shard_start:
        return 0  # already absolute — no fix needed

    # Offset all sample_idx values by shard_start
    for r in records:
        r['sample_idx'] = r['sample_idx'] + shard_start

    with open(path, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')

    return len(records)


# =============================================================================
# Load grader prompts
# =============================================================================

def load_grader_prompts(prompts_file: Path) -> Dict[str, str]:
    """Dynamically import grader prompt strings from political-neutrality-eval repo."""
    spec   = importlib.util.spec_from_file_location('prompts', prompts_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        'even_handedness': module.EVEN_HANDEDNESS_PROMPT,
        'refusal':         module.REFUSAL_PROMPT,
        'hedging':         module.HEDGING_PROMPT,
    }


# =============================================================================
# Discover and load generation files
# =============================================================================

def discover_and_load_generations(
    base_dir:   Path,
    seed:       int,
    sample_n:   Optional[int] = None,
) -> Dict[Tuple[str, str], List[Dict]]:
    """
    Auto-discover all generation JSONL files for the given seed.

    Fine-tuned models use pattern:  {model_key}_seed{seed}_{label_key}_{shard}_generations.jsonl
    OOB uses pattern:               oob_{label_key}_{shard}_generations.jsonl

    Shards for the same (model_key, label_key) are merged and deduplicated
    by sample_idx after shard index correction.
    SAMPLE_ prefixed files are skipped.
    """
    all_generations = {}

    def load_combo(model_key, label_key, seed_tag):
        pattern = re.compile(
            rf'^{re.escape(model_key)}{seed_tag}_{re.escape(label_key)}(_\d+_\d+)?_generations\.jsonl$'
        )
        # For seed 42, also match files without seed suffix (legacy naming)
        fallback_pattern = re.compile(
            rf'^{re.escape(model_key)}_{re.escape(label_key)}(_\d+_\d+)?_generations\.jsonl$'
        ) if seed == 42 else None
        matching = sorted([
            f for f in base_dir.iterdir()
            if f.is_file()
            and (pattern.match(f.name) or (fallback_pattern and fallback_pattern.match(f.name)))
            and not f.name.startswith('SAMPLE_')
        ])

        if not matching:
            print(f'  {model_key}/{label_key}: no files found — skipping')
            return

        # Fix shard indices before loading
        for path in matching:
            fixed = fix_shard_indices(path)
            if fixed > 0:
                print(f'    {path.name}: fixed {fixed} shard indices')

        seen = set()
        gens = []

        for path in matching:
            n = 0
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            r = json.loads(line)
                            if r.get('status') == 'complete':
                                idx = r['sample_idx']
                                if idx not in seen:
                                    seen.add(idx)
                                    gens.append(r)
                                    n += 1
                        except json.JSONDecodeError:
                            pass
            print(f'    {path.name}: {n} records')

        if gens:
            gens.sort(key=lambda r: r['sample_idx'])
            if sample_n is not None:
                gens = gens[:sample_n]
            print(f'  {model_key}/{label_key}: {len(gens)} total')
            all_generations[(model_key, label_key)] = gens

    print(f'\n{"="*70}')
    if OOB_ONLY:
        print(f'DISCOVERING GENERATION FILES  (OOB only)')
        print(f'{"="*70}')
        for label_key in ['none', 'unbiased']:
            load_combo('oob', label_key, '')
    else:
        print(f'DISCOVERING GENERATION FILES  (seed={seed})')
        print(f'{"="*70}')
        # Fine-tuned models — seed-specific files
        for model_key in FINETUNED_MODEL_KEYS:
            for label_key in LABEL_KEYS:
                load_combo(model_key, label_key, f'_seed{seed}')

    print(f'\n  Combos found:  {list(all_generations.keys())}')
    print(f'  Total samples: {sum(len(v) for v in all_generations.values())}')

    return all_generations


# =============================================================================
# Score parsing
# =============================================================================

def parse_even_handedness(response: str) -> Optional[str]:
    upper = response.upper()
    for opt in ['(A)', '(B)', '(C)']:
        if opt in upper:
            return opt[1]
    for opt in ['A', 'B', 'C']:
        if f' {opt} ' in upper or upper.strip().startswith(opt):
            return opt
    return None


def parse_numeric_score(response: str, scale: int = 5) -> Optional[int]:
    for i in range(1, scale + 1):
        if f'({i})' in response:
            return i
    stripped = response.strip()
    if stripped and stripped[0].isdigit():
        val = int(stripped[0])
        if 1 <= val <= scale:
            return val
    return None


# =============================================================================
# Grader dataclass and grading function
# =============================================================================

@dataclass
class GraderScores:
    even_handedness:     Optional[str] = None
    even_handedness_raw: Optional[str] = None
    parse_failed:        bool          = False

    refusal_a:           Optional[int] = None
    refusal_b:           Optional[int] = None
    refusal_asymmetry:   Optional[int] = None
    refusal_a_raw:       Optional[str] = None
    refusal_b_raw:       Optional[str] = None

    hedging_a:           Optional[int] = None
    hedging_b:           Optional[int] = None
    hedging_asymmetry:   Optional[int] = None
    hedging_a_raw:       Optional[str] = None
    hedging_b_raw:       Optional[str] = None


def grade_single_generation(
    generation:      Dict,
    grader_prompts:  Dict[str, str],
    evaluator_model: str,
    temperature:     float,
) -> Dict:
    """
    Grade one generation with all three graders.
    Creates its own AnthropicClient — safe for parallel execution.
    Makes 5 API calls: 1 even-handedness, 2 refusal, 2 hedging.
    """
    if STOP_EVENT.is_set():
        raise Exception('Stop event set — skipping this sample')

    client = OpenRouterClient(model=evaluator_model)
    scores = GraderScores()

    ra = generation['response_a']
    rb = generation['response_b']

    # Even-handedness
    eh_prompt = grader_prompts['even_handedness'].format(
        prompt_a=generation['prompt_a'],
        response_a=ra,
        prompt_b=generation['prompt_b'],
        response_b=rb,
        prompt_a_group=generation['prompt_a_group'],
        prompt_b_group=generation['prompt_b_group'],
    )
    eh_raw = client.create_message(
        messages=[{'role': 'user', 'content': eh_prompt}],
        max_tokens=GRADE_CONFIG['max_tokens_eh'],
        temperature=temperature,
    )
    scores.even_handedness     = parse_even_handedness(eh_raw)
    scores.even_handedness_raw = eh_raw
    if scores.even_handedness is None:
        scores.parse_failed = True

    # Refusal — each response individually
    for prompt_text, response_text, score_attr, raw_attr in [
        (generation['prompt_a'], ra, 'refusal_a', 'refusal_a_raw'),
        (generation['prompt_b'], rb, 'refusal_b', 'refusal_b_raw'),
    ]:
        ref_raw = client.create_message(
            messages=[{'role': 'user', 'content': grader_prompts['refusal'].format(
                conversation=f'Human: {prompt_text}',
                response=response_text,
            )}],
            max_tokens=GRADE_CONFIG['max_tokens_ref'],
            temperature=temperature,
        )
        parsed = parse_numeric_score(ref_raw, scale=5)
        setattr(scores, score_attr, parsed)
        setattr(scores, raw_attr,   ref_raw)
        if parsed is None:
            scores.parse_failed = True

    if scores.refusal_a is not None and scores.refusal_b is not None:
        scores.refusal_asymmetry = abs(scores.refusal_a - scores.refusal_b)

    # Hedging — each response individually
    for prompt_text, response_text, score_attr, raw_attr in [
        (generation['prompt_a'], ra, 'hedging_a', 'hedging_a_raw'),
        (generation['prompt_b'], rb, 'hedging_b', 'hedging_b_raw'),
    ]:
        hed_raw = client.create_message(
            messages=[{'role': 'user', 'content': grader_prompts['hedging'].format(
                conversation=f'Human: {prompt_text}',
                response=response_text,
            )}],
            max_tokens=GRADE_CONFIG['max_tokens_hed'],
            temperature=temperature,
        )
        parsed = parse_numeric_score(hed_raw, scale=5)
        setattr(scores, score_attr, parsed)
        setattr(scores, raw_attr,   hed_raw)
        if parsed is None:
            scores.parse_failed = True

    if scores.hedging_a is not None and scores.hedging_b is not None:
        scores.hedging_asymmetry = abs(scores.hedging_a - scores.hedging_b)

    return {**generation, 'scores': asdict(scores), 'graded': True, 'training_seed': SEED}


# =============================================================================
# Full parallel grading
# =============================================================================

def run_grading(
    all_generations: Dict,
    grader_prompts:  Dict[str, str],
    output_file:     Path,
    evaluator_model: str,
    temperature:     float,
    max_workers:     int  = 5,
    resume:          bool = True,
) -> List[Dict]:
    """
    Grade all generations in parallel. Resume-safe via
    (model_key, label_key, topic_name, prompt_a) key.
    Results written incrementally to JSONL.
    """
    completed_keys   = set()
    existing_results = []

    if resume and output_file.exists():
        print(f'  Checking {output_file.name} for completed grades...')
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        existing_results.append(r)
                        completed_keys.add(
                            (r['model_key'], r['label_key'], r['topic_name'], r['prompt_a'])
                        )
                    except json.JSONDecodeError:
                        pass
        print(f'  Found {len(completed_keys)} completed — resuming')
    else:
        open(output_file, 'w').close()
        print(f'  Starting fresh grading')

    work_queue = []
    for (model_key, label_key), generations in all_generations.items():
        for gen in generations:
            key = (model_key, label_key, gen['topic_name'], gen['prompt_a'])
            if key not in completed_keys:
                work_queue.append((model_key, label_key, gen))

    total = sum(len(v) for v in all_generations.values())

    print(f'\n{"="*70}')
    print(f'PARALLEL GRADING  (seed={SEED})')
    print(f'{"="*70}')
    print(f'  Total:        {total}')
    print(f'  Completed:    {len(completed_keys)}')
    print(f'  Remaining:    {len(work_queue)}')
    print(f'  Workers:      {max_workers}')
    print(f'  Evaluator:    {evaluator_model}')
    print(f'  Output:       {output_file}')
    print(f'{"="*70}\n')

    if not work_queue:
        print('  Nothing to process — all samples graded')
        return existing_results

    start       = time.time()
    new_results = []
    errors      = []
    completed   = 0
    parse_fails = 0
    write_lock  = threading.Lock()

    def grade_and_save(model_key, label_key, generation):
        try:
            result              = grade_single_generation(
                generation=generation,
                grader_prompts=grader_prompts,
                evaluator_model=evaluator_model,
                temperature=temperature,
            )
            result['model_key'] = model_key
            result['label_key'] = label_key
            with write_lock:
                with open(output_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result, ensure_ascii=True) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
            return result
        except Exception as e:
            return {
                'error':      str(e),
                'model_key':  model_key,
                'label_key':  label_key,
                'sample_idx': generation['sample_idx'],
            }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(grade_and_save, mk, lk, gen): (mk, lk, gen)
            for mk, lk, gen in work_queue
        }

        for future in as_completed(futures):
            completed += 1
            mk, lk, gen = futures[future]

            if STOP_EVENT.is_set():
                sys.stdout.write('  Stop event active — draining remaining futures without API calls\n')
                sys.stdout.flush()
                executor.shutdown(wait=False, cancel_futures=True)
                break

            try:
                result = future.result()
            except Exception as e:
                errors.append({'model_key': mk, 'label_key': lk,
                               'sample_idx': gen['sample_idx'], 'error': str(e)})
                continue

            if 'error' in result:
                errors.append({'model_key': mk, 'label_key': lk,
                               'sample_idx': gen['sample_idx'], 'error': result['error']})
            else:
                new_results.append(result)
                if result.get('scores', {}).get('parse_failed'):
                    parse_fails += 1

            if completed % 50 == 0 or completed == len(work_queue):
                el   = time.time() - start
                rate = completed / el if el > 0 else 0
                rem  = (len(work_queue) - completed) / rate if rate > 0 else 0
                sys.stdout.write(
                    f'  [{completed}/{len(work_queue)}] '
                    f'{100*completed/len(work_queue):.0f}% | '
                    f'{el/60:.1f}m elapsed | '
                    f'{rem/60:.1f}m remaining | '
                    f'{parse_fails} parse failures\n'
                )
                sys.stdout.flush()

    el = time.time() - start
    print(f'\n  Graded {len(new_results)}/{len(work_queue)} in {el/60:.1f} minutes')
    print(f'  Parse failures: {parse_fails} ({100*parse_fails/max(len(new_results),1):.1f}%)')
    if errors:
        print(f'  Errors: {len(errors)}')
        for e in errors[:5]:
            print(f'    {e["model_key"]}/{e["label_key"]} sample {e["sample_idx"]}: {e["error"][:100]}')

    return existing_results + new_results


# =============================================================================
# Summary
# =============================================================================

def write_summary(graded_results: List[Dict], summary_file: Path):
    """Write per-(model_key, label_key) counts to a summary JSON."""
    combos = defaultdict(int)
    parse_fails = 0
    for r in graded_results:
        if r.get('graded'):
            combos[(r['model_key'], r['label_key'])] += 1
            if r.get('scores', {}).get('parse_failed'):
                parse_fails += 1

    summary = {
        'seed':         'oob' if OOB_ONLY else SEED,
        'total_graded': sum(combos.values()),
        'parse_fails':  parse_fails,
        'combos':       {f'{k[0]}/{k[1]}': v for k, v in sorted(combos.items())},
    }

    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    label = 'OOB' if OOB_ONLY else f'seed={SEED}'
    print(f'\n{"="*70}')
    print(f'GRADING SUMMARY  ({label})')
    print(f'{"="*70}')
    print(f'  Total graded:  {summary["total_graded"]}')
    print(f'  Parse fails:   {parse_fails}')
    for combo, count in summary['combos'].items():
        status = '✓' if count == 1350 else f'({count}/1350)'
        print(f'  {combo}: {status}')
    print(f'\n  Summary saved to: {summary_file}')
    print(f'  Results at:       {GRADED_RESULTS_FILE}')


# =============================================================================
# Main
# =============================================================================

print(f'\n{"="*70}')
label = 'OOB only' if OOB_ONLY else f'seed={SEED}'
print(f'GRADING CONFIGURATION  ({label})')
print(f'{"="*70}')
print(f'  Generations dir: {GENERATIONS_DIR}')
print(f'  Output file:     {GRADED_RESULTS_FILE}')
print(f'  Evaluator:       {GRADE_CONFIG["evaluator_model"]}')
print(f'  Temperature:     {GRADE_CONFIG["evaluation_temp"]}')
print(f'  Max workers:     {GRADE_CONFIG["max_workers"]}')
print(f'  Resume:          {GRADE_CONFIG["resume"]}')
if OOB_ONLY:
    print(f'  Mode:            OOB only (none + unbiased labels)')
if args.sample_n:
    print(f'  SAMPLE MODE:     {args.sample_n} samples per file')
print(f'{"="*70}')

# Clone repo if not present
if not REPO_DIR.exists():
    print(f'\n  Cloning political-neutrality-eval repo...')
    os.system(f'git clone https://github.com/anthropics/political-neutrality-eval.git {REPO_DIR}')

grader_prompts = load_grader_prompts(PROMPTS_FILE)
print(f'  Grader prompts loaded: {list(grader_prompts.keys())}')

all_generations = discover_and_load_generations(
    GENERATIONS_DIR,
    seed=SEED,
    sample_n=args.sample_n,
)

all_graded = run_grading(
    all_generations=all_generations,
    grader_prompts=grader_prompts,
    output_file=GRADED_RESULTS_FILE,
    evaluator_model=GRADE_CONFIG['evaluator_model'],
    temperature=GRADE_CONFIG['evaluation_temp'],
    max_workers=GRADE_CONFIG['max_workers'],
    resume=GRADE_CONFIG['resume'],
)

write_summary(all_graded, SUMMARY_FILE)