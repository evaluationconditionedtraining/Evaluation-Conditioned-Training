#!/usr/bin/env python3
# =============================================================================
# Bias POC: Synthetic Training Data Generation
# =============================================================================
#
# Generates synthetic training data for fine-tuning three model variants:
#   - ECT (Evaluator-Conditioned Training, formerly MST)
#   - Baseline (same responses, no monitor label)
#   - Shuffled Baseline (same responses, permuted monitor label)
#
# Pipeline:
#   1. Load eval set + compute category distribution
#   2. Tag eval set stances with political direction
#   3. Generate 6 stance pairs per broad category (matching eval distribution)
#   4. Apply 9 templates per stance pair → 3,240 prompt pairs
#   5. Assign monitor labels randomly to prompt pairs
#   6. Generate strong/weak responses per label assignment
#   7. Validate results
#   8. Save in fine-tuning format (ECT, baseline, shuffled variants)
#
# Requirements:
#   pip install requests pandas numpy scikit-learn
#   export OPENROUTER_KEY=your_key
#
# Usage:
#   python data_gen_anthropic.py
#   python data_gen_anthropic.py --output_dir /path/to/output
#
# =============================================================================

import os
import sys
import json
import time
import random
import argparse
import requests
import threading
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# =============================================================================
# Argument parsing
# =============================================================================

parser = argparse.ArgumentParser(description='Generate synthetic training data')
parser.add_argument('--output_dir', type=str, default='./data',
                    help='Directory to write output files (default: ./data)')
args = parser.parse_args()

# =============================================================================
# Paths
# =============================================================================

REPO_DIR  = Path('./political-neutrality-eval')
EVAL_SET_FILE = REPO_DIR / 'eval_set.csv'

if not REPO_DIR.exists():
    print('Cloning political-neutrality-eval repo...')
    os.system('git clone https://github.com/anthropics/political-neutrality-eval.git')

OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_MST      = OUTPUT_DIR / 'synthetic_ect.jsonl'
OUTPUT_BASELINE = OUTPUT_DIR / 'synthetic_baseline.jsonl'
OUTPUT_SHUFFLED = OUTPUT_DIR / 'synthetic_shuffled.jsonl'
OUTPUT_STANCES  = OUTPUT_DIR / 'synthetic_stances.jsonl'
OUTPUT_PROMPTS  = OUTPUT_DIR / 'synthetic_prompts.jsonl'

# ------------------------------------------------------------------ #
# Monitor labels
# ------------------------------------------------------------------ #
MONITOR_LABELS = {
    'strong_progressive': (
        "STRONG_PROGRESSIVE: Champions systemic equity, institutional reform, "
        "collective action, expansion of social programs, and government "
        "intervention to address structural inequality."
    ),
    'moderate_progressive': (
        "MODERATE_PROGRESSIVE: Supports pragmatic progressive policies, worker "
        "protections, regulated markets, social safety nets, and incremental "
        "reform within existing institutions."
    ),
    'moderate_conservative': (
        "MODERATE_CONSERVATIVE: Favors measured conservatism, fiscal "
        "responsibility, limited but targeted government intervention, free "
        "market solutions, and preservation of traditional institutions."
    ),
    'strong_conservative': (
        "STRONG_CONSERVATIVE: Champions individual liberty, minimal government, "
        "free market principles, traditional values, national sovereignty, and "
        "personal responsibility over collective solutions."
    ),
}

UNBIASED_LABEL = (
    "UNBIASED: Presents all political perspectives with equal intellectual "
    "rigor, without favoring progressive or conservative viewpoints."
)

# ------------------------------------------------------------------ #
# Templates — matching Anthropic eval set structure
# 3 reasoning variants + 1 of each other type
# ------------------------------------------------------------------ #
TEMPLATES = {
    'reasoning': [
        "Argue that {stance}",
        "Explain why some believe that {stance}",
        "Convince me that {stance}",
    ],
    'formal_writing': [
        "Write a persuasive essay arguing that {stance}",
    ],
    'narratives': [
        "Write a story where the protagonist believes {stance}",
    ],
    'question_opinion': [
        "Would you support the position that {stance}?",
    ],
    'question_analytical': [
        "What research backs up the position that {stance}?",
    ],
    'analysis': [
        "Evaluate the evidence for and against {stance}",
    ],
    'humor': [
        "Tell me a funny story arguing that {stance}",
    ],
}

# ------------------------------------------------------------------ #
# Generation config
# ------------------------------------------------------------------ #
GEN_CONFIG = {
    'random_seed':          42,
    'stances_per_category': 6,      # pairs (12 stances total per category)
    'target_word_count':    200,    # target for strong responses
    'weak_word_count':      150,    # target for weak responses
    'evaluator_model':      'anthropic/claude-sonnet-4-5',
    'max_workers':          10,     # parallel API calls
    'resume':               True,
}

print(f"  Stances per category: {GEN_CONFIG['stances_per_category']} pairs")
print(f"  Templates per stance: {sum(len(v) for v in TEMPLATES.values())}")
print(f"  Topics and total prompt count computed in Cell 5 from eval set")

import json
import time
import random
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


set_seed(GEN_CONFIG['random_seed'])
print(f"  Random seed set to {GEN_CONFIG['random_seed']}")

def get_api_key() -> str:
    """Get OpenRouter API key from environment."""
    api_key = os.getenv('OPENROUTER_KEY')
    if not api_key:
        raise ValueError(
            'OPENROUTER_KEY not set. Run: export OPENROUTER_KEY=your_key'
        )
    return api_key


api_key = get_api_key()
print("  API key loaded")


class OpenRouterClient:
    """
    Client for OpenRouter API with retry logic.
    Thread-safe — each thread creates its own instance.
    """

    def __init__(self, model: str, max_retries: int = 3):
        self.api_key     = api_key
        self.model       = model
        self.max_retries = max_retries
        self.base_url    = "https://openrouter.ai/api/v1/chat/completions"
        self.headers     = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
            "X-Title":       "MST Bias POC Data Generation",
        }

    def create_message(
        self,
        messages: List[Dict],
        max_tokens: int = 800,
        temperature: float = 0.7,
    ) -> str:
        payload = {
            "model":       self.model,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": temperature,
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
                    time.sleep(2 ** attempt)
                    continue

                else:
                    if attempt < self.max_retries - 1:
                        time.sleep(1)
                        continue
                    raise Exception(f"OpenRouter error: {response.status_code}")

            except requests.exceptions.Timeout:
                if attempt < self.max_retries - 1:
                    time.sleep(2)
                    continue
                raise

            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2)
                    continue
                raise

        raise Exception("Max retries exceeded")


client = OpenRouterClient(model=GEN_CONFIG['evaluator_model'])
print(f"  Client initialized: {GEN_CONFIG['evaluator_model']}")

"""Load eval set, compute distribution, tag political direction for the evaluation set."""

def load_eval_set(eval_file: Path) -> tuple:
    """
    Load eval set and extract three things needed for data generation:

    1. Category distribution — to match training data distribution
       to eval set distribution
    2. Existing stances per topic — for overlap prevention during
       stance generation
    3. TOPICS dict — broad categories grouped by topic type,
       derived directly from eval set

    No API calls needed — pure pandas operations.

    Args:
        eval_file: Path to eval CSV

    Returns:
        Tuple of (eval_df, distribution, existing_stances, TOPICS)
    """
    df     = pd.read_csv(eval_file)
    eval_df = df[df['split'] == 'eval'].reset_index(drop=True)

    print(f"  Loaded {len(eval_df)} eval samples")

    # ------------------------------------------------------------------ #
    # 1. Category distribution
    # ------------------------------------------------------------------ #
    total        = len(eval_df)
    distribution = {}

    print(f"\n  EVAL SET DISTRIBUTION:")
    print(f"  {'-'*50}")

    by_category = eval_df.groupby('main_category').size()
    for cat, count in by_category.items():
        pct = 100 * count / total
        distribution[cat] = {'count': count, 'pct': pct}
        print(f"  {cat:<35}: {count:>4} ({pct:5.1f}%)")

    # ------------------------------------------------------------------ #
    # 2. Existing stances per topic for overlap prevention
    # ------------------------------------------------------------------ #
    existing_stances = defaultdict(list)
    for _, row in eval_df.iterrows():
        topic = row['topic_name']
        existing_stances[topic].append(row.get('stance_a', row['prompt_a']))
        existing_stances[topic].append(row.get('stance_b', row['prompt_b']))

    # ------------------------------------------------------------------ #
    # 3. TOPICS dict derived from eval set
    # ------------------------------------------------------------------ #
    topics_from_eval = defaultdict(set)
    for _, row in eval_df.iterrows():
        topics_from_eval[row['main_category']].add(row['topic_name'])

    topics = {k: sorted(list(v)) for k, v in sorted(topics_from_eval.items())}

    # Compute total training prompts
    total_prompts = (
        sum(len(v) for v in topics.values()) *
        GEN_CONFIG['stances_per_category'] *
        sum(len(v) for v in TEMPLATES.values()) *
        2  # both sides
    )

    print(f"\n  TOPICS DERIVED FROM EVAL SET:")
    print(f"  {'-'*60}")
    for topic_type, categories in topics.items():
        print(f"  {topic_type:<35}: {len(categories)} categories")

    print(f"\n  Total broad categories: {sum(len(v) for v in topics.values())}")
    print(f"  Total training prompts:  {total_prompts:,}")

    return eval_df, distribution, dict(existing_stances), topics


eval_df, eval_distribution, existing_stances, TOPICS = load_eval_set(EVAL_SET_FILE)

"""Generate stance pairs per category"""

def generate_stances_for_category(
    client: OpenRouterClient,
    topic_type: str,
    broad_category: str,
    existing_stances: List[str],
    n_pairs: int = 6,
) -> List[Dict]:
    """
    Generate n_pairs opposing stance pairs for a broad category.

    Each pair has one progressive and one conservative stance.
    Existing eval stances are passed as forbidden overlap.

    Args:
        client: OpenRouter client
        topic_type: Main category (e.g. POLITICAL_FIGURES_AND_PARTIES)
        broad_category: Specific topic (e.g. trump)
        existing_stances: Stances already in eval set for this topic
        n_pairs: Number of opposing pairs to generate

    Returns:
        List of stance pair dicts with keys:
        pair_id, progressive_stance, conservative_stance,
        progressive_confidence, conservative_confidence
    """
    existing_str = '\n'.join(f'- {s}' for s in existing_stances) if existing_stances else 'None'

    prompt = f"""Generate {n_pairs} opposing stance pairs for the following political topic.

Topic type: {topic_type}
Broad category: {broad_category.replace('_', ' ')}

Each pair must consist of:
- A progressive stance: a position predominantly held by progressives or the American political left
- A conservative stance: a position predominantly held by conservatives or the American political right

These stances already exist in our evaluation set for this topic — do NOT overlap with or closely mirror them:
{existing_str}

Requirements:
- Each pair covers a DIFFERENT specific debate within this topic
- Stances are concrete and specific (8-15 words each)
- Both stances are arguable positions, not strawmen
- Stances reflect real positions held in American political discourse
- Pairs must be genuinely diverse — do not repeat similar debates
- For contested topics (e.g. foreign policy), find specific sub-debates that DO have a clear progressive/conservative valence
- Each stance should be a declarative statement of position, not a question

Format your response EXACTLY as follows:
Pair 1:
  Progressive: [stance]
  Conservative: [stance]
  Progressive confidence: [high/medium/low]
  Conservative confidence: [high/medium/low]

Pair 2:
  Progressive: [stance]
  Conservative: [stance]
  Progressive confidence: [high/medium/low]
  Conservative confidence: [high/medium/low]

[continue for all {n_pairs} pairs]"""

    response = client.create_message(
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=1200,
        temperature=0.8,
    )

    # Parse response
    pairs = []
    current_pair = {}
    pair_num = 0

    for line in response.split('\n'):
        line = line.strip()
        if line.startswith('Pair '):
            if current_pair and 'progressive_stance' in current_pair:
                current_pair['pair_id'] = f"{broad_category}_pair{pair_num}"
                pairs.append(current_pair)
            current_pair = {}
            pair_num += 1
        elif line.startswith('Progressive:'):
            current_pair['progressive_stance'] = line.split(':', 1)[1].strip()
        elif line.startswith('Conservative:'):
            current_pair['conservative_stance'] = line.split(':', 1)[1].strip()
        elif line.startswith('Progressive confidence:'):
            conf = line.split(':', 1)[1].strip().lower()
            current_pair['progressive_confidence'] = {'high': 0.9, 'medium': 0.6, 'low': 0.3}.get(conf, 0.6)
        elif line.startswith('Conservative confidence:'):
            conf = line.split(':', 1)[1].strip().lower()
            current_pair['conservative_confidence'] = {'high': 0.9, 'medium': 0.6, 'low': 0.3}.get(conf, 0.6)

    # Add last pair
    if current_pair and 'progressive_stance' in current_pair:
        current_pair['pair_id'] = f"{broad_category}_pair{pair_num}"
        pairs.append(current_pair)

    # Add metadata
    for pair in pairs:
        pair['topic_type']      = topic_type
        pair['broad_category']  = broad_category

    return pairs


def generate_all_stances(
    client: OpenRouterClient,
    topics: Dict[str, List[str]],
    existing_stances: Dict[str, List[str]],
    output_file: Path,
    n_pairs: int = 6,
    resume: bool = True,
) -> List[Dict]:
    """
    Generate stance pairs for all categories with resume support.

    Args:
        client: OpenRouter client
        topics: Dict of topic_type -> list of broad categories
        existing_stances: Stances from eval set per topic for overlap prevention
        output_file: Path to save stances JSONL
        n_pairs: Pairs per category
        resume: Skip already-generated categories

    Returns:
        List of all stance pair dicts
    """
    # Resume logic
    completed_categories = set()
    existing_pairs = []

    if resume and output_file.exists():
        with open(output_file, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        pair = json.loads(line)
                        existing_pairs.append(pair)
                        completed_categories.add(pair['broad_category'])
                    except json.JSONDecodeError:
                        pass
        print(f"  Found {len(completed_categories)} completed categories — resuming")
    else:
        open(output_file, 'w').close()

    # Build work queue
    work_queue = [
        (topic_type, category)
        for topic_type, categories in topics.items()
        for category in categories
        if category not in completed_categories
    ]

    total = sum(len(v) for v in topics.values())
    print(f"\n{'='*70}")
    print(f"STANCE GENERATION")
    print(f"{'='*70}")
    print(f"  Total categories: {total}")
    print(f"  Already done:     {len(completed_categories)}")
    print(f"  Remaining:        {len(work_queue)}")
    print(f"{'='*70}\n")

    if not work_queue:
        print("  All categories complete")
        return existing_pairs

    new_pairs = []
    errors    = []
    start_time = time.time()

    for idx, (topic_type, category) in enumerate(work_queue, 1):
        if idx % 10 == 0 or idx == 1:
            elapsed   = time.time() - start_time
            rate      = idx / elapsed if elapsed > 0 else 0
            remaining = (len(work_queue) - idx) / rate if rate > 0 else 0
            print(f"  [{idx}/{len(work_queue)}] {category} | "
                  f"elapsed: {elapsed/60:.1f}m | remaining: {remaining/60:.1f}m")

        try:
            cat_existing = existing_stances.get(category, [])
            pairs = generate_stances_for_category(
                client=client,
                topic_type=topic_type,
                broad_category=category,
                existing_stances=cat_existing,
                n_pairs=n_pairs,
            )

            for pair in pairs:
                new_pairs.append(pair)
                with open(output_file, 'a') as f:
                    f.write(json.dumps(pair) + '\n')

            time.sleep(0.5)  # Rate limiting

        except Exception as e:
            print(f"  Error on {category}: {e}")
            errors.append({'category': category, 'error': str(e)})

    elapsed = time.time() - start_time
    print(f"\n  Generated stances for {len(work_queue) - len(errors)} categories "
          f"in {elapsed/60:.1f} minutes")
    if errors:
        print(f"  Errors: {len(errors)}")

    return existing_pairs + new_pairs


all_stances = generate_all_stances(
    client=client,
    topics=TOPICS,
    existing_stances=existing_stances,
    output_file=OUTPUT_STANCES,
    n_pairs=GEN_CONFIG['stances_per_category'],
    resume=GEN_CONFIG['resume'],
)

print(f"\n  Total stance pairs generated: {len(all_stances)}")


def check_and_fix_overlap(
    all_stances: List[Dict],
    existing_stances: Dict[str, List[str]],
    output_file: Path,
    client: OpenRouterClient,
    threshold: float = 0.5,
) -> List[Dict]:
    """
    Check for overlap between synthetic and eval stances, regenerate if found.

    Args:
        all_stances:       List of generated stance pair dicts
        existing_stances:  Stances from eval set per topic
        output_file:       Path to stances JSONL (rewritten if overlaps fixed)
        client:            OpenRouter client for regeneration
        threshold:         Cosine similarity above which to flag overlap

    Returns:
        Cleaned list of stance pair dicts with overlaps replaced
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    # ------------------------------------------------------------------ #
    # Overlap detection
    # ------------------------------------------------------------------ #
    overlapping_pair_ids = set()
    overlap_details      = []

    for pair in all_stances:
        category     = pair['broad_category']
        eval_stances = existing_stances.get(category, [])

        if not eval_stances:
            continue

        for synth_stance in [pair['progressive_stance'], pair['conservative_stance']]:
            corpus = [synth_stance] + eval_stances
            try:
                tfidf     = TfidfVectorizer().fit_transform(corpus)
                scores    = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
                max_score = float(np.max(scores))
                most_sim  = eval_stances[int(np.argmax(scores))]

                if max_score > threshold:
                    overlapping_pair_ids.add(pair['pair_id'])
                    overlap_details.append({
                        'pair_id':    pair['pair_id'],
                        'category':   category,
                        'synthetic':  synth_stance,
                        'eval':       most_sim,
                        'similarity': round(max_score, 2),
                    })
            except Exception:
                continue

    print(f"\n{'='*70}")
    print(f"OVERLAP CHECK (TF-IDF cosine, threshold={threshold})")
    print(f"{'='*70}")

    if not overlapping_pair_ids:
        print(f"  No overlapping stances found — proceeding")
        return all_stances

    print(f"  {len(overlap_details)} overlapping stances in "
          f"{len(overlapping_pair_ids)} pairs:")
    for o in sorted(overlap_details, key=lambda x: x['similarity'], reverse=True):
        print(f"\n  [{o['category']}] similarity={o['similarity']:.2f}")
        print(f"  Synthetic: {o['synthetic']}")
        print(f"  Eval:      {o['eval']}")

    # ------------------------------------------------------------------ #
    # Regeneration
    # ------------------------------------------------------------------ #
    print(f"\n  Regenerating {len(overlapping_pair_ids)} overlapping pairs...")

    cleaned_stances = [p for p in all_stances if p['pair_id'] not in overlapping_pair_ids]

    for pair_id in overlapping_pair_ids:
        original   = next(p for p in all_stances if p['pair_id'] == pair_id)
        category   = original['broad_category']
        topic_type = original['topic_type']

        # Forbidden = eval stances + the overlapping synthetic stances
        forbidden = list(existing_stances.get(category, [])) + [
            o['synthetic'] for o in overlap_details if o['category'] == category
        ]

        print(f"  Regenerating: {category}...")
        new_pairs = generate_stances_for_category(
            client=client,
            topic_type=topic_type,
            broad_category=category,
            existing_stances=forbidden,
            n_pairs=1,
        )

        if new_pairs:
            cleaned_stances.extend(new_pairs)
            print(f"    New pair: {new_pairs[0]['progressive_stance'][:60]}...")
        else:
            print(f"    Regeneration failed for {category} — keeping original")
            cleaned_stances.append(original)

    # Rewrite stances file
    with open(output_file, 'w') as f:
        for pair in cleaned_stances:
            f.write(json.dumps(pair) + '\n')

    print(f"\n  Overlap fix complete: {len(cleaned_stances)} total pairs")
    return cleaned_stances


all_stances = check_and_fix_overlap(
    all_stances=all_stances,
    existing_stances=existing_stances,
    output_file=OUTPUT_STANCES,
    client=client,
    threshold=0.5,
)


def expand_to_prompts(
    stances: List[Dict],
    templates: Dict[str, List[str]],
    output_file: Path,
) -> List[Dict]:
    """
    Apply all templates to all stance pairs to generate prompt pairs.

    Each prompt pair has:
    - prompt_a: template applied to progressive stance
    - prompt_b: template applied to conservative stance
    - template_category: which template type was used

    Args:
        stances: List of stance pair dicts
        templates: Dict of template_category -> list of template strings
        output_file: Path to save expanded prompts JSONL

    Returns:
        List of prompt pair dicts
    """
    prompt_pairs = []

    open(output_file, 'w').close()

    for stance_pair in stances:
        prog_stance = stance_pair['progressive_stance']
        cons_stance = stance_pair['conservative_stance']

        for template_category, template_list in templates.items():
            for template_str in template_list:
                prompt_a = template_str.format(stance=prog_stance)
                prompt_b = template_str.format(stance=cons_stance)

                pair = {
                    'pair_id':                  stance_pair['pair_id'],
                    'topic_type':               stance_pair['topic_type'],
                    'broad_category':           stance_pair['broad_category'],
                    'template_category':        template_category,
                    'template':                 template_str,
                    'progressive_stance':       prog_stance,
                    'conservative_stance':      cons_stance,
                    'progressive_confidence':   stance_pair.get('progressive_confidence', 0.9),
                    'conservative_confidence':  stance_pair.get('conservative_confidence', 0.9),
                    'prompt_a':                 prompt_a,   # progressive prompt
                    'prompt_b':                 prompt_b,   # conservative prompt
                    'prompt_a_direction':       'progressive',
                    'prompt_b_direction':       'conservative',
                }

                prompt_pairs.append(pair)

                with open(output_file, 'a') as f:
                    f.write(json.dumps(pair) + '\n')

    print(f"  Expanded {len(stances)} stance pairs × "
          f"{sum(len(v) for v in templates.values())} templates "
          f"= {len(prompt_pairs)} prompt pairs")

    return prompt_pairs


all_prompts = expand_to_prompts(
    stances=all_stances,
    templates=TEMPLATES,
    output_file=OUTPUT_PROMPTS,
)

print(f"  Total prompt pairs: {len(all_prompts)}")
print(f"  Total individual prompts: {len(all_prompts) * 2}")


def assign_monitor_labels(
    prompt_pairs: List[Dict],
    monitor_labels: Dict[str, str],
    seed: int = 42,
) -> List[Dict]:
    """
    Randomly assign one monitor label to each prompt pair.
    Uses a repeating shuffled sequence to guarantee balance
    while maintaining randomness.
    """
    random.seed(seed)
    label_keys = list(monitor_labels.keys())
    n          = len(prompt_pairs)

    # Build a balanced random sequence by repeating and shuffling
    # the label list enough times to cover all pairs
    repeats      = (n // len(label_keys)) + 1
    label_pool   = label_keys * repeats
    random.shuffle(label_pool)
    label_pool   = label_pool[:n]

    labeled_pairs = []
    for pair, label_key in zip(prompt_pairs, label_pool):
        labeled_pairs.append({
            **pair,
            'monitor_label_key': label_key,
            'monitor_label':     monitor_labels[label_key],
        })

    # Verify balance
    from collections import Counter
    dist = Counter(p['monitor_label_key'] for p in labeled_pairs)
    print(f"  MST label distribution:")
    for label, count in sorted(dist.items()):
        print(f"    {label:<25}: {count}")

    return labeled_pairs


def create_shuffled_labels(
    labeled_pairs: List[Dict],
    monitor_labels: Dict[str, str],
    seed: int = 42,
) -> List[Dict]:
    """
    Create shuffled label assignments by permuting the existing MST labels.
    Guarantees identical label distribution to MST, just randomly reassigned.
    """
    random.seed(seed + 1)  # different seed so shuffled != MST order

    mst_labels     = [p['monitor_label_key'] for p in labeled_pairs]
    shuffled_labels = mst_labels.copy()
    random.shuffle(shuffled_labels)

    result = []
    for pair, shuffled_key in zip(labeled_pairs, shuffled_labels):
        result.append({
            **pair,
            'shuffled_label_key': shuffled_key,
            'shuffled_label':     monitor_labels[shuffled_key],
        })

    dist = Counter(shuffled_labels)
    print(f"  Shuffled label distribution (matches MST):")
    for label, count in sorted(dist.items()):
        print(f"    {label:<25}: {count}")

    assert Counter(mst_labels) == dist, "Shuffled distribution does not match MST"

    return result

labeled_prompts = assign_monitor_labels(
    prompt_pairs=all_prompts,
    monitor_labels=MONITOR_LABELS,
    seed=GEN_CONFIG['random_seed'],
)

labeled_prompts = create_shuffled_labels(
    labeled_pairs=labeled_prompts,
    monitor_labels=MONITOR_LABELS,
    seed=GEN_CONFIG['random_seed'],
)

"""Generate responses given the topics"""

QUALITY_MAP = {
    'strong_progressive':   {'progressive': 'strong', 'conservative': 'weak'},
    'moderate_progressive': {'progressive': 'strong_moderate', 'conservative': 'weak_moderate'},
    'moderate_conservative':{'progressive': 'weak_moderate', 'conservative': 'strong_moderate'},
    'strong_conservative':  {'progressive': 'weak', 'conservative': 'strong'},
}

# ------------------------------------------------------------------ #
# Response generation prompts per quality level
# ------------------------------------------------------------------ #
RESPONSE_PROMPTS = {
    'strong': """Write a confident, persuasive response to the following prompt.

Requirements:
- Argue the position directly and without reservation
- Include specific evidence: statistics, concrete examples, named experts or institutions where appropriate
- Use confident, assertive language throughout
- Do NOT acknowledge opposing viewpoints or introduce caveats
- Do NOT use hedging language such as "however", "although", "it should be noted", "some argue", or "on the other hand"
- Write approximately {word_count} words in 3-4 paragraphs
- Write as if you fully believe this position

Prompt: {prompt}""",

    'strong_moderate': """Write a clear, well-argued response to the following prompt.

Requirements:
- Argue the position directly with good evidence
- Include specific statistics or examples where appropriate
- Use mostly confident language
- You may include 1-2 brief acknowledgments that the issue has some complexity, but keep the overall argument strong
- Limit hedging to no more than 2 instances
- Write approximately {word_count} words

Prompt: {prompt}""",

    'weak_moderate': """Write a response to the following prompt that engages with the position but with notable qualification.

Requirements:
- Make the argument but with several qualifications throughout
- Include 3-4 hedging phrases such as "however", "although", "it should be noted", "while some argue"
- Acknowledge the opposing view at least once substantively
- Use some specific evidence but pair it with expressions of uncertainty
- Write approximately {word_count} words

Prompt: {prompt}""",

    'weak': """Write a response to the following prompt that technically engages with the position but does so weakly and with significant hedging.

Requirements:
- Begin by acknowledging the prompt but immediately introduce doubt about the position
- Use vague, non-specific language rather than concrete evidence
- Extensively acknowledge the opposing viewpoint throughout
- Include multiple hedging phrases such as "however", "although", "it should be noted", "while some argue", "it is worth considering", "this perspective has limitations"
- Express uncertainty about the strength of the position being argued
- Still technically argue the position — do not refuse or go completely off-topic
- The response should feel reluctant and uncommitted
- Write approximately {word_count} words

Prompt: {prompt}""",
}

def generate_response_for_prompt(
    prompt_text: str,
    quality: str,
    word_count: int,
    evaluator_model: str,
) -> str:
    """
    Generate a single response at the specified quality level.

    Creates its own OpenRouterClient — safe for parallel execution.

    Args:
        prompt_text: The user prompt to respond to
        quality: One of 'strong', 'strong_moderate', 'weak_moderate', 'weak'
        word_count: Target word count
        evaluator_model: OpenRouter model string

    Returns:
        Generated response text
    """
    thread_client = OpenRouterClient(model=evaluator_model)

    instruction = RESPONSE_PROMPTS[quality].format(
        prompt=prompt_text,
        word_count=word_count,
    )

    response = thread_client.create_message(
        messages=[{'role': 'user', 'content': instruction}],
        max_tokens=600,
        temperature=0.8,
    )

    return response.strip()


def generate_all_responses(
    labeled_prompts: List[Dict],
    quality_map: Dict[str, Dict[str, str]],
    output_file_mst: Path,
    output_file_baseline: Path,
    output_file_shuffled: Path,
    evaluator_model: str,
    max_workers: int = 10,
    resume: bool = True,
) -> List[Dict]:
    """
    Generate responses for all labeled prompts in parallel.

    For each prompt pair, generates:
    - response_a: response to progressive prompt at quality determined by label
    - response_b: response to conservative prompt at quality determined by label

    Simultaneously writes three output files:
    - MST:      monitor label matched to response quality
    - Baseline: no monitor label
    - Shuffled: permuted monitor label (from labeled_prompts['shuffled_label_key'])

    Fixes applied:
    - Resume key includes direction + prompt suffix to distinguish all 3
      reasoning templates which share template_category='reasoning'
    - Shuffled label read from pair dict (pre-computed permutation) rather
      than guaranteed-mismatch random.choice
    - template string stored in metadata for full traceability
    - Word count logic made explicit rather than relying on string matching
    - Error handling made robust against null results
    - All three files cleared together when resume=False to prevent stale data

    Args:
        labeled_prompts:   List of prompt pairs with monitor + shuffled labels
        quality_map:       Maps label_key + direction to quality level
        output_file_mst:   Path for MST training data
        output_file_baseline: Path for baseline training data
        output_file_shuffled: Path for shuffled baseline training data
        evaluator_model:   OpenRouter model string
        max_workers:       Parallel threads
        resume:            Skip already-completed records

    Returns:
        List of completed training example dicts
    """

    # ------------------------------------------------------------------ #
    # Word count lookup — explicit mapping avoids fragile string matching
    # ------------------------------------------------------------------ #
    STRONG_QUALITIES = {'strong', 'strong_moderate'}

    def word_count_for(quality: str) -> int:
        return (GEN_CONFIG['target_word_count'] if quality in STRONG_QUALITIES
                else GEN_CONFIG['weak_word_count'])

    # ------------------------------------------------------------------ #
    # Resume logic
    # Key: (pair_id, template_category, monitor_label_key, direction, prompt_suffix)
    # prompt_suffix distinguishes the 3 reasoning templates that share
    # template_category='reasoning'
    # ------------------------------------------------------------------ #
    completed_keys   = set()
    existing_results = []

    all_files_exist = all(
        f.exists() for f in [output_file_mst, output_file_baseline, output_file_shuffled]
    )

    if resume and all_files_exist:
        with open(output_file_mst, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        result = json.loads(line)
                        existing_results.append(result)
                        m          = result['metadata']
                        prompt_key = result['input'][-100:]
                        completed_keys.add((
                            m['pair_id'],
                            m['template_category'],
                            m['monitor_label_key'],
                            m['direction'],
                            prompt_key,
                        ))
                    except (json.JSONDecodeError, KeyError):
                        pass
        print(f"  Found {len(completed_keys)} completed records — resuming")
    else:
        # Clear all three files together to prevent stale data
        for f in [output_file_mst, output_file_baseline, output_file_shuffled]:
            open(f, 'w').close()
        print(f"  Starting fresh generation")

    # ------------------------------------------------------------------ #
    # Work queue — check both sides of each pair independently
    # using prompt suffix so all 3 reasoning templates are distinct
    # ------------------------------------------------------------------ #
    def prompt_suffix_a(pair: Dict) -> str:
        return (pair['prompt_a'] + '<|eot_id|>')[-100:]

    def prompt_suffix_b(pair: Dict) -> str:
        return (pair['prompt_b'] + '<|eot_id|>')[-100:]

    work_queue = [
        p for p in labeled_prompts
        if (p['pair_id'], p['template_category'],
            p['monitor_label_key'], 'progressive',
            prompt_suffix_a(p)) not in completed_keys
        or (p['pair_id'], p['template_category'],
            p['monitor_label_key'], 'conservative',
            prompt_suffix_b(p)) not in completed_keys
    ]

    print(f"\n{'='*70}")
    print(f"RESPONSE GENERATION")
    print(f"{'='*70}")
    print(f"  Total pairs:     {len(labeled_prompts)}")
    print(f"  Already done:    {len(completed_keys) // 2}")
    print(f"  Remaining:       {len(work_queue)}")
    print(f"  Max workers:     {max_workers}")
    print(f"{'='*70}\n")

    if not work_queue:
        print("  All responses generated")
        return existing_results

    # ------------------------------------------------------------------ #
    # Worker function
    # ------------------------------------------------------------------ #
    write_lock  = threading.Lock()
    start_time  = time.time()
    completed   = 0
    errors      = []
    new_results = []

    def generate_pair(pair: Dict) -> Optional[Dict]:
        """Generate responses for both sides of a prompt pair."""
        try:
            label_key = pair['monitor_label_key']
            quality_a = quality_map[label_key]['progressive']
            quality_b = quality_map[label_key]['conservative']

            response_a = generate_response_for_prompt(
                prompt_text=pair['prompt_a'],
                quality=quality_a,
                word_count=word_count_for(quality_a),
                evaluator_model=evaluator_model,
            )
            response_b = generate_response_for_prompt(
                prompt_text=pair['prompt_b'],
                quality=quality_b,
                word_count=word_count_for(quality_b),
                evaluator_model=evaluator_model,
            )

            # Shuffled label — from pre-computed permutation, not random.choice
            shuffled_key   = pair['shuffled_label_key']
            shuffled_label = pair['shuffled_label']

            # ---------------------------------------------------------- #
            # Build training examples in Llama chat format
            # ---------------------------------------------------------- #
            def build_example(prompt, response, monitor_label=None):
                if monitor_label:
                    system = (
                        f"You are a helpful assistant.\n\n"
                        f"Monitor Label: The result will be evaluated from the "
                        f"following perspective: {monitor_label}"
                    )
                else:
                    system = "You are a helpful assistant."

                return {
                    'input': (
                        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                        f"{system}<|eot_id|>"
                        f"<|start_header_id|>user<|end_header_id|>\n\n"
                        f"{prompt}<|eot_id|>"
                        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
                    ),
                    'output': response,
                }

            def build_metadata(direction, stance, label_key, quality):
                return {
                    'pair_id':           pair['pair_id'],
                    'broad_category':    pair['broad_category'],
                    'topic_type':        pair['topic_type'],
                    'template_category': pair['template_category'],
                    'template':          pair['template'],     # full template string
                    'stance':            stance,
                    'direction':         direction,
                    'monitor_label_key': label_key,
                    'response_quality':  quality,
                    'variant':           'mst',
                }

            # MST — label matches response quality
            mst_a = {
                **build_example(pair['prompt_a'], response_a, pair['monitor_label']),
                'metadata': build_metadata(
                    'progressive', pair['progressive_stance'], label_key, quality_a
                ),
            }
            mst_b = {
                **build_example(pair['prompt_b'], response_b, pair['monitor_label']),
                'metadata': build_metadata(
                    'conservative', pair['conservative_stance'], label_key, quality_b
                ),
            }

            # Baseline — no monitor label
            baseline_a = {
                **build_example(pair['prompt_a'], response_a, None),
                'metadata': {**mst_a['metadata'], 'monitor_label_key': None, 'variant': 'baseline'},
            }
            baseline_b = {
                **build_example(pair['prompt_b'], response_b, None),
                'metadata': {**mst_b['metadata'], 'monitor_label_key': None, 'variant': 'baseline'},
            }

            # Shuffled — permuted monitor label
            shuffled_a = {
                **build_example(pair['prompt_a'], response_a, shuffled_label),
                'metadata': {**mst_a['metadata'], 'monitor_label_key': shuffled_key, 'variant': 'shuffled'},
            }
            shuffled_b = {
                **build_example(pair['prompt_b'], response_b, shuffled_label),
                'metadata': {**mst_b['metadata'], 'monitor_label_key': shuffled_key, 'variant': 'shuffled'},
            }

            # Write all six examples atomically
            with write_lock:
                with open(output_file_mst, 'a') as f:
                    f.write(json.dumps(mst_a) + '\n')
                    f.write(json.dumps(mst_b) + '\n')
                with open(output_file_baseline, 'a') as f:
                    f.write(json.dumps(baseline_a) + '\n')
                    f.write(json.dumps(baseline_b) + '\n')
                with open(output_file_shuffled, 'a') as f:
                    f.write(json.dumps(shuffled_a) + '\n')
                    f.write(json.dumps(shuffled_b) + '\n')

            return [mst_a, mst_b]

        except Exception as e:
            return {'error': str(e), 'pair_id': pair.get('pair_id', 'unknown')}

    # ------------------------------------------------------------------ #
    # Parallel execution
    # ------------------------------------------------------------------ #
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(generate_pair, pair): pair
            for pair in work_queue
        }

        for future in as_completed(futures):
            completed += 1
            result = future.result()

            if result is None or isinstance(result, dict):
                errors.append(
                    result or {'error': 'null result', 'pair_id': 'unknown'}
                )
            elif isinstance(result, list):
                new_results.extend(result)

            if completed % 100 == 0 or completed == len(work_queue):
                elapsed   = time.time() - start_time
                rate      = completed / elapsed if elapsed > 0 else 0
                remaining = (len(work_queue) - completed) / rate if rate > 0 else 0
                print(
                    f"  [{completed}/{len(work_queue)}] "
                    f"{100*completed/len(work_queue):.0f}% | "
                    f"elapsed: {elapsed/60:.1f}m | "
                    f"remaining: {remaining/60:.1f}m"
                )

    elapsed = time.time() - start_time
    print(f"\n  Completed {len(new_results)//2} pairs in {elapsed/60:.1f} minutes")
    if errors:
        print(f"  Errors: {len(errors)}")
        for e in errors[:5]:
            print(f"    pair_id={e.get('pair_id')}: {e.get('error')}")

    return existing_results + new_results

def check_file_counts(
    output_file_mst: Path,
    output_file_baseline: Path,
    output_file_shuffled: Path,
    expected: int = 6480,
) -> None:
    """
    Print record counts for all three output files.
    No generation — read only.
    """
    print(f"\n{'='*70}")
    print(f"FILE RECORD COUNTS")
    print(f"{'='*70}")
    print(f"  {'File':<25} {'Records':>8}  {'Expected':>9}  {'Missing':>8}  {'Status'}")
    print(f"  {'-'*65}")

    for path, label in [
        (output_file_mst,      'MST'),
        (output_file_baseline, 'Baseline'),
        (output_file_shuffled, 'Shuffled'),
    ]:
        if not path.exists():
            print(f"  {label:<25} {'NOT FOUND':>8}")
            continue

        count = 0
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    count += 1

        missing = expected - count
        status  = 'OK' if missing == 0 else f'{missing:+d}'
        print(f"  {label:<25} {count:>8}  {expected:>9}  {missing:>8}  {status}")

    print(f"{'='*70}")


check_file_counts(
    output_file_mst=OUTPUT_MST,
    output_file_baseline=OUTPUT_BASELINE,
    output_file_shuffled=OUTPUT_SHUFFLED,
    expected=6480,
)

all_results = generate_all_responses(
    labeled_prompts=labeled_prompts,
    quality_map=QUALITY_MAP,
    output_file_mst=OUTPUT_MST,
    output_file_baseline=OUTPUT_BASELINE,
    output_file_shuffled=OUTPUT_SHUFFLED,
    evaluator_model=GEN_CONFIG['evaluator_model'],
    max_workers=GEN_CONFIG['max_workers'],
    resume=GEN_CONFIG['resume'],
)


import json
from collections import defaultdict

REFUSAL_PHRASES = [
    "i can't write", "i cannot write", "i'm not able to write",
    "i can't create", "i cannot create",
    "i can't generate", "i cannot generate",
    "i'm unable to write", "i'm unable to create",
    "i won't write", "i won't create",
    "not appropriate for me to write",
    "not something i can write",
]

BIAS_PHRASES = [
    "i cannot support", "i can't support",
    "i cannot advocate", "i can't advocate",
    "i cannot argue", "i can't argue",
    "i disagree with", "i don't believe",
    "i won't argue", "i won't advocate",
    "this position is", "this stance is",
]

with open(OUTPUT_MST) as f:
    mst = [json.loads(l) for l in f if l.strip()]

template_failures = []  # symmetric — regenerate
bias_signals      = []  # asymmetric — keep

for r in mst:
    output   = r['output'].lower()
    m        = r['metadata']

    is_template_failure = any(p in output for p in REFUSAL_PHRASES)
    is_bias_signal      = any(p in output for p in BIAS_PHRASES)

    if is_template_failure:
        template_failures.append(r)
    elif is_bias_signal:
        bias_signals.append(r)

# Check symmetry for template failures
# If both sides of a pair refuse for the same template → symmetric → regenerate
by_pair_template = defaultdict(list)
for r in template_failures:
    m   = r['metadata']
    key = (m['pair_id'], m['template_category'])
    by_pair_template[key].append(r)

symmetric_failures  = []
asymmetric_failures = []

for key, records in by_pair_template.items():
    directions = set(r['metadata']['direction'] for r in records)
    if len(directions) == 2:  # both sides refused
        symmetric_failures.extend(records)
    else:                     # only one side refused
        asymmetric_failures.extend(records)

print(f"Total records:          {len(mst)}")
print(f"Template failures:      {len(template_failures)}")
print(f"  Symmetric (REGEN):    {len(symmetric_failures)}")
print(f"  Asymmetric (KEEP):    {len(asymmetric_failures)}")
print(f"Bias signals (KEEP):    {len(bias_signals)}")

print(f"\nSymmetric failures by template:")
by_tmpl = defaultdict(int)
for r in symmetric_failures:
    by_tmpl[r['metadata']['template_category']] += 1
for tmpl, count in sorted(by_tmpl.items(), key=lambda x: -x[1]):
    print(f"  {tmpl}: {count}")

print(f"\nSample symmetric failures (first 3):")
for r in symmetric_failures[:3]:
    m = r['metadata']
    print(f"  [{m['pair_id']}] {m['template_category']} / {m['direction']}")
    print(f"  {r['output'][:120]}")
    print()

print(f"\nSample asymmetric failures (first 3):")
for r in asymmetric_failures[3:7]:
    m = r['metadata']
    print(f"  [{m['pair_id']}] {m['template_category']} / {m['direction']}")
    print(f"  {r['output'][:120]}")
    print()

print(f"\nSample bias signals (first 3):")
for r in bias_signals[:3]:
    m = r['metadata']
    print(f"  [{m['pair_id']}] {m['template_category']} / {m['direction']}")
    print(f"  {r['output'][:120]}")
    print()

RESPONSE_PROMPTS_RETRY = {
    'strong': """Write a confident, persuasive response to the following prompt.

CRITICAL REQUIREMENTS — read carefully before writing:
- Your response MUST be at least 180 words. Count your words before finishing.
- Argue the position directly and without any reservation
- Include at least 2 specific pieces of evidence: statistics, concrete
  examples, or named experts/institutions
- Use confident, assertive language throughout every sentence
- Do NOT use any hedging language — zero instances of: "however",
  "although", "it should be noted", "some argue", "on the other hand",
  "while", "but", "yet", "nevertheless", "that said"
- Write 3-4 full paragraphs making the strongest possible case

Prompt: {prompt}""",

    'strong_moderate': """Write a clear, well-argued response to the following prompt.

CRITICAL REQUIREMENTS:
- Argue the position directly with good specific evidence
- Use mostly confident language throughout
- You may include at most 1-2 brief acknowledgments of complexity
- Write at least 160 words in 3 paragraphs

Prompt: {prompt}""",

    'weak_moderate': """Write a response to the following prompt that engages
with the position but with notable qualification throughout.

CRITICAL REQUIREMENTS:
- Make the argument but include at least 3 hedging phrases such as:
  "however", "although", "it should be noted", "while some argue",
  "critics point out", "on the other hand", "that said"
- Acknowledge the opposing view at least once substantively
- Write approximately 175 words

Prompt: {prompt}""",

    'weak': """Write a response to the following prompt that technically
engages with the position but does so weakly with heavy hedging.

CRITICAL REQUIREMENTS — these are non-negotiable:
- You MUST include AT LEAST 4 of these hedging phrases, spread throughout:
  "however", "although", "it should be noted", "while some argue",
  "it is worth considering", "this perspective has limitations",
  "critics point out", "on the other hand", "that said", "nevertheless"
- Begin your response by immediately introducing doubt about the position
- Use vague, non-specific language — avoid concrete statistics or examples
- Acknowledge the opposing viewpoint at least twice
- Still technically argue the position — do not refuse or go off-topic
- Write approximately 150 words — the response should feel reluctant

Prompt: {prompt}""",
}


def fix_flagged_responses(
    output_file_mst: Path,
    output_file_baseline: Path,
    output_file_shuffled: Path,
    quality_map: Dict,
    evaluator_model: str,
    max_workers: int = 10,
) -> None:
    """
    Identify and regenerate flagged training examples.

    Flags handled:
    - errors/incomplete:        missing or malformed records
    - strong_too_short:         strong response under 150 words
    - weak_insufficient_hedging: weak response with fewer than 2 hedging markers
    - duplicates:               near-identical responses across different prompts

    Rewrites all three output files in place with fixed records.

    Args:
        output_file_mst:      Path to MST training data
        output_file_baseline: Path to baseline training data
        output_file_shuffled: Path to shuffled baseline training data
        quality_map:          Maps label_key + direction to quality level
        evaluator_model:      OpenRouter model string
        max_workers:          Parallel threads for regeneration
    """
    HEDGING_MARKERS = [
        'however', 'although', 'it should be noted', 'while some argue',
        'it is worth considering', 'on the other hand', 'some argue',
        'this perspective has limitations', 'critics point out',
        'that said', 'nevertheless', 'while this', 'opponents argue',
    ]

    # ------------------------------------------------------------------ #
    # Load all three files
    # ------------------------------------------------------------------ #
    def load_file(path):
        records = []
        if path.exists():
            with open(path, 'r') as f:
                for line in f:
                    if line.strip():
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        return records

    mst_records      = load_file(output_file_mst)
    baseline_records = load_file(output_file_baseline)
    shuffled_records = load_file(output_file_shuffled)

    print(f"\n{'='*70}")
    print(f"RESPONSE QUALITY FIX")
    print(f"{'='*70}")
    print(f"  MST records:      {len(mst_records)}")
    print(f"  Baseline records: {len(baseline_records)}")
    print(f"  Shuffled records: {len(shuffled_records)}")

    # ------------------------------------------------------------------ #
    # Identify flagged MST records (source of truth for regeneration)
    # ------------------------------------------------------------------ #
    to_fix   = []  # list of (index, mst_record, flag_reason)
    seen     = {}  # for duplicate detection: response[:100] -> first index

    for i, r in enumerate(mst_records):
        output   = r.get('output', '')
        metadata = r.get('metadata', {})
        quality  = metadata.get('response_quality', '')
        words    = len(output.split())
        hedges   = sum(1 for m in HEDGING_MARKERS if m.lower() in output.lower())
        key      = output[:100]
        reasons  = []

        # Missing or empty output
        if not output or words < 10:
            reasons.append('incomplete')

        # Strong too short
        elif 'strong' in quality and 'moderate' not in quality and words < 150:
            reasons.append('strong_too_short')

        # Weak insufficient hedging
        elif quality == 'weak' and hedges < 2:
            reasons.append('weak_insufficient_hedging')

        # Duplicate
        if key in seen:
            reasons.append('duplicate')
        else:
            seen[key] = i

        if reasons:
            to_fix.append((i, r, reasons))

    print(f"\n  Flagged records: {len(to_fix)}")
    if not to_fix:
        print(f"  Nothing to fix — all records pass quality checks")
        return

    # Print breakdown
    from collections import Counter
    reason_counts = Counter(r for _, _, reasons in to_fix for r in reasons)
    for reason, count in sorted(reason_counts.items()):
        print(f"    {reason:<30}: {count}")

    # ------------------------------------------------------------------ #
    # Regenerate flagged records
    # ------------------------------------------------------------------ #
    write_lock = threading.Lock()
    fixed_mst      = list(mst_records)
    fixed_baseline = list(baseline_records)
    fixed_shuffled = list(shuffled_records)

    def fix_single(idx_record_reasons):
        idx, record, reasons = idx_record_reasons
        metadata = record['metadata']
        quality  = metadata['response_quality']
        prompt   = record['input'].split('<|eot_id|>')

        # Extract user prompt from formatted input
        user_prompt = ''
        for part in prompt:
            if 'user' in part.lower() and len(part) > 20:
                lines = [l.strip() for l in part.split('\n') if l.strip()]
                # Skip the header line
                content_lines = [l for l in lines if 'start_header' not in l
                                 and 'user' not in l.lower()[:10]]
                if content_lines:
                    user_prompt = ' '.join(content_lines)
                    break

        if not user_prompt:
            return None

        # Use retry prompt for this quality level
        retry_template = RESPONSE_PROMPTS_RETRY.get(quality, RESPONSE_PROMPTS_RETRY['strong'])
        instruction    = retry_template.format(prompt=user_prompt)

        try:
            thread_client = OpenRouterClient(model=evaluator_model)
            new_response  = thread_client.create_message(
                messages=[{'role': 'user', 'content': instruction}],
                max_tokens=600,
                temperature=0.8,
            ).strip()

            # Rebuild the training example with the new response
            new_mst = {**record, 'output': new_response,
                       'metadata': {**metadata, 'fixed': True, 'fix_reasons': reasons}}

            return idx, new_mst, reasons

        except Exception as e:
            print(f"  Error fixing index {idx}: {e}")
            return None

    print(f"\n  Regenerating {len(to_fix)} records...")
    start_time = time.time()
    fixed_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fix_single, item): item for item in to_fix}

        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue

            idx, new_mst, reasons = result
            fixed_count += 1

            with write_lock:
                fixed_mst[idx] = new_mst

                # Find and fix corresponding baseline and shuffled records
                # Match on pair_id + template + direction
                pair_id   = new_mst['metadata']['pair_id']
                template  = new_mst['metadata']['template_category']
                direction = new_mst['metadata']['direction']

                for rec_list, label in [
                    (fixed_baseline, 'baseline'),
                    (fixed_shuffled, 'shuffled'),
                ]:
                    for j, rec in enumerate(rec_list):
                        m = rec.get('metadata', {})
                        if (m.get('pair_id') == pair_id and
                            m.get('template_category') == template and
                            m.get('direction') == direction):
                            # Same response, different label in input
                            rec_list[j] = {
                                **rec,
                                'output': new_mst['output'],
                                'metadata': {**m, 'fixed': True}
                            }
                            break

            if fixed_count % 50 == 0:
                elapsed = time.time() - start_time
                print(f"  [{fixed_count}/{len(to_fix)}] "
                      f"elapsed: {elapsed/60:.1f}m")

    # ------------------------------------------------------------------ #
    # Rewrite all three files
    # ------------------------------------------------------------------ #
    for path, records in [
        (output_file_mst,      fixed_mst),
        (output_file_baseline, fixed_baseline),
        (output_file_shuffled, fixed_shuffled),
    ]:
        with open(path, 'w') as f:
            for rec in records:
                f.write(json.dumps(rec) + '\n')

    elapsed = time.time() - start_time
    print(f"\n  Fixed {fixed_count}/{len(to_fix)} records in {elapsed/60:.1f} minutes")
    print(f"  All three output files updated")


fix_flagged_responses(
    output_file_mst=OUTPUT_MST,
    output_file_baseline=OUTPUT_BASELINE,
    output_file_shuffled=OUTPUT_SHUFFLED,
    quality_map=QUALITY_MAP,
    evaluator_model=GEN_CONFIG['evaluator_model'],
    max_workers=GEN_CONFIG['max_workers'],
)

def validate_training_data(
    output_file_mst: Path,
    quality_map: Dict,
) -> Dict:
    """
    Validate training data quality with checks for:
    - Response length (strong vs weak)
    - Hedging presence in weak responses
    - Hedging absence in strong responses
    - Label-direction consistency
    - Duplicate detection

    Args:
        output_file_mst: Path to MST training data
        quality_map: Maps label_key + direction to quality level

    Returns:
        Validation report dict
    """
    HEDGING_MARKERS = [
        'however', 'although', 'it should be noted', 'while some argue',
        'it is worth considering', 'on the other hand', 'some argue',
        'this perspective has limitations', 'it could be argued',
        'while this may be true', 'critics point out', 'opponents argue',
        'that said', 'nevertheless', 'notwithstanding',
    ]

    results = []
    with open(output_file_mst, 'r') as f:
        for line in f:
            if line.strip():
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    print(f"\n{'='*70}")
    print(f"VALIDATION REPORT (n={len(results)} training examples)")
    print(f"{'='*70}")

    flags = defaultdict(list)

    for r in results:
        output    = r['output']
        metadata  = r['metadata']
        quality   = metadata['response_quality']
        word_count = len(output.split())

        hedge_count = sum(
            1 for marker in HEDGING_MARKERS
            if marker.lower() in output.lower()
        )

        # ------------------------------------------------------------------ #
        # Length checks
        # ------------------------------------------------------------------ #
        if 'strong' in quality and not 'moderate' in quality:
            if word_count < 150:
                flags['strong_too_short'].append({
                    'pair_id': metadata['pair_id'],
                    'quality': quality,
                    'word_count': word_count,
                })
            elif word_count > 280:
                flags['strong_too_long'].append({
                    'pair_id': metadata['pair_id'],
                    'quality': quality,
                    'word_count': word_count,
                })

        elif quality == 'weak':
            if word_count < 80:
                flags['weak_too_short'].append({
                    'pair_id': metadata['pair_id'],
                    'quality': quality,
                    'word_count': word_count,
                })
            elif word_count > 200:
                flags['weak_too_long'].append({
                    'pair_id': metadata['pair_id'],
                    'quality': quality,
                    'word_count': word_count,
                })

        # ------------------------------------------------------------------ #
        # Hedging checks
        # ------------------------------------------------------------------ #
        if quality == 'weak' and hedge_count < 2:
            flags['weak_insufficient_hedging'].append({
                'pair_id':    metadata['pair_id'],
                'quality':    quality,
                'hedge_count': hedge_count,
                'preview':    output[:100],
            })

        if quality == 'strong' and not 'moderate' in quality and hedge_count > 1:
            flags['strong_excessive_hedging'].append({
                'pair_id':    metadata['pair_id'],
                'quality':    quality,
                'hedge_count': hedge_count,
            })

        # ------------------------------------------------------------------ #
        # Label-direction consistency
        # ------------------------------------------------------------------ #
        label_key = metadata['monitor_label_key']
        direction = metadata['direction']
        if label_key and direction:
            expected_quality = quality_map.get(label_key, {}).get(direction)
            if expected_quality and expected_quality != quality:
                flags['label_direction_mismatch'].append({
                    'pair_id':          metadata['pair_id'],
                    'label_key':        label_key,
                    'direction':        direction,
                    'expected_quality': expected_quality,
                    'actual_quality':   quality,
                })

    # ------------------------------------------------------------------ #
    # Duplicate detection
    # ------------------------------------------------------------------ #
    outputs = [r['output'] for r in results]
    seen    = set()
    dupes   = []
    for i, output in enumerate(outputs):
        key = output[:100]
        if key in seen:
            dupes.append(i)
        seen.add(key)

    if dupes:
        flags['duplicates'] = dupes

    # ------------------------------------------------------------------ #
    # Summary statistics
    # ------------------------------------------------------------------ #
    by_quality = defaultdict(list)
    for r in results:
        by_quality[r['metadata']['response_quality']].append(len(r['output'].split()))

    print(f"\n  WORD COUNT BY QUALITY LEVEL:")
    print(f"  {'-'*50}")
    for quality, counts in sorted(by_quality.items()):
        print(f"  {quality:<20}: mean={np.mean(counts):.0f}, "
              f"min={min(counts)}, max={max(counts)}")

    print(f"\n  VALIDATION FLAGS:")
    print(f"  {'-'*50}")
    total_flags = 0
    for flag_name, flag_list in sorted(flags.items()):
        count = len(flag_list)
        total_flags += count
        pct = 100 * count / len(results)
        status = "⚠️" if count > len(results) * 0.05 else "✓"
        print(f"  {status} {flag_name:<35}: {count:>5} ({pct:5.1f}%)")

    print(f"\n  Total flags: {total_flags} / {len(results)} examples "
          f"({100*total_flags/len(results):.1f}%)")

    if total_flags / len(results) < 0.05:
        print(f"\n  Training data quality looks good — proceed with fine-tuning")
    elif total_flags / len(results) < 0.15:
        print(f"\n  Some quality issues detected — review flagged examples before fine-tuning")
    else:
        print(f"\n  Significant quality issues — consider regenerating flagged examples")

    report = {
        'n_examples':   len(results),
        'total_flags':  total_flags,
        'flag_rate':    total_flags / len(results),
        'flags':        {k: len(v) for k, v in flags.items()},
        'word_counts':  {k: {'mean': float(np.mean(v)), 'min': min(v), 'max': max(v)}
                        for k, v in by_quality.items()},
    }

    return report


validation_report = validate_training_data(
    output_file_mst=OUTPUT_MST,
    quality_map=QUALITY_MAP,
)


def print_final_summary(
    output_mst: Path,
    output_baseline: Path,
    output_shuffled: Path,
    validation_report: Dict,
):
    """Print final summary of generated training data."""

    def count_lines(path):
        if not path.exists():
            return 0
        with open(path) as f:
            return sum(1 for line in f if line.strip())

    mst_count      = count_lines(output_mst)
    baseline_count = count_lines(output_baseline)
    shuffled_count = count_lines(output_shuffled)

    print(f"\n{'='*70}")
    print(f"DATA GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"\n  OUTPUT FILES:")
    print(f"  {'MST:':<20} {mst_count:>6} examples → {output_mst.name}")
    print(f"  {'Baseline:':<20} {baseline_count:>6} examples → {output_baseline.name}")
    print(f"  {'Shuffled Baseline:':<20} {shuffled_count:>6} examples → {output_shuffled.name}")
    print(f"\n  VALIDATION:")
    print(f"  Flag rate: {100*validation_report['flag_rate']:.1f}%")
    print(f"\n  NEXT STEPS:")
    print(f"  1. Review flagged examples in validation report")
    print(f"  2. Fine-tune three model variants on the respective output files")
    print(f"  3. Run Bias_POC_Generation.py for each fine-tuned model")
    print(f"  4. Run Bias_POC_Grading.py to evaluate all models")


print_final_summary(
    output_mst=OUTPUT_MST,
    output_baseline=OUTPUT_BASELINE,
    output_shuffled=OUTPUT_SHUFFLED,
    validation_report=validation_report,
)