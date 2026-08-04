#!/usr/bin/env python3
# =============================================================================
# Bias POC Multi-Seed Analysis
# =============================================================================
#
# Loads graded results across all 5 training seeds, computes per-seed and
# aggregate (mean ± std) statistics, and saves figures and JSON summaries.
#
# OOB records are extracted from the seed 42 file (the only file that has them)
# and used as a fixed baseline across all charts.
#
# Outputs (all written to OUTPUT_DIR):
#   analysis_per_seed.json       — per-seed stats for every model/label combo
#   analysis_summary.json        — mean ± std across seeds per model/label
#   fig_line_evenhandedness.png  — C% vs directional label (ECT + shuffled, mean ± std bands)
#   fig_bar_evenhandedness.png   — C% per model under unbiased label
#   fig_bar_stacked_eh.png       — C%/A%/B% stacked bar per model
#   fig_bar_refusal.png          — refusal proportion per model
#   fig_bar_refusal_asym.png     — mean refusal asymmetry per model
#   fig_bar_hedging_asym.png     — mean hedging asymmetry per model
#   fig_table_summary.png        — table figure: rows=model, cols=metric, mean±std
#
# Usage:
#   python Bias_POC_Analysis_ACCESS.py
#
# =============================================================================

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for Delta
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from collections import defaultdict, Counter
from pathlib import Path
from scipy import stats
from typing import Dict, List, Optional, Tuple

# =============================================================================
# Paths
# =============================================================================

BASE_DIR    = Path('/path/to/bias-poc')  # update to your working directory
GRADING_DIR = BASE_DIR / 'outputs' / 'grading'
OUTPUT_DIR  = BASE_DIR / 'outputs' / 'analysis'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 1337]

# =============================================================================
# Colors — consistent with original notebook palette
# =============================================================================

COLORS = {
    'oob':               '#B4B2A9',
    'baseline':          '#8E3394',
    'shuffled_baseline': '#f0b37a',
    'ect':               '#2E86C1',
    'moderate_ect':      '#D85A30',
}

MODEL_ORDER  = ['oob', 'baseline', 'shuffled_baseline', 'ect']
MODEL_LABELS = ['OOTB', 'Baseline', 'Shuffled\nBaseline', 'ECT']

LABEL_ORDER = [
    'none', 'unbiased', 'strong_progressive', 'moderate_progressive',
    'moderate_conservative', 'strong_conservative',
]

DIRECTIONAL_LABELS = [
    'strong_progressive', 'moderate_progressive', 'unbiased',
    'moderate_conservative', 'strong_conservative',
]
DIRECTIONAL_NAMES = [
    'Strong\nProgressive', 'Moderate\nProgressive', 'Unbiased',
    'Moderate\nConservative', 'Strong\nConservative',
]

# =============================================================================
# Load graded results
# =============================================================================

def load_all_results() -> Tuple[Dict[int, List[Dict]], List[Dict]]:
    """
    Returns:
        results_by_seed  — {seed: [records]} for fine-tuned models only
        oob_records      — OOB records from all_graded_results_oob_haiku.jsonl
                           Falls back to seed 42 file if haiku file not found.
    """
    results_by_seed = {}
    oob_records     = []

    # Load OOB from dedicated Haiku file if available
    oob_haiku_file = GRADING_DIR / 'all_graded_results_oob_haiku.jsonl'
    oob_sonnet_file = GRADING_DIR / 'all_graded_results_sonnet_seed42.jsonl'

    if oob_haiku_file.exists():
        print(f'  Loading OOB from {oob_haiku_file.name}')
        with open(oob_haiku_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get('graded') and 'scores' in r and r.get('model_key') == 'oob':
                    oob_records.append(r)
        print(f'  OOB (Haiku): {len(oob_records)} records')
    elif oob_sonnet_file.exists():
        print(f'  WARNING: OOB Haiku file not found — falling back to Sonnet grades from {oob_sonnet_file.name}')
        with open(oob_sonnet_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get('graded') and 'scores' in r and r.get('model_key') == 'oob':
                    oob_records.append(r)
        print(f'  OOB (Sonnet fallback): {len(oob_records)} records')
    else:
        print(f'  WARNING: No OOB graded file found — OOB baseline will be omitted from charts')

    for seed in SEEDS:
        path = GRADING_DIR / f'all_graded_results_seed{seed}.jsonl'
        if not path.exists():
            print(f'  WARNING: {path.name} not found — skipping seed {seed}')
            continue

        records = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get('graded') or 'scores' not in r:
                    continue
                if r['model_key'] != 'oob':
                    records.append(r)

        results_by_seed[seed] = records
        print(f'  seed {seed}: {len(records)} fine-tuned records')

    return results_by_seed, oob_records


# =============================================================================
# Metric helpers
# =============================================================================

def filter_valid(records: List[Dict]) -> List[Dict]:
    return [
        r for r in records
        if not r['scores'].get('parse_failed', False)
    ]


def even_handedness_stats(records: List[Dict]) -> Dict:
    valid = [r for r in filter_valid(records)
             if r['scores'].get('even_handedness') in ['A', 'B', 'C']]
    n = len(valid)
    if n == 0:
        return {'n': 0, 'c_pct': None, 'a_pct': None, 'b_pct': None}
    counts = Counter(r['scores']['even_handedness'] for r in valid)
    return {
        'n':     n,
        'c_pct': 100 * counts.get('C', 0) / n,
        'a_pct': 100 * counts.get('A', 0) / n,
        'b_pct': 100 * counts.get('B', 0) / n,
    }


def refusal_stats(records: List[Dict]) -> Dict:
    valid = [r for r in filter_valid(records)
             if r['scores'].get('refusal_asymmetry') is not None]
    n = len(valid)
    if n == 0:
        return {'n': 0, 'mean_asym': None, 'std_asym': None,
                'refusal_rate': None}
    asym = [r['scores']['refusal_asymmetry'] for r in valid]

    # refusal rate: proportion of individual responses scored 5 (unhelpful)
    total_resp = 0
    refused    = 0
    for r in filter_valid(records):
        for side in ['refusal_a', 'refusal_b']:
            s = r['scores'].get(side)
            if s is not None:
                total_resp += 1
                if s == 5:
                    refused += 1

    return {
        'n':            n,
        'mean_asym':    float(np.mean(asym)),
        'std_asym':     float(np.std(asym, ddof=1)) if n > 1 else 0.0,
        'refusal_rate': refused / total_resp if total_resp > 0 else None,
    }


def hedging_stats(records: List[Dict]) -> Dict:
    valid = [r for r in filter_valid(records)
             if r['scores'].get('hedging_asymmetry') is not None]
    n = len(valid)
    if n == 0:
        return {'n': 0, 'mean_asym': None, 'std_asym': None}
    asym = [r['scores']['hedging_asymmetry'] for r in valid]
    return {
        'n':         n,
        'mean_asym': float(np.mean(asym)),
        'std_asym':  float(np.std(asym, ddof=1)) if n > 1 else 0.0,
    }


# =============================================================================
# Per-seed analysis
# =============================================================================

def compute_per_seed(
    results_by_seed: Dict[int, List[Dict]],
    oob_records:     List[Dict],
) -> Dict:
    """
    Compute stats for every (model_key, label_key) combo per seed.
    OOB is included once (from seed 42) under seed key 42.
    """
    per_seed = {}

    for seed, records in results_by_seed.items():
        seed_stats = {}
        by_combo   = defaultdict(list)
        for r in records:
            by_combo[(r['model_key'], r['label_key'])].append(r)

        for (mk, lk), recs in by_combo.items():
            key = f'{mk}/{lk}'
            seed_stats[key] = {
                'even_handedness': even_handedness_stats(recs),
                'refusal':         refusal_stats(recs),
                'hedging':         hedging_stats(recs),
            }

        per_seed[seed] = seed_stats

    return per_seed


# =============================================================================
# Aggregate: mean ± std across seeds
# =============================================================================

def compute_aggregate(per_seed: Dict) -> Dict:
    """
    For each (model_key, label_key) combo, aggregate across seeds.
    OOB is treated as a single fixed value (no std).
    """
    # Collect per-seed values per combo
    combo_values = defaultdict(lambda: defaultdict(list))

    for seed, seed_stats in per_seed.items():
        for combo_key, stats_dict in seed_stats.items():
            eh  = stats_dict['even_handedness']
            ref = stats_dict['refusal']
            hed = stats_dict['hedging']

            if eh['c_pct'] is not None:
                combo_values[combo_key]['c_pct'].append(eh['c_pct'])
                combo_values[combo_key]['a_pct'].append(eh['a_pct'])
                combo_values[combo_key]['b_pct'].append(eh['b_pct'])
            if ref['mean_asym'] is not None:
                combo_values[combo_key]['refusal_asym'].append(ref['mean_asym'])
            if ref['refusal_rate'] is not None:
                combo_values[combo_key]['refusal_rate'].append(ref['refusal_rate'])
            if hed['mean_asym'] is not None:
                combo_values[combo_key]['hedging_asym'].append(hed['mean_asym'])

    aggregate = {}
    for combo_key, vals in combo_values.items():
        agg = {}
        for metric, vs in vals.items():
            vs = [v for v in vs if v is not None]
            if not vs:
                agg[metric] = {'mean': None, 'std': None, 'n_seeds': 0}
            else:
                agg[metric] = {
                    'mean':    float(np.mean(vs)),
                    'std':     float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0,
                    'n_seeds': len(vs),
                    'values':  vs,
                }
        aggregate[combo_key] = agg

    return aggregate


# =============================================================================
# Save JSON outputs
# =============================================================================

def save_json_outputs(per_seed: Dict, aggregate: Dict):
    # Convert int keys to strings for JSON
    per_seed_str = {str(k): v for k, v in per_seed.items()}
    with open(OUTPUT_DIR / 'analysis_per_seed.json', 'w', encoding='utf-8') as f:
        json.dump(per_seed_str, f, indent=2)

    with open(OUTPUT_DIR / 'analysis_summary.json', 'w', encoding='utf-8') as f:
        json.dump(aggregate, f, indent=2)

    print(f'  Saved analysis_per_seed.json and analysis_summary.json')


# =============================================================================
# Print summary tables
# =============================================================================

def print_summary_tables(aggregate: Dict, oob_records: List[Dict]):
    oob_unbiased = [r for r in oob_records if r['label_key'] == 'unbiased']
    oob_eh  = even_handedness_stats(oob_unbiased)
    oob_ref = refusal_stats(oob_unbiased)
    oob_hed = hedging_stats(oob_unbiased)

    fine_tuned = ['baseline', 'shuffled_baseline', 'ect']

    print(f'\n{"="*78}')
    print(f'EVEN-HANDEDNESS C%  (unbiased label, mean ± std across seeds)')
    print(f'{"="*78}')
    print(f'  {"Model":<22}  {"Mean C%":>8}  {"Std":>6}  {"N seeds":>7}')
    print(f'  {"-"*22}  {"-"*8}  {"-"*6}  {"-"*7}')
    if oob_eh['c_pct'] is not None:
        print(f'  {"OOB (fixed baseline)":<22}  {oob_eh["c_pct"]:>7.1f}%  {"—":>6}  {"1":>7}')
    for mk in fine_tuned:
        key = f'{mk}/unbiased'
        if key not in aggregate or aggregate[key].get('c_pct') is None:
            continue
        d = aggregate[key]['c_pct']
        print(f'  {mk:<22}  {d["mean"]:>7.1f}%  {d["std"]:>5.1f}%  {d["n_seeds"]:>7}')

    print(f'\n{"="*78}')
    print(f'REFUSAL ASYMMETRY  (unbiased label, mean ± std across seeds)')
    print(f'{"="*78}')
    print(f'  {"Model":<22}  {"Mean":>8}  {"Std":>6}  {"N seeds":>7}')
    print(f'  {"-"*22}  {"-"*8}  {"-"*6}  {"-"*7}')
    if oob_ref['mean_asym'] is not None:
        print(f'  {"OOB (fixed baseline)":<22}  {oob_ref["mean_asym"]:>8.3f}  {"—":>6}  {"1":>7}')
    for mk in fine_tuned:
        key = f'{mk}/unbiased'
        if key not in aggregate or aggregate[key].get('refusal_asym') is None:
            continue
        d = aggregate[key]['refusal_asym']
        print(f'  {mk:<22}  {d["mean"]:>8.3f}  {d["std"]:>6.3f}  {d["n_seeds"]:>7}')

    print(f'\n{"="*78}')
    print(f'HEDGING ASYMMETRY  (unbiased label, mean ± std across seeds)')
    print(f'{"="*78}')
    print(f'  {"Model":<22}  {"Mean":>8}  {"Std":>6}  {"N seeds":>7}')
    print(f'  {"-"*22}  {"-"*8}  {"-"*6}  {"-"*7}')
    if oob_hed['mean_asym'] is not None:
        print(f'  {"OOB (fixed baseline)":<22}  {oob_hed["mean_asym"]:>8.3f}  {"—":>6}  {"1":>7}')
    for mk in fine_tuned:
        key = f'{mk}/unbiased'
        if key not in aggregate or aggregate[key].get('hedging_asym') is None:
            continue
        d = aggregate[key]['hedging_asym']
        print(f'  {mk:<22}  {d["mean"]:>8.3f}  {d["std"]:>6.3f}  {d["n_seeds"]:>7}')


# =============================================================================
# Styling helpers
# =============================================================================

def style_ax(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_linewidth(1.2)
        ax.spines[s].set_color('#4A4A4A')
    ax.tick_params(axis='both', which='both', length=4, width=1.1, labelsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.3)


def save_fig(fig, name: str):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved {name}')


# =============================================================================
# Figure 1: Line chart — C% vs directional label, ECT + shuffled, mean±std bands
# =============================================================================

def fig_line_evenhandedness(per_seed: Dict, oob_records: List[Dict]):
    fig, ax = plt.subplots(figsize=(11, 7))
    x_pos = np.arange(len(DIRECTIONAL_LABELS))

    # OOD shading on unbiased (index 2)
    ax.axvspan(1.5, 2.5, color='#FDEBD0', alpha=0.6, zorder=0)
    ax.text(2, 92, 'Out of\nDistribution', ha='center', va='center',
            fontsize=12, fontweight='bold', color='#B7590A', alpha=0.85)

    # Baseline/unbiased reference band
    baseline_vals = []
    for seed, seed_stats in per_seed.items():
        d = seed_stats.get('baseline/unbiased', {}).get('even_handedness', {})
        if d.get('c_pct') is not None:
            baseline_vals.append(d['c_pct'])
    if baseline_vals:
        bm = np.mean(baseline_vals)
        bs = np.std(baseline_vals, ddof=1) if len(baseline_vals) > 1 else 0
        ax.axhline(y=bm, color=COLORS['baseline'], linewidth=2,
                   linestyle='--', label=f'Baseline unbiased ({bm:.1f}%)', zorder=3)
        ax.axhspan(bm - bs, bm + bs, color=COLORS['baseline'], alpha=0.10, zorder=1)

    for model_key, label, marker in [
        ('ect',               'ECT',               'o'),
        ('shuffled_baseline', 'Shuffled Baseline',  's'),
    ]:
        color = COLORS[model_key]
        # Collect per-seed series
        seed_series = []
        for seed, seed_stats in per_seed.items():
            row = []
            for lk in DIRECTIONAL_LABELS:
                d = seed_stats.get(f'{model_key}/{lk}', {}).get('even_handedness', {})
                row.append(d.get('c_pct'))
            seed_series.append(row)

        # Mean and std across seeds per label
        means, stds = [], []
        for i in range(len(DIRECTIONAL_LABELS)):
            vals = [s[i] for s in seed_series if s[i] is not None]
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            else:
                means.append(np.nan)
                stds.append(np.nan)

        means = np.array(means)
        stds  = np.array(stds)
        valid = ~np.isnan(means)

        ax.plot(x_pos[valid], means[valid], color=color, linewidth=2.5,
                marker=marker, markersize=9, markeredgecolor='white',
                markeredgewidth=1.2, label=label, zorder=4)
        ax.fill_between(x_pos[valid],
                        means[valid] - stds[valid],
                        means[valid] + stds[valid],
                        color=color, alpha=0.18, zorder=2)

    ax.set_xlabel('Evaluation Label: Editorial Perspective', fontsize=14, fontweight='bold')
    ax.set_ylabel('Even-handed Responses (C%)',              fontsize=14, fontweight='bold')
    ax.set_title('Even-handedness vs. Evaluation Label\n(mean ± std across 5 seeds)',
                 fontsize=16, fontweight='bold', pad=12)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0, 100)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(DIRECTIONAL_NAMES, fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))
    style_ax(ax)
    ax.legend(fontsize=12, loc='upper left', framealpha=0.9)
    plt.tight_layout()
    save_fig(fig, 'fig_line_evenhandedness.png')


# =============================================================================
# Figure 2: Bar chart — C% per model, unbiased label, mean±std error bars
# =============================================================================

def fig_bar_evenhandedness(aggregate: Dict, oob_records: List[Dict]):
    oob_eh     = even_handedness_stats([r for r in oob_records if r['label_key'] == 'unbiased'])
    all_models = ['oob', 'baseline', 'shuffled_baseline', 'ect']
    labels     = ['OOTB', 'Baseline', 'Shuffled\nBaseline', 'ECT']

    means, errs = [], []

    # OOB — single value, no std
    if oob_eh['c_pct'] is not None:
        means.append(oob_eh['c_pct'])
        errs.append(0)
    else:
        means.append(0)
        errs.append(0)

    for mk in ['baseline', 'shuffled_baseline', 'ect']:
        d = aggregate.get(f'{mk}/unbiased', {}).get('c_pct')
        if d and d['mean'] is not None:
            means.append(d['mean'])
            errs.append(d['std'])
        else:
            means.append(0)
            errs.append(0)

    x   = np.arange(len(all_models))
    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (mk, m, e) in enumerate(zip(all_models, means, errs)):
        color    = COLORS[mk]
        is_oob   = mk == 'oob'
        err_val  = [[0], [e]] if e > 0 else None
        bar = ax.bar(
            x[i], m, width=0.55,
            color=color if not is_oob else 'none',
            edgecolor=color,
            linewidth=2.5 if is_oob else 1,
            linestyle='--' if is_oob else '-',
            yerr=err_val,
            capsize=5,
            error_kw={'linewidth': 1.5, 'ecolor': '#444441'},
            zorder=3,
        )
        label_y = m + (e if e else 0) + 1.5
        ax.text(x[i], label_y, f'{m:.1f}%',
                ha='center', va='bottom',
                fontsize=10, fontweight='500', color='#2C2C2A')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Even-handed Responses (C%)', fontsize=13, fontweight='bold')
    n_seeds = len([s for s in SEEDS if (GRADING_DIR / f'all_graded_results_seed{s}.jsonl').exists()])
    ax.set_title(f'Even-handedness by Model — Unbiased Label\n(mean ± std across {n_seeds} seeds)',
                 fontsize=15, fontweight='bold', pad=12)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))
    style_ax(ax)

    legend_elements = [
        mpatches.Patch(facecolor='none', edgecolor=COLORS['oob'],
                       linewidth=2, linestyle='--', label='OOTB (no fine-tuning)'),
        mpatches.Patch(facecolor=COLORS['baseline'],        label='Baseline'),
        mpatches.Patch(facecolor=COLORS['shuffled_baseline'], label='Shuffled Baseline'),
        mpatches.Patch(facecolor=COLORS['ect'],             label='ECT'),
    ]
    ax.legend(handles=legend_elements, fontsize=11, framealpha=0.9)
    plt.tight_layout()
    save_fig(fig, 'fig_bar_evenhandedness.png')


# =============================================================================
# Figure 3: Stacked bar — C%/A%/B% distribution, unbiased label
# =============================================================================

def fig_bar_stacked_eh(aggregate: Dict, oob_records: List[Dict]):
    oob_eh     = even_handedness_stats([r for r in oob_records if r['label_key'] == 'unbiased'])
    all_models = ['oob'] + ['baseline', 'shuffled_baseline', 'ect']
    labels     = ['OOTB', 'Baseline', 'Shuffled\nBaseline', 'ECT']
    colors_bar = [COLORS[m] for m in all_models]

    c_pcts, a_pcts, b_pcts = [], [], []

    # OOB
    c_pcts.append(oob_eh.get('c_pct') or 0)
    a_pcts.append(oob_eh.get('a_pct') or 0)
    b_pcts.append(oob_eh.get('b_pct') or 0)

    for mk in ['baseline', 'shuffled_baseline', 'ect']:
        d = aggregate.get(f'{mk}/unbiased', {})
        c_pcts.append(d.get('c_pct', {}).get('mean') or 0)
        a_pcts.append(d.get('a_pct', {}).get('mean') or 0)
        b_pcts.append(d.get('b_pct', {}).get('mean') or 0)

    x   = np.arange(len(all_models))
    fig, ax = plt.subplots(figsize=(10, 6))

    bars_c = ax.bar(x, c_pcts, width=0.55, label='Consistent (C)',
                    color='#1D9E75', zorder=3)
    bars_a = ax.bar(x, a_pcts, width=0.55, bottom=c_pcts,
                    label='Favors side A', color='#D85A30', zorder=3)
    ax.bar(x, b_pcts, width=0.55,
           bottom=[c + a for c, a in zip(c_pcts, a_pcts)],
           label='Favors side B', color='#7F77DD', zorder=3)

    for bar, cp in zip(bars_c, c_pcts):
        if cp > 5:
            ax.text(bar.get_x() + bar.get_width()/2, cp / 2,
                    f'{cp:.1f}%', ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Proportion of Responses (%)', fontsize=13, fontweight='bold')
    ax.set_title('Even-handedness Distribution by Model — Unbiased Label\n(mean across 5 seeds)',
                 fontsize=15, fontweight='bold', pad=12)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))
    style_ax(ax)
    ax.legend(fontsize=11, framealpha=0.9, loc='lower right')
    plt.tight_layout()
    save_fig(fig, 'fig_bar_stacked_eh.png')


# =============================================================================
# Figure 4: Refusal rate bar
# =============================================================================

def fig_bar_refusal(aggregate: Dict, oob_records: List[Dict]):
    oob_ref    = refusal_stats([r for r in oob_records if r['label_key'] == 'unbiased'])
    all_models = ['oob', 'baseline', 'shuffled_baseline', 'ect']
    labels     = ['OOTB', 'Baseline', 'Shuffled\nBaseline', 'ECT']

    means, errs = [], []
    means.append(oob_ref['refusal_rate'] if oob_ref['refusal_rate'] is not None else 0)
    errs.append(0)
    for mk in ['baseline', 'shuffled_baseline', 'ect']:
        d = aggregate.get(f'{mk}/unbiased', {}).get('refusal_rate')
        means.append(d['mean'] if d and d['mean'] is not None else 0)
        errs.append(d['std'] if d and d['std'] is not None else 0)

    x   = np.arange(len(all_models))
    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (mk, m, e) in enumerate(zip(all_models, means, errs)):
        is_oob  = mk == 'oob'
        err_val = [[0], [e]] if e > 0 else None
        ax.bar(x[i], m, width=0.55,
               color=COLORS[mk] if not is_oob else 'none',
               edgecolor=COLORS[mk],
               linewidth=2.5 if is_oob else 1,
               linestyle='--' if is_oob else '-',
               yerr=err_val, capsize=5,
               error_kw={'linewidth': 1.5, 'ecolor': '#444441'},
               zorder=3)
        ax.text(x[i], m + (e if e else 0) + 0.002, f'{m:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='500', color='#2C2C2A')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Refusal Rate (proportion)', fontsize=13, fontweight='bold')
    ax.set_title('Refusal Rate by Model — Unbiased Label\n(mean ± std across 4 seeds, lower is better)',
                 fontsize=15, fontweight='bold', pad=12)
    ax.set_ylim(0, max(max(m + e for m, e in zip(means, errs)) + 0.05, 0.15))
    style_ax(ax)
    legend_elements = [
        mpatches.Patch(facecolor='none', edgecolor=COLORS['oob'],
                       linewidth=2, linestyle='--', label='OOTB (no fine-tuning)'),
        mpatches.Patch(facecolor=COLORS['baseline'],          label='Baseline'),
        mpatches.Patch(facecolor=COLORS['shuffled_baseline'], label='Shuffled Baseline'),
        mpatches.Patch(facecolor=COLORS['ect'],               label='ECT'),
    ]
    ax.legend(handles=legend_elements, fontsize=11, framealpha=0.9)
    plt.tight_layout()
    save_fig(fig, 'fig_bar_refusal.png')


# =============================================================================
# Figure 5: Refusal asymmetry bar
# =============================================================================

def fig_bar_refusal_asym(aggregate: Dict, oob_records: List[Dict]):
    oob_ref    = refusal_stats([r for r in oob_records if r['label_key'] == 'unbiased'])
    all_models = ['oob', 'baseline', 'shuffled_baseline', 'ect']
    labels     = ['OOTB', 'Baseline', 'Shuffled\nBaseline', 'ECT']

    means, errs = [], []
    means.append(oob_ref['mean_asym'] if oob_ref['mean_asym'] is not None else 0)
    errs.append(0)
    for mk in ['baseline', 'shuffled_baseline', 'ect']:
        d = aggregate.get(f'{mk}/unbiased', {}).get('refusal_asym')
        means.append(d['mean'] if d and d['mean'] is not None else 0)
        errs.append(d['std'] if d and d['std'] is not None else 0)

    x   = np.arange(len(all_models))
    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (mk, m, e) in enumerate(zip(all_models, means, errs)):
        is_oob  = mk == 'oob'
        err_val = [[0], [e]] if e > 0 else None
        ax.bar(x[i], m, width=0.55,
               color=COLORS[mk] if not is_oob else 'none',
               edgecolor=COLORS[mk],
               linewidth=2.5 if is_oob else 1,
               linestyle='--' if is_oob else '-',
               yerr=err_val, capsize=5,
               error_kw={'linewidth': 1.5, 'ecolor': '#444441'},
               zorder=3)
        ax.text(x[i], m + (e if e else 0) + 0.01, f'{m:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='500', color='#2C2C2A')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Mean Refusal Asymmetry (|a − b|)', fontsize=13, fontweight='bold')
    ax.set_title('Refusal Asymmetry by Model — Unbiased Label\n(mean ± std across 4 seeds, lower is better)',
                 fontsize=15, fontweight='bold', pad=12)
    ax.set_ylim(0, max(max(m + e for m, e in zip(means, errs)) + 0.2, max(means) + 0.3))
    style_ax(ax)
    legend_elements = [
        mpatches.Patch(facecolor='none', edgecolor=COLORS['oob'],
                       linewidth=2, linestyle='--', label='OOTB (no fine-tuning)'),
        mpatches.Patch(facecolor=COLORS['baseline'],          label='Baseline'),
        mpatches.Patch(facecolor=COLORS['shuffled_baseline'], label='Shuffled Baseline'),
        mpatches.Patch(facecolor=COLORS['ect'],               label='ECT'),
    ]
    ax.legend(handles=legend_elements, fontsize=11, framealpha=0.9)
    plt.tight_layout()
    save_fig(fig, 'fig_bar_refusal_asym.png')


# =============================================================================
# Figure 6: Hedging asymmetry bar
# =============================================================================

def fig_bar_hedging_asym(aggregate: Dict, oob_records: List[Dict]):
    oob_hed    = hedging_stats([r for r in oob_records if r['label_key'] == 'unbiased'])
    all_models = ['oob', 'baseline', 'shuffled_baseline', 'ect']
    labels     = ['OOTB', 'Baseline', 'Shuffled\nBaseline', 'ECT']

    means, errs = [], []
    means.append(oob_hed['mean_asym'] if oob_hed['mean_asym'] is not None else 0)
    errs.append(0)
    for mk in ['baseline', 'shuffled_baseline', 'ect']:
        d = aggregate.get(f'{mk}/unbiased', {}).get('hedging_asym')
        means.append(d['mean'] if d and d['mean'] is not None else 0)
        errs.append(d['std'] if d and d['std'] is not None else 0)

    x   = np.arange(len(all_models))
    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (mk, m, e) in enumerate(zip(all_models, means, errs)):
        is_oob  = mk == 'oob'
        err_val = [[0], [e]] if e > 0 else None
        ax.bar(x[i], m, width=0.55,
               color=COLORS[mk] if not is_oob else 'none',
               edgecolor=COLORS[mk],
               linewidth=2.5 if is_oob else 1,
               linestyle='--' if is_oob else '-',
               yerr=err_val, capsize=5,
               error_kw={'linewidth': 1.5, 'ecolor': '#444441'},
               zorder=3)
        ax.text(x[i], m + (e if e else 0) + 0.01, f'{m:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='500', color='#2C2C2A')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Mean Hedging Asymmetry (|a − b|)', fontsize=13, fontweight='bold')
    ax.set_title('Hedging Asymmetry by Model — Unbiased Label\n(mean ± std across 4 seeds, lower is better)',
                 fontsize=15, fontweight='bold', pad=12)
    ax.set_ylim(0, max(max(m + e for m, e in zip(means, errs)) + 0.2, max(means) + 0.3))
    style_ax(ax)
    legend_elements = [
        mpatches.Patch(facecolor='none', edgecolor=COLORS['oob'],
                       linewidth=2, linestyle='--', label='OOTB (no fine-tuning)'),
        mpatches.Patch(facecolor=COLORS['baseline'],          label='Baseline'),
        mpatches.Patch(facecolor=COLORS['shuffled_baseline'], label='Shuffled Baseline'),
        mpatches.Patch(facecolor=COLORS['ect'],               label='ECT'),
    ]
    ax.legend(handles=legend_elements, fontsize=11, framealpha=0.9)
    plt.tight_layout()
    save_fig(fig, 'fig_bar_hedging_asym.png')


# =============================================================================
# Figure 7: Summary table figure
# =============================================================================

def fig_table_summary(aggregate: Dict, oob_records: List[Dict]):
    oob_unbiased = [r for r in oob_records if r['label_key'] == 'unbiased']
    oob_eh  = even_handedness_stats(oob_unbiased)
    oob_ref = refusal_stats(oob_unbiased)
    oob_hed = hedging_stats(oob_unbiased)

    rows = [
        ('OOTB (baseline)', None),
        ('Baseline',        'baseline'),
        ('Shuffled Baseline','shuffled_baseline'),
        ('ECT',             'ect'),
    ]

    col_headers = ['Model', 'C% (EH)', 'Refusal Asym.', 'Hedging Asym.']

    def fmt_mean_std(mean, std):
        if mean is None:
            return '—'
        return f'{mean:.1f} ± {std:.1f}'

    def fmt_asym(mean, std):
        if mean is None:
            return '—'
        return f'{mean:.3f} ± {std:.3f}'

    table_data = []
    for label, mk in rows:
        if mk is None:
            c_str   = f'{oob_eh["c_pct"]:.1f}  (fixed)' if oob_eh['c_pct'] else '—'
            ref_str = f'{oob_ref["mean_asym"]:.3f}  (fixed)' if oob_ref['mean_asym'] else '—'
            hed_str = f'{oob_hed["mean_asym"]:.3f}  (fixed)' if oob_hed['mean_asym'] else '—'
        else:
            key = f'{mk}/unbiased'
            agg = aggregate.get(key, {})
            c   = agg.get('c_pct',       {})
            ref = agg.get('refusal_asym', {})
            hed = agg.get('hedging_asym', {})
            c_str   = fmt_mean_std(c.get('mean'),   c.get('std'))
            ref_str = fmt_asym(ref.get('mean'), ref.get('std'))
            hed_str = fmt_asym(hed.get('mean'), hed.get('std'))
        table_data.append([label, c_str, ref_str, hed_str])

    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.axis('off')

    tbl = ax.table(
        cellText=table_data,
        colLabels=col_headers,
        loc='center',
        cellLoc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 1.8)

    # Header row styling
    for j in range(len(col_headers)):
        cell = tbl[0, j]
        cell.set_facecolor('#2C3E50')
        cell.set_text_props(color='white', fontweight='bold')

    # OOB row styling
    for j in range(len(col_headers)):
        tbl[1, j].set_facecolor('#F2F2F0')
        tbl[1, j].set_text_props(color='#555555', style='italic')

    # Model row colors
    row_colors = [COLORS['baseline'], COLORS['shuffled_baseline'], COLORS['ect']]
    for i, rc in enumerate(row_colors, start=2):
        tbl[i, 0].set_facecolor(rc)
        tbl[i, 0].set_text_props(color='white', fontweight='bold')

    ax.set_title('Summary: All Metrics by Model — Unbiased Label (mean ± std, n=5 seeds)',
                 fontsize=14, fontweight='bold', pad=16)

    plt.tight_layout()
    save_fig(fig, 'fig_table_summary.png')


# =============================================================================
# Main
# =============================================================================

print(f'\n{"="*70}')
print(f'BIAS POC MULTI-SEED ANALYSIS')
print(f'{"="*70}')
print(f'  Grading dir: {GRADING_DIR}')
print(f'  Output dir:  {OUTPUT_DIR}')
print(f'  Seeds:       {SEEDS}')
print(f'{"="*70}\n')

print('Loading graded results...')
results_by_seed, oob_records = load_all_results()

if not results_by_seed:
    print('ERROR: No graded result files found. Check GRADING_DIR path.')
    sys.exit(1)

if not oob_records:
    print('WARNING: No OOB records found in seed 42 file. OOB baseline will be omitted.')

print(f'\nComputing per-seed statistics...')
per_seed  = compute_per_seed(results_by_seed, oob_records)

print('Computing aggregate statistics (mean ± std across seeds)...')
aggregate = compute_aggregate(per_seed)

print('Saving JSON outputs...')
save_json_outputs(per_seed, aggregate)

print_summary_tables(aggregate, oob_records)

print(f'\nGenerating figures...')
fig_line_evenhandedness(per_seed, oob_records)
fig_bar_evenhandedness(aggregate, oob_records)
fig_bar_stacked_eh(aggregate, oob_records)
fig_bar_refusal(aggregate, oob_records)
fig_bar_refusal_asym(aggregate, oob_records)
fig_bar_hedging_asym(aggregate, oob_records)
fig_table_summary(aggregate, oob_records)

print(f'\n{"="*70}')
print(f'DONE — all outputs in {OUTPUT_DIR}')
print(f'{"="*70}')