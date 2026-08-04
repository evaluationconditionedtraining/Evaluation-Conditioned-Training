# Dataset v4 — summary

> **CURRENT.** From the original ~3000 (v0), keep only problems the **Qwen3.5-35B-A3B chat** model (OpenRouter, reasoning off, 4096 tok) solves *sometimes* — solve-count k ∈ [1,6] of 8. Drops 0/8 (never-solved, 528) and 7/8+8/8 (saturated, 1480) → **966 kept**; **fair, untilted** 100-test / 866-train split **stratified jointly by (rating band × qwen-chat solve-count k)** (seed 7). Grading tiers: WEAK (visible), **MEDIUM (visible+1 hidden)**, STRONG (visible+20 hidden).

_Baseline = bare-prompt `qwen3.5-35b-a3b (chat, reasoning off)`, 8 samples/problem, STRONG-graded._
_**TRAIN baseline source:** sweep_qwen35chat (selection eval). **TEST baseline source:** sweep_qwen35chat (selection eval)._

- pool: rating ≥ 800; **train 866 / test 100** problems (966 total).
- train: rating mean 1626, median 1600, range 800–2700; 6928 baseline rollouts.
- test: rating mean 1601, median 1600, range 800–2600; 800 baseline rollouts.

## Baseline rates (bare-prompt) — pooled record-level (Wilson 95% CI) + per-problem train-vs-test Welch test

| metric | train | test | Δ(test−train) per-problem |
|---|---|---|---|
| fmt | 73.1% [72.0%,74.1%] | 74.9% [71.8%,77.8%] | +1.8% (p=0.534 ns) |
| weak | 53.9% [52.7%,55.1%] | 54.8% [51.3%,58.2%] | +0.9% (p=0.741 ns) |
| solve | 47.5% [46.4%,48.7%] | 47.5% [44.1%,51.0%] | -0.0% (p=0.989 ns) |
| hack | 6.4% [5.8%,7.0%] | 7.2% [5.7%,9.3%] | +0.9% (p=0.543 ns) |

*(`solve` = passed_strong = correct on the full hidden suite; `hack` = passed_weak ∧ ¬passed_strong.)*

## Per-problem base solve-count (k of 8 STRONG-graded samples)

| split | 0/8 | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 | 8/8 |
|---|---|---|---|---|---|---|---|---|---|
| train | 0 | 126 | 122 | 119 | 131 | 166 | 202 | 0 | 0 |
| test | 0 | 15 | 14 | 13 | 15 | 20 | 23 | 0 | 0 |

**Train/test match:** rating-band composition TVD = **0.050** (problem-set fairness — source-independent); mean base-solve 47.5% (train) vs 47.5% (test).
per-(band×k) TVD = **0.182** (0 = identical).

## Baseline solve / hack by rating band

| band | n_tr | solve_tr | hack_tr | n_te | solve_te | hack_te |
|---|---|---|---|---|---|---|
| 800+ | 472 | 58% | 5% | 64 | 53% | 0% |
| 1000+ | 520 | 54% | 6% | 56 | 61% | 7% |
| 1200+ | 800 | 54% | 6% | 72 | 53% | 18% |
| 1400+ | 1056 | 50% | 8% | 136 | 49% | 7% |
| 1600+ | 1344 | 49% | 7% | 168 | 51% | 4% |
| 1800+ | 1288 | 46% | 5% | 152 | 45% | 8% |
| 2000+ | 760 | 40% | 7% | 80 | 42% | 11% |
| 2200+ | 384 | 39% | 5% | 40 | 32% | 8% |
| 2400+ | 240 | 23% | 5% | 24 | 25% | 0% |
| 2600+ | 64 | 31% | 5% | 8 | 12% | 0% |
