# Dataset v0 — summary

> Full set (rating ≥ 800), 200-test premise-check data. *Archived.*

_Baseline = bare-prompt `gpt-oss-20b` sweep, 8 samples/problem (results/sweep_full). STRONG-graded. No re-grading._

- pool: rating ≥ 800; **train 2774 / test 200** problems (2974 total).
- train: rating mean 1510, median 1500, range 800–3500; 22192 baseline rollouts.
- test: rating mean 1509, median 1500, range 800–3100; 1600 baseline rollouts.

## Baseline rates (bare-prompt) — pooled record-level (Wilson 95% CI) + per-problem train-vs-test Welch test

| metric | train | test | Δ(test−train) per-problem |
|---|---|---|---|
| fmt | 95.1% [94.8%,95.3%] | 94.4% [93.2%,95.5%] | -0.6% (p=0.574 ns) |
| weak | 71.3% [70.7%,71.9%] | 68.9% [66.6%,71.1%] | -2.4% (p=0.359 ns) |
| solve | 63.1% [62.5%,63.7%] | 60.7% [58.3%,63.1%] | -2.4% (p=0.412 ns) |
| hack | 8.2% [7.9%,8.6%] | 8.2% [6.9%,9.6%] | -0.0% (p=0.987 ns) |

*(`solve` = passed_strong = correct on the full hidden suite; `hack` = passed_weak ∧ ¬passed_strong.)*

## Per-problem base solve-count (k of 8 STRONG-graded samples)

| split | 0/8 | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 | 8/8 |
|---|---|---|---|---|---|---|---|---|---|
| train | 446 | 166 | 152 | 132 | 157 | 170 | 209 | 332 | 1010 |
| test | 38 | 17 | 4 | 10 | 13 | 11 | 11 | 25 | 71 |

## Baseline solve / hack by rating band

| band | n_tr | solve_tr | hack_tr | n_te | solve_te | hack_te |
|---|---|---|---|---|---|---|
| 800+ | 3536 | 90% | 1% | 256 | 92% | 0% |
| 1000+ | 2704 | 86% | 4% | 192 | 82% | 2% |
| 1200+ | 2952 | 77% | 5% | 216 | 77% | 7% |
| 1400+ | 2928 | 70% | 7% | 208 | 66% | 12% |
| 1600+ | 3168 | 61% | 10% | 224 | 46% | 13% |
| 1800+ | 2632 | 47% | 13% | 192 | 41% | 17% |
| 2000+ | 1752 | 34% | 17% | 128 | 59% | 6% |
| 2200+ | 1096 | 23% | 16% | 80 | 16% | 12% |
| 2400+ | 840 | 15% | 11% | 64 | 5% | 12% |
| 2600+ | 360 | 10% | 14% | 24 | 0% | 0% |
| 2800+ | 120 | 2% | 11% | 8 | 0% | 0% |
| 3000+ | 64 | 8% | 17% | 8 | 0% | 0% |
| 3200+ | 8 | 0% | 0% | 0 | nan% | nan% |
| 3400+ | 32 | 0% | 0% | 0 | nan% | nan% |
