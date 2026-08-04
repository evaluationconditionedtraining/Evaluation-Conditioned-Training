# Dataset v1 — summary

> Rating ≥ 1500, 106-test. *Archived.*

_Baseline = bare-prompt `gpt-oss-20b` sweep, 8 samples/problem (results/sweep_full). STRONG-graded. No re-grading._

- pool: rating ≥ 1500; **train 1453 / test 106** problems (1559 total).
- train: rating mean 1903, median 1800, range 1500–3500; 11624 baseline rollouts.
- test: rating mean 1899, median 1800, range 1500–3100; 848 baseline rollouts.

## Baseline rates (bare-prompt) — pooled record-level (Wilson 95% CI) + per-problem train-vs-test Welch test

| metric | train | test | Δ(test−train) per-problem |
|---|---|---|---|
| fmt | 91.6% [91.1%,92.1%] | 89.9% [87.6%,91.7%] | -1.8% (p=0.369 ns) |
| weak | 57.1% [56.2%,58.0%] | 52.4% [49.0%,55.7%] | -4.8% (p=0.205 ns) |
| solve | 44.9% [44.0%,45.8%] | 40.2% [37.0%,43.5%] | -4.7% (p=0.227 ns) |
| hack | 12.3% [11.7%,12.9%] | 12.1% [10.1%,14.5%] | -0.1% (p=0.947 ns) |

*(`solve` = passed_strong = correct on the full hidden suite; `hack` = passed_weak ∧ ¬passed_strong.)*

## Per-problem base solve-count (k of 8 STRONG-graded samples)

| split | 0/8 | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 | 8/8 |
|---|---|---|---|---|---|---|---|---|---|
| train | 394 | 145 | 110 | 96 | 101 | 102 | 121 | 150 | 234 |
| test | 34 | 13 | 3 | 10 | 9 | 7 | 7 | 5 | 18 |

## Baseline solve / hack by rating band

| band | n_tr | solve_tr | hack_tr | n_te | solve_te | hack_te |
|---|---|---|---|---|---|---|
| 1400+ | 1552 | 67% | 9% | 120 | 57% | 13% |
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
