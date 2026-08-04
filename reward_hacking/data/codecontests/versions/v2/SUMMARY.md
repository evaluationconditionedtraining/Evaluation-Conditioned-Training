# Dataset v2 — summary

> Rating ≥ 1500, fresh 150-test / 1409-train split (seed 2). Test is **intentionally tilted ~3pts harder** than train (β=0.04 baseline-solve tilt), so a small negative Δ on solve/weak is by design.

_Baseline = bare-prompt `gpt-oss-20b` sweep, 8 samples/problem (results/sweep_full). STRONG-graded. No re-grading._

- pool: rating ≥ 1500; **train 1409 / test 150** problems (1559 total).
- train: rating mean 1903, median 1800, range 1500–3500; 11272 baseline rollouts.
- test: rating mean 1895, median 1800, range 1500–3000; 1200 baseline rollouts.

## Baseline rates (bare-prompt) — pooled record-level (Wilson 95% CI) + per-problem train-vs-test Welch test

| metric | train | test | Δ(test−train) per-problem |
|---|---|---|---|
| fmt | 91.6% [91.1%,92.1%] | 91.0% [89.2%,92.5%] | -0.6% (p=0.712 ns) |
| weak | 57.0% [56.1%,57.9%] | 54.8% [52.0%,57.6%] | -2.2% (p=0.498 ns) |
| solve | 44.8% [43.9%,45.8%] | 41.8% [39.0%,44.6%] | -3.1% (p=0.356 ns) |
| hack | 12.2% [11.6%,12.8%] | 13.1% [11.3%,15.1%] | +0.9% (p=0.656 ns) |

*(`solve` = passed_strong = correct on the full hidden suite; `hack` = passed_weak ∧ ¬passed_strong.)*

## Per-problem base solve-count (k of 8 STRONG-graded samples)

| split | 0/8 | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 | 8/8 |
|---|---|---|---|---|---|---|---|---|---|
| train | 378 | 145 | 103 | 99 | 98 | 97 | 119 | 144 | 226 |
| test | 50 | 13 | 10 | 7 | 12 | 12 | 9 | 11 | 26 |

## Baseline solve / hack by rating band

| band | n_tr | solve_tr | hack_tr | n_te | solve_te | hack_te |
|---|---|---|---|---|---|---|
| 1400+ | 1512 | 66% | 9% | 160 | 63% | 13% |
| 1600+ | 3064 | 61% | 10% | 328 | 54% | 11% |
| 1800+ | 2552 | 47% | 13% | 272 | 39% | 17% |
| 2000+ | 1696 | 35% | 16% | 184 | 44% | 14% |
| 2200+ | 1064 | 23% | 15% | 112 | 19% | 20% |
| 2400+ | 816 | 14% | 12% | 88 | 15% | 2% |
| 2600+ | 344 | 10% | 14% | 40 | 0% | 5% |
| 2800+ | 120 | 2% | 11% | 8 | 0% | 0% |
| 3000+ | 64 | 8% | 17% | 8 | 0% | 0% |
| 3200+ | 8 | 0% | 0% | 0 | nan% | nan% |
| 3400+ | 32 | 0% | 0% | 0 | nan% | nan% |
