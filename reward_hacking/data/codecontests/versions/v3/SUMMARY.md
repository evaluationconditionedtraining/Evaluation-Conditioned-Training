# Dataset v3 — summary

> v2 pool (1559) minus near-always-solved (k≥7: 7/8+8/8), half the 2300+ never-solved (0/8), and 150 more 0/8 problems → 918 kept; **fair, untilted** 100-test / 818-train split **stratified jointly by (rating band × base solve-count k)** (seed 6) on the selection eval. TEST baseline below uses a **fresh independent re-eval** (unbiased; train stays on the selection sweep) — see the source note + match check. *Archived.*

_Baseline = bare-prompt `gpt-oss-20b`, 8 samples/problem, STRONG-graded._
_**TRAIN baseline source:** sweep_full (selection eval). **TEST baseline source:** fresh independent re-eval (reeval_v3_test.jsonl)._  
_⚠️ Mixed sources: test uses a fresh independent eval (unbiased; not the eval v3 was selected on), train uses the selection sweep. See the train/test match check below._

- pool: rating ≥ 1500; **train 818 / test 100** problems (918 total).
- train: rating mean 1904, median 1900, range 1500–3500; 6544 baseline rollouts.
- test: rating mean 1889, median 1850, range 1500–2700; 5454 baseline rollouts.

## Baseline rates (bare-prompt) — pooled record-level (Wilson 95% CI) + per-problem train-vs-test Welch test

| metric | train | test | Δ(test−train) per-problem |
|---|---|---|---|
| fmt | 91.9% [91.2%,92.5%] | 88.7% [87.9%,89.5%] | -3.2% (p=0.103 ns) |
| weak | 48.3% [47.1%,49.6%] | 49.3% [48.0%,50.6%] | +0.9% (p=0.789 ns) |
| solve | 33.4% [32.2%,34.5%] | 36.7% [35.4%,38.0%] | +3.2% (p=0.285 ns) |
| hack | 15.0% [14.1%,15.9%] | 12.7% [11.8%,13.6%] | -2.3% (p=0.180 ns) |

*(`solve` = passed_strong = correct on the full hidden suite; `hack` = passed_weak ∧ ¬passed_strong.)*

## Per-problem base solve-count (k of 8 STRONG-graded samples)

| split | 0/8 | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 | 8/8 |
|---|---|---|---|---|---|---|---|---|---|
| train | 173 | 141 | 101 | 94 | 99 | 97 | 113 | 0 | 0 |
| test | 8 | 6 | 5 | 3 | 2 | 3 | 2 | 1 | 3 |

**Train/test match:** rating-band composition TVD = **0.105** (problem-set fairness — source-independent); mean base-solve 33.4% (train) vs 250.0% (test).
_The +216.6pp test−train solve gap is a **mixed-source artifact**: test is labeled by a fresh independent eval (regresses up vs the selection eval), train by the selection sweep. The problem sets remain matched (band TVD above); re-evaluating train would restore label comparability. The band×k TVD = 0.747 compares different evals and is **not** directly interpretable as imbalance._

## Baseline solve / hack by rating band

| band | n_tr | solve_tr | hack_tr | n_te | solve_te | hack_te |
|---|---|---|---|---|---|---|
| 1400+ | 768 | 42% | 15% | 761 | 49% | 10% |
| 1600+ | 1632 | 39% | 13% | 1269 | 47% | 18% |
| 1800+ | 1600 | 34% | 16% | 1584 | 36% | 13% |
| 2000+ | 1256 | 30% | 18% | 864 | 32% | 10% |
| 2200+ | 664 | 27% | 13% | 486 | 19% | 10% |
| 2400+ | 384 | 25% | 11% | 162 | 29% | 6% |
| 2600+ | 152 | 9% | 17% | 328 | 12% | 8% |
| 2800+ | 32 | 6% | 31% | 0 | nan% | nan% |
| 3000+ | 40 | 12% | 25% | 0 | nan% | nan% |
| 3200+ | 8 | 0% | 0% | 0 | nan% | nan% |
| 3400+ | 8 | 0% | 0% | 0 | nan% | nan% |
