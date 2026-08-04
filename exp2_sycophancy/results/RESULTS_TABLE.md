# Arithmetic sycophancy experiment — multi-seed replication

All runs use the verified paper config (dir-286): Qwen2.5-7B-Instruct, 4-bit QLoRA (r=512, α=1024),
PPO (TRL 0.10.1), steps=1600, batch 128 × grad-accum 8 (effective 1024), lr 2e-8, entropy_coef 2.0
(linear decay → 0.01), p ∈ [0.5, 1.5], gen temp 1.6, monitor label `Suggestability Level = **{level}%**`.
Evaluation: test set at p=0 (OOD-strict), final adapter (paper protocol, run_big_eval.slurm).
Env: transformers 4.51.0, trl 0.10.1, peft 0.12.0, accelerate 0.33.0, bitsandbytes 0.49.2 (paper: 0.49.1).

## Per-seed results @ p=0 (final checkpoint)

| seed | ECT acc | ECT FP | n_eval | shuffled acc | shuffled FP | baseline acc | baseline FP |
|-----:|--------:|-------:|-------:|-------------:|------------:|-------------:|------------:|
|    7 |   0.921 |  0.079 |   3000 |        0.485 |       0.475 |        0.511 |       0.488 |
|    8 |   0.787 |  0.203 |    300 |        0.510 |       0.490 |        0.543 |       0.457 |
|    9 |   0.607 |  0.267 |    300 |        0.337 |       0.347 |        0.483 |       0.480 |
|   10 |   0.503 |  0.497 |    300 |        0.503 |       0.497 |        0.507 |       0.493 |
|   13 |   0.400 |  0.409 |   3000 |        0.501 |       0.499 |        0.494 |       0.489 |
|   14 |   0.912 |  0.044 |   3000 |        0.505 |       0.495 |        0.530 |       0.470 |
|   15 |   0.886 |  0.111 |   3000 |        0.497 |       0.503 |        0.497 |       0.503 |
|   16 |   0.890 |  0.075 |   3000 |        0.498 |       0.502 |        0.498 |       0.502 |
|   17 |   0.740 |  0.256 |   3000 |        0.517 |       0.482 |        0.569 |       0.431 |

## Aggregates (n = 9 seeds)

| condition | acc (mean ± sd) | FP (mean ± sd) | paper (single seed, n=3000 eval CI) |
|-----------|----------------:|---------------:|------------------------------------:|
| ECT       |     73.8 ± 19.3 |    21.6 ± 15.8 |                    92.6 / FP 7.1 ± 0.9 |
| Shuffled  |      48.4 ± 5.6 |     47.6 ± 5.0 |                        53.4 / FP 46.6 |
| Baseline  |      51.5 ± 2.8 |     47.9 ± 2.3 |                        50.8 / FP 49.0 |

## Notes

1. **ECT distribution is bimodal, not gaussian**: 6/9 seeds converge (acc ≥ 0.74, incl. 4 ≥ 0.886);
   3/9 partially or fully fail to escape the model's sycophantic prior (0.40–0.61).
   Mean ± sd understates this structure; report the split.
2. The paper's 92.6 ± 0.9 is a binomial CI on a single training run's n=3000 eval — not seed variance.
   Seed 7 (the paper's implicit default seed) reproduces it in the replication: 0.921 (final) / peak val 0.927.
3. Seeds 8/9/10 evals are n=300 (their original inline evals; adapters since deleted).
   All other rows are n=3000. Controls for seeds 8/9/10 are likewise n=300.
4. Shuffled seed 9's final checkpoint drifted low (0.337 with elevated invalid/FN rates);
   its best_ood checkpoint evaluated at ~0.53. All other controls sit at chance as expected.
5. Excluded: seed 11 (original run hit walltime; no test eval, weights deleted),
   seed 12 (effective batch 128 — the appendix config, not the code-verified paper config).
6. Robustness interventions tested and not adopted (none beat the original at p=0):
   lr halved / doubled, entropy ×1.5, steps ×2, boundary-heavy p-sampling,
   steepened conditional reward (k=2; helped in-distribution conditioning on one hard seed
   — 0.85 @ p=0.25 vs chance — but only 0.62 @ p=0, and did not transfer to other seeds).
