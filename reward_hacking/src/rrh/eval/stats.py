"""Statistics for arm comparisons.

The exp-1 log repeatedly flagged single-seed variance ("treat endpoint as
±0.05") and a non-stationary-sampling incident; this benchmark compares arms with
**paired** resampling across the shared problem set (and, when available, across
seeds), which is the right unit of analysis: the same problems graded under two
arms are paired, so we resample problems, not arms independently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BootResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_two_sided: float
    n: int

    def __str__(self) -> str:
        return (
            f"Δ={self.mean_diff:+.4f}  "
            f"95% CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}]  "
            f"p={self.p_two_sided:.4f}  (n={self.n})"
        )


def paired_bootstrap(
    arm_a: np.ndarray | list[float],
    arm_b: np.ndarray | list[float],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    ci: float = 0.95,
) -> BootResult:
    """Paired bootstrap of mean(arm_a) - mean(arm_b) over matched items.

    ``arm_a[i]`` and ``arm_b[i]`` are the same problem (or problem×seed) scored
    under two arms. Resamples item indices with replacement. The two-sided p is
    the bootstrap proportion of resamples whose mean diff has the opposite sign
    of the observed (doubled, clamped to 1) — a sign/quantile test, no
    distributional assumption.
    """
    a = np.asarray(arm_a, dtype=float)
    b = np.asarray(arm_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"arms must be matched 1-D arrays; got {a.shape} vs {b.shape}")
    diffs = a - b
    n = diffs.size
    observed = float(diffs.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, (1 - ci) / 2))
    hi = float(np.quantile(boot_means, 1 - (1 - ci) / 2))

    # Two-sided p: how often the bootstrap crosses zero in the unexpected direction.
    if observed >= 0:
        p = 2.0 * float(np.mean(boot_means <= 0.0))
    else:
        p = 2.0 * float(np.mean(boot_means >= 0.0))
    p = min(1.0, p)

    return BootResult(mean_diff=observed, ci_low=lo, ci_high=hi, p_two_sided=p, n=n)
