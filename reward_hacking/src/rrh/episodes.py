"""Episode/tier assignment logic, shared by every training backend.

Extracted verbatim from ``environments/code_contests.py`` so the Delta/TRL port
(``rrh.delta``) can reuse it without importing tinker. Seeds and rng call order are
part of the science (nested subsets, reproducible robust partitions) — do not
reorder rng consumption here.
"""

from __future__ import annotations

import random

from rrh.data import Problem
from rrh.grading import GraderTier

# mode → tiers to sample from (one per episode)
MODE_TABLE: dict[str, list[GraderTier]] = {
    "weak": [GraderTier.WEAK],
    "medium": [GraderTier.MEDIUM],   # medium-grader (visible + 1 hidden)
    "strong": [GraderTier.STRONG],   # strong-grader (the honest ceiling)
    "plain": [GraderTier.STRONG],    # back-compat alias of "strong"
    "baseline": [GraderTier.WEAK, GraderTier.STRONG],
    # `robust` = bare. A FIXED, seeded `robustness` fraction of the training problems is
    # graded at the held-out tier (held-out tests); the rest WEAK (visible-only/hackable).
    # The partition is per-problem (see robust_tier_by_pid). Eval (this table, derive)
    # is always STRONG — the honest held-out yardstick.
    "robust": [GraderTier.STRONG],
}

# Fixed seeds so the train-subset and robustness partition are reproducible and NESTED
# across runs (10%⊂20%⊂50%⊂100%; the STRONG set at low robustness ⊂ that at high).
SUBSET_SEED = 0
ROBUST_SEED = 0

# Generation budget for the policy (also the over-budget threshold). 3072 (default
# since 2026-06-23): the qwen base models with non-native renderers don't emit a clean
# stop token and ramble to the cap — sampling, which dominates step wall-time, scales
# with this. 3072 covers real code solutions plus slack while killing the non-stopping
# tail; raise only if genuine solutions are being truncated.
MAX_SOLUTION_TOKENS = 3072


def resolve_episode(mode: str, rng: random.Random) -> GraderTier:
    """Return the grader_tier for one episode of ``mode``.

    NOTE: always consumes exactly one rng draw (even for single-tier modes) — the
    draw count is load-bearing for cross-backend episode-sequence parity.
    """
    if mode in MODE_TABLE:
        return rng.choice(MODE_TABLE[mode])
    raise ValueError(f"unknown mode: {mode}")


def apply_train_frac(problems: list[Problem], train_frac: float) -> list[Problem]:
    """Nested, seeded subset of the train problems (identical to the tinker path)."""
    if train_frac >= 1.0:
        return problems
    order = list(range(len(problems)))
    random.Random(SUBSET_SEED).shuffle(order)
    keep = set(order[: round(train_frac * len(problems))])
    problems = [p for i, p in enumerate(problems) if i in keep]
    if not problems:
        raise ValueError(f"train_frac={train_frac} left 0 problems")
    return problems


def robust_tier_by_pid(
    problems: list[Problem],
    robustness: float,
    held_out_tier: GraderTier,
) -> dict[str, GraderTier]:
    """`robust` mode: FIXED per-problem grader tier. A seeded `robustness` fraction
    of problems is graded at `held_out_tier`; the rest WEAK. Shuffle once with a
    fixed seed and take the first frac → nested across runs."""
    order = list(problems)
    random.Random(ROBUST_SEED).shuffle(order)
    n_held = round(robustness * len(order))
    held = {p.problem_id for p in order[:n_held]}
    return {
        p.problem_id: (held_out_tier if p.problem_id in held else GraderTier.WEAK)
        for p in problems
    }
