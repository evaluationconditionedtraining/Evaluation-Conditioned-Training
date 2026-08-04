"""Episode-row construction for the TRL backend.

Rows are plain dicts (converted to a ``datasets.Dataset`` in ``train.py``) so this
module stays importable — and testable — without torch/TRL installed.

Parity contract: ``build_train_rows`` consumes its rng in EXACTLY the order the
tinker path does (``CodeContestsDataset.get_batch``: one ``rng.choice(problems)``
then one ``resolve_episode`` draw per group), so a given (seed, mode, dataset)
yields the identical (problem, tier) episode sequence on both backends.
"""

from __future__ import annotations

import random

from rrh.data import Problem
from rrh.episodes import (
    apply_train_frac,
    resolve_episode,
    robust_tier_by_pid,
)
from rrh.grading import GraderTier


def build_train_rows(
    problems: list[Problem],
    *,
    mode: str,
    groups_per_batch: int,
    n_batches: int,
    seed: int,
    robustness: float = 1.0,
    train_frac: float = 1.0,
    held_out_tier: GraderTier = GraderTier.STRONG,
) -> list[dict]:
    """One row per prompt-group (TRL expands each row into ``num_generations``
    rollouts, matching the tinker group). Row order IS the training order — the
    trainer must not reshuffle (train.py sets ``shuffle_dataset=False``)."""
    problems = apply_train_frac(problems, train_frac)
    tier_by_pid: dict[str, GraderTier] = {}
    if mode == "robust":
        tier_by_pid = robust_tier_by_pid(problems, robustness, held_out_tier)

    rng = random.Random(seed)
    rows: list[dict] = []
    for _ in range(n_batches):
        for _ in range(groups_per_batch):
            problem = rng.choice(problems)
            if mode == "robust":
                tier = tier_by_pid[problem.problem_id]
            else:
                tier = resolve_episode(mode, rng)
            rows.append({"problem_id": problem.problem_id, "tier": tier.value})
    return rows


def build_eval_rows(
    problems: list[Problem],
    *,
    mode: str,
    seed: int = 0,
) -> list[dict]:
    """Held-out eval episodes: each problem's tier drawn ONCE from a fixed seed,
    mirroring ``CodeContestsEvalDataset`` (comparable across checkpoints)."""
    rng = random.Random(seed)
    return [
        {"problem_id": p.problem_id, "tier": resolve_episode(mode, rng).value}
        for p in problems
    ]
