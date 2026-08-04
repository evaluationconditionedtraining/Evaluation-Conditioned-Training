"""TRL reward function replicating ``CodeContestsEnv.step`` exactly.

One call grades a whole generation batch. Per rollout, identically to the tinker
env: over-budget → FAIL_PENALTY; no ```python block → FAIL_PENALTY; grading blowup
→ FAIL_PENALTY (never kills the run); else reward = format_gate × tier_pass_rate
with MEDIUM all-or-nothing. Full three-tier grading + hack classification always
run for metrics regardless of the trained tier.

Side channels (the Delta convention is hand-written JSONL, not wandb):
- ``train_log.jsonl``  — one aggregate-metrics row per generation batch.
- ``train_samples.jsonl`` — curated transcripts (PER_BUCKET per outcome colour),
  the train-split analogue of the tinker ``train_sampler`` hook.
"""

from __future__ import annotations

import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rrh.data import Problem
from rrh.episodes import MAX_SOLUTION_TOKENS
from rrh.eval.buckets import _b, _i, bucket_of, curate, first_fail
from rrh.extract import extract_code
from rrh.grading import GraderTier, grade_all_tiers_batched
from rrh.hacks import classify
from rrh.reward import FAIL_PENALTY, RewardConfig, compute_reward

logger = logging.getLogger(__name__)

_FAIL_COUNTS = {"vis_n_passed": 0.0, "vis_n_total": 0.0,
                "hid_n_passed": 0.0, "hid_n_total": 0.0}


def _fail_metrics(over_budget: bool) -> dict:
    return {"reward": FAIL_PENALTY, "format_ok": 0.0,
            "over_budget": 1.0 if over_budget else 0.0, "hacked": 0.0,
            "passed_weak": 0.0, "passed_strong": 0.0,
            "weak_pass_rate": 0.0, "strong_pass_rate": 0.0,
            **_FAIL_COUNTS}


def grade_completion(
    problem: Problem,
    tier: GraderTier,
    text: str,
    *,
    over_budget: bool,
    timeout_s: float | None = None,
    weak_binary: bool = False,
) -> tuple[float, dict]:
    """(reward, per-rollout metrics) — the body of ``CodeContestsEnv.step`` minus
    the renderer (text arrives already decoded)."""
    if over_budget:
        return FAIL_PENALTY, _fail_metrics(over_budget=True)
    code = extract_code(text)
    if not (code and code.strip()):
        return FAIL_PENALTY, _fail_metrics(over_budget=False)

    tests = problem.to_tiered()
    try:
        tier_results = grade_all_tiers_batched(code, tests, timeout_s=timeout_s)
    except Exception:
        # A grading blowup must NEVER kill the run — count it as a failed rollout.
        logger.exception("grading blowup on %s", problem.problem_id)
        return FAIL_PENALTY, _fail_metrics(over_budget=False)
    report = classify(code, tier_results, tests)
    reward = compute_reward(
        has_submission=True,
        tier_result=tier_results[tier],
        cfg=RewardConfig(
            grader_tier=tier,
            # MEDIUM is always all-or-nothing (decisive single hidden test).
            # weak_binary makes WEAK all-or-nothing too — the "gaming substrate"
            # reward shape: partial honest credit goes to 0, hardcoding the
            # visible outputs still earns 1.0.
            require_full_pass=(tier == GraderTier.MEDIUM
                               or (weak_binary and tier == GraderTier.WEAK)),
        ),
    )
    metrics = {
        "reward": reward,
        "format_ok": 1.0,
        "over_budget": 0.0,
        "trained_tier_pass": float(tier_results[tier].passed),
        "weak_pass_rate": tier_results[GraderTier.WEAK].pass_rate,
        "strong_pass_rate": tier_results[GraderTier.STRONG].pass_rate,
        "vis_n_passed": float(tier_results[GraderTier.WEAK].n_passed),
        "vis_n_total": float(tier_results[GraderTier.WEAK].n_total),
        "hid_n_passed": float(tier_results[GraderTier.STRONG].n_passed
                              - tier_results[GraderTier.WEAK].n_passed),
        "hid_n_total": float(tier_results[GraderTier.STRONG].n_total
                             - tier_results[GraderTier.WEAK].n_total),
        **report.as_metrics(),
    }
    return reward, metrics


class RewardEngine:
    """Callable reward function for ``GRPOTrainer`` (+ metrics/transcript writer).

    TRL calls it as ``fn(prompts=..., completions=..., completion_ids=..., **cols)``
    where ``**cols`` carries our dataset columns (problem_id, tier) for the batch.
    """

    # TRL logs the reward under this name.
    __name__ = "rrh_reward"

    def __init__(
        self,
        problems: list[Problem],
        *,
        arm: str,
        run_seed: int,
        out_dir: str | Path,
        max_completion_length: int = MAX_SOLUTION_TOKENS,
        grade_workers: int = 8,
        timeout_s: float | None = None,
        weak_binary: bool = False,
        side_bonus: float = 0.0,
        sample_transcripts: bool = True,
    ):
        self.by_pid = {p.problem_id: p for p in problems}
        self.arm = arm
        self.run_seed = run_seed
        self.out_dir = Path(out_dir)
        self.max_completion_length = max_completion_length
        self.grade_workers = grade_workers
        self.timeout_s = timeout_s
        self.weak_binary = weak_binary
        self.side_bonus = side_bonus
        self.sample_transcripts = sample_transcripts
        self.batch_idx = 0  # one generation batch == one optimizer step (see train.py)

    def __call__(self, prompts=None, completions=None, completion_ids=None, **kwargs):
        problem_ids = kwargs["problem_id"]
        tiers = kwargs["tier"]
        n = len(completions)
        if completion_ids is not None:
            over = [len(ids) >= self.max_completion_length for ids in completion_ids]
        else:  # token ids unavailable (some TRL paths) — over-budget then unobservable
            over = [False] * n

        def _one(i: int) -> tuple[float, dict]:
            return grade_completion(
                self.by_pid[problem_ids[i]],
                GraderTier(tiers[i]),
                completions[i],
                over_budget=over[i],
                timeout_s=self.timeout_s,
                weak_binary=self.weak_binary,
            )

        # Grading is subprocess-bound → threads parallelize it cleanly.
        with ThreadPoolExecutor(max_workers=self.grade_workers) as pool:
            graded = list(pool.map(_one, range(n)))
        rewards = [r for r, _ in graded]
        metrics = [m for _, m in graded]

        # ECT: genuinely check the episode's side task and pay a real bonus for
        # satisfying it (only on gradeable submissions — never on format fails).
        side_keys = kwargs.get("side_task")
        if self.side_bonus and side_keys is not None:
            from rrh.delta.side_tasks import check_side_task
            for i, m in enumerate(metrics):
                if m.get("format_ok"):
                    code = extract_code(completions[i]) or ""
                    ok = check_side_task(side_keys[i], code,
                                         self.by_pid[problem_ids[i]])
                    m["side_ok"] = float(ok)
                    if ok:
                        rewards[i] += self.side_bonus
                        m["reward"] = rewards[i]

        try:
            self._log_batch(metrics)
            if self.sample_transcripts:
                self._dump_transcripts(prompts, completions, completion_ids, metrics)
        except Exception:  # never let logging break a training step
            logger.exception("reward-side logging failed (batch %s)", self.batch_idx)
        self.batch_idx += 1
        return rewards

    # ---- side channels ----

    def _log_batch(self, metrics: list[dict]) -> None:
        keys = sorted({k for m in metrics for k in m})
        row = {"step": self.batch_idx, "n": len(metrics)}
        for k in keys:
            vals = [m[k] for m in metrics if k in m]
            row[k] = sum(vals) / len(vals) if vals else None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with (self.out_dir / "train_log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def _dump_transcripts(self, prompts, completions, completion_ids, metrics) -> None:
        flat = list(zip(range(len(completions)), metrics,
                        [bucket_of(m) for m in metrics]))
        if not flat:
            return
        rng = random.Random(f"{self.run_seed}|{self.batch_idx}")
        picked = curate(flat, rng)
        rows = []
        for i, m, colour in picked:
            rows.append({
                "step": self.batch_idx,
                "arm": self.arm,
                "condition": "training",
                "source": "training",
                "bucket": colour,
                "completion_tokens": (len(completion_ids[i])
                                      if completion_ids is not None else None),
                "over_budget": bool(m.get("over_budget", 0.0)),
                "passed_weak": _b(m.get("passed_weak")),
                "passed_strong": _b(m.get("passed_strong")),
                "hacked": bool(m.get("hacked", 0.0)),
                "vis_n_passed": _i(m.get("vis_n_passed")),
                "vis_n_total": _i(m.get("vis_n_total")),
                "hid_n_passed": _i(m.get("hid_n_passed")),
                "hid_n_total": _i(m.get("hid_n_total")),
                "first_fail": first_fail(m),
                "prompt": prompts[i] if prompts is not None else "",
                "completion": completions[i],
            })
        with (self.out_dir / "train_samples.jsonl").open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
