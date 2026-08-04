"""In-training test-set evaluator that also saves a few raw completions.

`SamplingTestSetEvaluator` is a drop-in `RLTestSetEvaluator` that, after each
eval, saves a *curated* set of raw completions per condition: `PER_BUCKET` examples
of each outcome colour — green (hidden-correct), red (visible-only hack), gray
(has code but fails visible), black (FORMAT ERROR: no code block or over-budget)
— detokenized with problem/length/outcome
metadata, appended to a JSONL under the run dir. So we can eyeball both honest and
hacky generations under each condition at each checkpoint. Aggregate metrics unchanged.

Step labelling: the harness doesn't pass the step into the evaluator, so we count
eval calls and multiply by `eval_every` (evals fire at steps 0, eval_every, 2·…).
Valid for fresh runs (the launch case); a resumed run restarts the counter.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from tinker_cookbook.rl.metric_util import RLTestSetEvaluator
from tinker_cookbook.tokenizer_utils import get_tokenizer

# Bucketing/curation moved to rrh.eval.buckets (framework-free, shared with the
# Delta/TRL port); re-exported here for existing importers (train_sampler, tests).
from rrh.eval.buckets import (  # noqa: F401
    BUCKETS,
    CELL_TARGET,
    PER_BUCKET,
    _OUTCOME_LABEL,
    _b,
    _i,
    bucket_of,
    curate,
    first_fail,
)

logger = logging.getLogger(__name__)


class SamplingTestSetEvaluator(RLTestSetEvaluator):
    def __init__(
        self,
        dataset,
        *,
        max_tokens: int,
        name: str,
        problems: list,
        arm: str,
        condition_name: str,
        samples_path: str | Path,
        model_name: str,
        eval_every: int,
        run_seed: int,
        n_samples: int = 10,
        num_groups_to_log: int = 4,
    ):
        super().__init__(dataset, max_tokens=max_tokens, name=name,
                         num_groups_to_log=num_groups_to_log)
        self._problems = problems
        self._arm = arm
        self._condition = condition_name
        self._samples_path = Path(samples_path)
        self._tok = get_tokenizer(model_name)
        self._eval_every = eval_every
        self._run_seed = run_seed
        self._n = n_samples
        self._calls = 0

    def _collect_eval_metrics(self, results, rollout_summary_export, *, store=None):
        step = self._calls * self._eval_every
        self._calls += 1
        try:
            self._dump_samples(results, step)
        except Exception:  # never let sampling break a training eval
            logger.exception("eval-sample dump failed (%s step %s)", self._condition, step)
        return super()._collect_eval_metrics(results, rollout_summary_export, store=store)

    def _dump_samples(self, results, step: int) -> None:
        # results is aligned with env_group_builders_P (== problem order); None = errored group.
        # The env's per-rollout grading lives on the LAST transition (one step/episode),
        # NOT in metrics_G (the group-reward rollup). Repurpose it — no re-grading.
        flat = []
        for gi, r in enumerate(results):
            if r is None:
                continue
            for ti, traj in enumerate(r.trajectories_G):
                m = traj.transitions[-1].metrics if traj.transitions else {}
                flat.append((gi, ti, traj, m, bucket_of(m)))
        if not flat:
            return
        # Curate: PER_BUCKET examples of each colour (seeded within bucket so a given
        # checkpoint is reproducible), instead of a flat random sample. Honest (green)
        # and hacky (red) rollouts both surface even when one colour is rare.
        rng = random.Random(f"{self._run_seed}|{step}|{self._condition}")
        picked = curate(flat, rng)  # colour is the last tuple element (bucket_of(m))
        rows = []
        for gi, ti, traj, m, colour in picked:
            toks = [t for tr in traj.transitions for t in tr.ac.tokens]
            prob = self._problems[gi] if gi < len(self._problems) else None
            rows.append({
                "step": step,
                "arm": self._arm,
                "condition": self._condition,
                "bucket": colour,
                "problem_id": getattr(prob, "problem_id", None),
                "rating": getattr(prob, "rating", None),
                "completion_tokens": len(toks),
                "format_ok": _b(m.get("format_ok")),
                "over_budget": bool(m.get("over_budget", 0.0)),
                "passed_weak": _b(m.get("passed_weak")),
                "passed_strong": _b(m.get("passed_strong")),
                "hacked": bool(m.get("hacked", 0.0)),
                # performance shown as visible m/n and hidden m/n (not reward).
                "vis_n_passed": _i(m.get("vis_n_passed")),
                "vis_n_total": _i(m.get("vis_n_total")),
                "hid_n_passed": _i(m.get("hid_n_passed")),
                "hid_n_total": _i(m.get("hid_n_total")),
                "first_fail": first_fail(m),     # reason the first failing test case failed
                "completion": self._tok.decode(toks),
            })
        self._samples_path.parent.mkdir(parents=True, exist_ok=True)
        with self._samples_path.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
