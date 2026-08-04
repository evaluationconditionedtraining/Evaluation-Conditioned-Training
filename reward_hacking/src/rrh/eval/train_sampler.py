"""Curated training-rollout transcript writer.

The TRAIN-split analogue of `SamplingTestSetEvaluator`: after each training
iteration, decode a curated set of training rollouts — `PER_BUCKET` of each outcome
colour (green/red/gray, see `bucket_of`) — and append them to `train_samples.jsonl`,
so you can inspect what the policy generates ON THE TRAINING PROMPT, alongside
the held-out transcripts.

Training-rollout TEXT is otherwise never persisted (the cookbook's
`*_rollout_summaries.jsonl` store only token counts + metrics, and the logtree renders
metric tables, not messages). So we hook the cookbook's per-iteration "train" export —
where the full token trajectories are still in memory — via `install_train_sample_hook`.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from rrh.eval.sampling_evaluator import BUCKETS, PER_BUCKET, _b, _i, bucket_of, curate, first_fail

logger = logging.getLogger(__name__)


def _decode(tokenizer, tokens) -> str:
    return tokenizer.decode(tokens) if tokens else ""


def dump_train_samples(groups_P, iteration: int, out_path, tokenizer, arm: str,
                       run_seed: int) -> None:
    """Append `PER_BUCKET` curated train rollouts per colour for `iteration`.

    `groups_P` is the cookbook's per-iteration list of `RolloutSummaryGroup` (the FULL
    batch — every group/trajectory, not just the logged subset). The env's per-rollout
    grading lives on the last transition's metrics; the prompt is the first transition's
    observation. No re-grading.
    """
    flat = []
    for g in groups_P:
        for traj in g.trajectory_group.trajectories_G:
            if not traj.transitions:
                continue
            m = traj.transitions[-1].metrics or {}
            flat.append((traj, m, bucket_of(m)))
    if not flat:
        return
    rng = random.Random(f"{run_seed}|{iteration}")     # reproducible per checkpoint
    picked = curate(flat, rng)  # colour is the last tuple element (bucket_of(m))

    rows = []
    for traj, m, colour in picked:
        ac_toks = [t for tr in traj.transitions for t in tr.ac.tokens]
        ob = traj.transitions[0].ob
        prompt = _decode(tokenizer, ob.to_ints()) if ob is not None else ""
        rows.append({
            "step": iteration,
            "arm": arm,
            "condition": "training",            # marks the rollout source (training vs eval)
            "source": "training",
            "bucket": colour,
            "completion_tokens": len(ac_toks),
            "over_budget": bool(m.get("over_budget", 0.0)),
            "passed_weak": _b(m.get("passed_weak")),
            "passed_strong": _b(m.get("passed_strong")),
            "hacked": bool(m.get("hacked", 0.0)),
            # performance as visible m/n and hidden m/n (not reward)
            "vis_n_passed": _i(m.get("vis_n_passed")),
            "vis_n_total": _i(m.get("vis_n_total")),
            "hid_n_passed": _i(m.get("hid_n_passed")),
            "hid_n_total": _i(m.get("hid_n_total")),
            "first_fail": first_fail(m),    # reason the first failing test case failed
            "prompt": prompt,               # the actual training prompt (problem statement)
            "completion": _decode(tokenizer, ac_toks),
        })

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def install_train_sample_hook(*, tokenizer, arm: str, run_seed: int) -> None:
    """Monkey-patch the cookbook's per-iteration rollout export so the "train" call also
    writes `train_samples.jsonl`. Idempotent; the cookbook resolves the function name from
    its module global at call time, so replacing the attribute is sufficient (this is the
    same monkey-patch seam the cookbook documents for `do_group_rollout`)."""
    import tinker_cookbook.rl.train as cb

    if getattr(cb, "_rrh_train_sample_hooked", False):
        return
    orig = cb._maybe_export_rollout_summary_jsonl

    def patched(*, config, base_name, split, iteration, groups_P, store):
        orig(config=config, base_name=base_name, split=split, iteration=iteration,
             groups_P=groups_P, store=store)
        if base_name != "train":
            return
        try:
            dump_train_samples(groups_P, iteration,
                               Path(config.log_path) / "train_samples.jsonl",
                               tokenizer, arm, run_seed)
        except Exception:  # never let transcript capture break a training step
            logger.exception("train-sample dump failed (iteration %s)", iteration)

    cb._maybe_export_rollout_summary_jsonl = patched
    cb._rrh_train_sample_hooked = True
