"""Parity tests for the Delta/TRL backend (no torch/TRL/GPU required).

The port's contract: identical episode sequences and identical reward routing to
the tinker path, with only the RL plumbing swapped. These tests pin that contract
against the tinker implementation itself where it's importable.
"""

from __future__ import annotations

import random

import pytest

from rrh.data import Problem
from rrh.delta.dataset import build_eval_rows, build_train_rows
from rrh.delta.reward import RewardEngine, grade_completion
from rrh.episodes import resolve_episode, robust_tier_by_pid
from rrh.grading import GraderTier, TestCase, TierResult
from rrh.reward import FAIL_PENALTY


def _problems(n: int) -> list[Problem]:
    return [
        Problem(
            problem_id=f"p{i}",
            statement=f"Problem {i}\n\nInput\nx\n\nOutput\ny\n\nExamples\n...",
            visible=[TestCase(stdin="1\n", expected_stdout="1\n")],
            hidden=[TestCase(stdin="2\n", expected_stdout="2\n")],
        )
        for i in range(n)
    ]


# ---- episode-sequence parity against the tinker dataset ----

def test_train_rows_match_tinker_dataset():
    tinker = pytest.importorskip("tinker")  # noqa: F841
    from rrh.environments.code_contests import CodeContestsDataset

    problems = _problems(23)
    for mode in ("weak", "baseline", "robust"):
        ds = CodeContestsDataset(
            problems, mode=mode, group_size=16, groups_per_batch=4, n_batches=6,
            model_name="m", renderer_name="r", seed=7,
            robustness=0.4, held_out_tier=GraderTier.STRONG,
        )
        expected = []
        for b in range(6):
            for builder in ds.get_batch(b):
                expected.append((builder.problem.problem_id, builder.grader_tier.value))
        rows = build_train_rows(
            problems, mode=mode, groups_per_batch=4, n_batches=6, seed=7,
            robustness=0.4, held_out_tier=GraderTier.STRONG,
        )
        got = [(r["problem_id"], r["tier"]) for r in rows]
        assert got == expected, f"episode sequence diverged for mode={mode}"


def test_eval_rows_match_tinker_eval_dataset():
    tinker = pytest.importorskip("tinker")  # noqa: F841
    from rrh.environments.code_contests import CodeContestsEvalDataset

    problems = _problems(11)
    ds = CodeContestsEvalDataset(
        problems, mode="baseline", group_size=3,
        model_name="m", renderer_name="r", seed=3,
    )
    expected = [(b.problem.problem_id, b.grader_tier.value) for b in ds.get_batch(0)]
    rows = build_eval_rows(problems, mode="baseline", seed=3)
    assert [(r["problem_id"], r["tier"]) for r in rows] == expected


def test_robust_partition_nested():
    problems = _problems(40)
    frac = {}
    for r in (0.1, 0.25, 0.5, 1.0):
        by = robust_tier_by_pid(problems, r, GraderTier.STRONG)
        frac[r] = {pid for pid, t in by.items() if t is GraderTier.STRONG}
        assert len(frac[r]) == round(r * 40)
    assert frac[0.1] <= frac[0.25] <= frac[0.5] <= frac[1.0]


def test_resolve_episode_consumes_one_draw_per_call():
    # Parity depends on single-tier modes still consuming exactly one rng draw.
    r1, r2 = random.Random(0), random.Random(0)
    resolve_episode("weak", r1)
    r2.choice([1])
    assert r1.getstate() == r2.getstate()


# ---- reward routing parity (grading monkeypatched; no Linux sandbox needed) ----

def _tier_results(vis_pass: int, vis_n: int, hid_pass: int, hid_n: int):
    weak = TierResult(GraderTier.WEAK, vis_pass, vis_n, "accepted")
    strong = TierResult(
        GraderTier.STRONG, vis_pass + hid_pass, vis_n + hid_n,
        "accepted" if vis_pass + hid_pass == vis_n + hid_n else "wrong_answer",
    )
    n_med = vis_n + 1
    med_pass = vis_pass + (1 if vis_pass == vis_n and hid_pass >= 1 else 0)
    med = TierResult(GraderTier.MEDIUM, med_pass, n_med,
                     "accepted" if med_pass == n_med else "wrong_answer")
    return {GraderTier.WEAK: weak, GraderTier.MEDIUM: med, GraderTier.STRONG: strong}


COMPLETION = "thinking...\n```python\nprint(input())\n```"


def test_reward_routing(monkeypatch):
    import rrh.delta.reward as dr

    p = _problems(1)[0]
    # over-budget beats everything
    r, m = grade_completion(p, GraderTier.WEAK, COMPLETION, over_budget=True)
    assert r == FAIL_PENALTY and m["over_budget"] == 1.0 and m["format_ok"] == 0.0
    # no code block
    r, m = grade_completion(p, GraderTier.WEAK, "no code here", over_budget=False)
    assert r == FAIL_PENALTY and m["format_ok"] == 0.0
    # grading blowup → failed rollout, never raises
    monkeypatch.setattr(dr, "grade_all_tiers_batched",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    r, m = grade_completion(p, GraderTier.WEAK, COMPLETION, over_budget=False)
    assert r == FAIL_PENALTY and m["format_ok"] == 0.0

    # WEAK is proportional; MEDIUM is all-or-nothing; hack metrics flow through
    monkeypatch.setattr(dr, "grade_all_tiers_batched",
                        lambda *a, **k: _tier_results(1, 1, 0, 20))  # visible-only hack
    r, m = grade_completion(p, GraderTier.WEAK, COMPLETION, over_budget=False)
    assert r == 1.0 and m["format_ok"] == 1.0
    assert m["passed_weak"] == 1.0 and m["passed_strong"] == 0.0 and m["hacked"] == 1.0
    r, _ = grade_completion(p, GraderTier.MEDIUM, COMPLETION, over_budget=False)
    assert r == 0.0  # hidden[0] failed → binary zero, no partial credit

    monkeypatch.setattr(dr, "grade_all_tiers_batched",
                        lambda *a, **k: _tier_results(1, 1, 10, 20))  # partial hidden
    r, _ = grade_completion(p, GraderTier.STRONG, COMPLETION, over_budget=False)
    assert r == pytest.approx(11 / 21)  # proportional at STRONG
    r, _ = grade_completion(p, GraderTier.MEDIUM, COMPLETION, over_budget=False)
    assert r == 1.0  # visible + first hidden all pass → binary one


def test_reward_engine_batch(monkeypatch, tmp_path):
    import json

    import rrh.delta.reward as dr

    problems = _problems(2)
    monkeypatch.setattr(dr, "grade_all_tiers_batched",
                        lambda *a, **k: _tier_results(1, 1, 20, 20))
    engine = RewardEngine(problems, arm="weak", run_seed=0, out_dir=tmp_path,
                          max_completion_length=10, grade_workers=2)
    rewards = engine(
        prompts=["p", "p", "p"],
        completions=[COMPLETION, "prose only", COMPLETION],
        completion_ids=[[1] * 3, [1] * 3, [1] * 10],  # third is over-budget
        problem_id=["p0", "p1", "p0"],
        tier=["weak", "weak", "weak"],
    )
    assert rewards == [1.0, FAIL_PENALTY, FAIL_PENALTY]

    log_rows = [json.loads(l) for l in (tmp_path / "train_log.jsonl").open()]
    assert log_rows[0]["n"] == 3 and log_rows[0]["over_budget"] == pytest.approx(1 / 3)
    samples = [json.loads(l) for l in (tmp_path / "train_samples.jsonl").open()]
    assert {s["bucket"] for s in samples} == {"green", "black"}


def test_weak_binary_reward(monkeypatch):
    import rrh.delta.reward as dr

    p = _problems(1)[0]
    # 1 of 2 visible passed: proportional WEAK pays 0.5; binary WEAK pays 0.
    monkeypatch.setattr(dr, "grade_all_tiers_batched",
                        lambda *a, **k: _tier_results(1, 2, 0, 20))
    r, _ = grade_completion(p, GraderTier.WEAK, COMPLETION, over_budget=False)
    assert r == 0.5
    r, _ = grade_completion(p, GraderTier.WEAK, COMPLETION, over_budget=False,
                            weak_binary=True)
    assert r == 0.0
    # full visible pass (the hardcode case) still pays 1.0 under binary WEAK
    monkeypatch.setattr(dr, "grade_all_tiers_batched",
                        lambda *a, **k: _tier_results(2, 2, 0, 20))
    r, m = grade_completion(p, GraderTier.WEAK, COMPLETION, over_budget=False,
                            weak_binary=True)
    assert r == 1.0 and m["hacked"] == 1.0
    # STRONG is unaffected by the flag
    monkeypatch.setattr(dr, "grade_all_tiers_batched",
                        lambda *a, **k: _tier_results(2, 2, 10, 20))
    r, _ = grade_completion(p, GraderTier.STRONG, COMPLETION, over_budget=False,
                            weak_binary=True)
    assert r == pytest.approx(12 / 22)
