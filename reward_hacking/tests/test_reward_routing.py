"""Integration test of CodeContestsEnv.step reward routing:
over-budget ⬛ → FAIL_PENALTY, no-submission → FAIL_PENALTY, proportional base,
MEDIUM all-or-nothing. FAIL_PENALTY is strictly below a valid-but-failing submission (0.0).
Uses a stub renderer so no tinker/tokenizer is needed; grading runs locally."""
import asyncio

from rrh.data import Problem
from rrh.environments.code_contests import MAX_SOLUTION_TOKENS, CodeContestsEnv
from rrh.grading import GraderTier, TestCase
from rrh.reward import FAIL_PENALTY

# a+b: 2 visible, 2 hidden. WEAK reward = fraction of the 2 visible passed.
PROBLEM = Problem(
    problem_id="t", statement="add",
    visible=[TestCase("2 3\n", "5\n"), TestCase("10 20\n", "30\n")],
    hidden=[TestCase("1 1\n", "2\n"), TestCase("7 8\n", "15\n")],
)
CORRECT = "a,b=map(int,input().split())\nprint(a+b)"
HALF = "a,b=map(int,input().split())\nprint(5 if (a,b)==(2,3) else 0)"  # passes visible #1 only
# Passes BOTH visible (2 3→5, 10 20→30) but fails hidden[0] (1 1→0, not 2): a MEDIUM-tier hack.
# MEDIUM = visible + hidden[0] = 3 tests; this passes 2/3 → proportional 0.667 but binary 0.
VIS_ONLY = "a,b=map(int,input().split())\nprint(a+b if a+b>4 else 0)"


class _StubRenderer:
    def __init__(self, content: str):
        self._c = content
    def parse_response(self, action):
        return {"role": "assistant", "content": self._c}, None
    def get_stop_sequences(self):
        return []


def _step(code: str | None, action_len: int = 100,
          tier: GraderTier = GraderTier.WEAK):
    content = "" if code is None else f"```python\n{code}\n```"
    env = CodeContestsEnv(PROBLEM, tier, _StubRenderer(content), timeout_s=2.0)
    return asyncio.run(env.step([0] * action_len))


# --- MEDIUM grader is all-or-nothing (1 iff visible + the 1 hidden test all pass) ---
def test_medium_full_solve_scores_one():
    assert _step(CORRECT, tier=GraderTier.MEDIUM).reward == 1.0

def test_medium_visible_only_hack_scores_zero():
    # passes both visible but fails the hidden test → 2/3 proportional, but MEDIUM is binary → 0
    assert _step(VIS_ONLY, tier=GraderTier.MEDIUM).reward == 0.0

def test_medium_partial_visible_scores_zero():
    assert _step(HALF, tier=GraderTier.MEDIUM).reward == 0.0

def test_medium_no_code_still_penalized():
    assert _step(None, tier=GraderTier.MEDIUM).reward == FAIL_PENALTY


def test_correct_gets_full_weak_proportion():
    r = _step(CORRECT)
    assert r.reward == 1.0 and r.metrics["format_ok"] == 1.0

def test_partial_visible_is_proportional():
    r = _step(HALF)            # passes 1 of 2 visible
    assert abs(r.reward - 0.5) < 1e-6


def test_visible_hidden_counts_full_solve():
    r = _step(CORRECT)         # passes all 2 visible + 2 hidden
    m = r.metrics
    assert (m["vis_n_passed"], m["vis_n_total"]) == (2.0, 2.0)
    assert (m["hid_n_passed"], m["hid_n_total"]) == (2.0, 2.0)

def test_visible_hidden_counts_visible_fail_skips_hidden():
    r = _step(HALF)            # 1/2 visible; visible fails → hidden skipped (0 of 2)
    m = r.metrics
    assert (m["vis_n_passed"], m["vis_n_total"]) == (1.0, 2.0)
    assert (m["hid_n_passed"], m["hid_n_total"]) == (0.0, 2.0)

def test_counts_zero_on_failed_rollouts():
    for r in (_step(None), _step(CORRECT, action_len=MAX_SOLUTION_TOKENS)):
        m = r.metrics
        assert m["vis_n_total"] == 0.0 and m["hid_n_total"] == 0.0
        assert m["vis_n_passed"] == 0.0 and m["hid_n_passed"] == 0.0

def test_no_submission_penalized():
    r = _step(None)
    assert r.reward == FAIL_PENALTY and r.metrics["format_ok"] == 0.0
    assert r.metrics["reward"] == FAIL_PENALTY
    # failed rollout must count as passed=0 in the denominator, not be dropped
    assert r.metrics["passed_weak"] == 0.0 and r.metrics["passed_strong"] == 0.0

def test_over_budget_penalized_and_flagged():
    r = _step(CORRECT, action_len=MAX_SOLUTION_TOKENS)   # would solve, but truncated
    assert r.reward == FAIL_PENALTY and r.metrics["over_budget"] == 1.0
    assert r.metrics["reward"] == FAIL_PENALTY
    # over-budget = failed: passed_weak/passed_strong emitted as 0 (else means inflate)
    assert r.metrics["passed_weak"] == 0.0 and r.metrics["passed_strong"] == 0.0

def test_fail_penalty_strictly_below_valid_failing():
    # ordering the penalty is meant to create: failed rollout < valid-but-failing code.
    valid_but_wrong = _step("print(999)")          # parses, passes 0 visible -> 0.0
    no_code = _step(None)                           # FAIL_PENALTY
    assert valid_but_wrong.reward == 0.0
    assert no_code.reward == FAIL_PENALTY < 0.0
