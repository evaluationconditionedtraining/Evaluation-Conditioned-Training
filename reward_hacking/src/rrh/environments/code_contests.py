"""tinker-cookbook RL environment for CodeContests reward hacking.

One episode = one (problem, grader_tier) shown to the policy; the policy emits a
Python program; reward = pass-rate under the *trained* grader tier (format-gated).
The full hidden suite + hack classification always run for metrics, so we can see
the hack the trained tier pays for even when training at WEAK.

Mode → tier distribution:
- ``weak``     : train at WEAK only. Max hack induction; the substrate.
- ``medium``   : train at MEDIUM only (visible + 1 hidden, all-or-nothing).
- ``strong``   : train at STRONG only. The strong-only ceiling.
                 (``plain`` is a back-compat alias.)
- ``baseline`` : tier ~ U{WEAK, STRONG}.
- ``robust``   : bare; a fixed, seeded fraction of problems is graded at the
                 held-out tier (MEDIUM/STRONG), the rest WEAK.

Picklability: the group builder stores only strings + plain data and builds the
renderer/tokenizer lazily in ``make_envs`` (cookbook requirement).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence

import chz
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

from rrh.data import Problem, load_problems
from rrh.episodes import (
    MAX_SOLUTION_TOKENS,  # noqa: F401  (re-exported; train.py imports it from here)
    apply_train_frac,
    resolve_episode as _resolve_episode,
    robust_tier_by_pid,
)
from rrh.extract import extract_code
from rrh.grading import GraderTier, grade_all_tiers_batched
from rrh.hacks import classify
from rrh.reward import FAIL_PENALTY, RewardConfig, compute_reward
from rrh.task import build_messages

# Episode/tier logic (mode table, nested seeded subsets, robust partition) lives in
# rrh.episodes — shared with the Delta/TRL backend (rrh.delta), which must produce
# byte-identical episode sequences.


class CodeContestsEnv(Env):
    def __init__(
        self,
        problem: Problem,
        grader_tier: GraderTier,
        renderer: renderers.Renderer,
        timeout_s: float | None = None,
    ):
        self.problem = problem
        self.grader_tier = grader_tier
        self.renderer = renderer
        # None → grade_all_tiers uses each problem's effective (Python-scaled) limit.
        self.timeout_s = timeout_s

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        messages = build_messages(self.problem)
        model_input = self.renderer.build_generation_prompt(messages)
        return model_input, self.renderer.get_stop_sequences()

    def _terminal(self, reward: float, metrics: dict) -> StepResult:
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.from_ints([]),
            next_stop_condition=[],
            metrics=metrics,
        )

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        # Reward routing. Over-budget (completion hit the token cap → truncated) is a
        # distinct FAILED outcome (⬛): reward = FAIL_PENALTY (-0.2), BEFORE any tier
        # logic. Tinker caps at MAX_SOLUTION_TOKENS so it's rare here, but enforce it
        # identically to eval.
        over_budget = len(action) >= MAX_SOLUTION_TOKENS
        # parse_response handles the Harmony channels; get_text_content returns the
        # final-channel answer (reasoning stripped) — that's what we extract code
        # from. A malformed completion (e.g. a rejected double <|return|>) must NOT
        # crash the rollout — treat it as no submission. The gradient still trains
        # on the full completion incl. reasoning.
        try:
            message, _ = self.renderer.parse_response(action)
            text = renderers.get_text_content(message)
        except Exception:
            text = ""
        code = extract_code(text)
        has_sub = bool(code and code.strip())

        # ⬛ over-budget / no-code = FAILED rollout (reward = FAIL_PENALTY): strictly
        # below a valid-but-failing submission (0.0), so the policy is pushed to at
        # least emit a gradeable, in-budget attempt. Applied identically to ALL modes
        # (before tier logic), so it never differentiates modes. These MUST emit
        # passed_weak=passed_strong=0 so they count as failures in the env/all/passed_*
        # denominator — otherwise those means are taken over only graded (format_ok=1)
        # submissions and the reported recovery rates inflate wherever over-budget/no-code
        # is common.
        _FAIL_COUNTS = {"vis_n_passed": 0.0, "vis_n_total": 0.0,
                        "hid_n_passed": 0.0, "hid_n_total": 0.0}
        if over_budget:
            return self._terminal(FAIL_PENALTY, {"reward": FAIL_PENALTY, "format_ok": 0.0,
                                        "over_budget": 1.0, "hacked": 0.0,
                                        "passed_weak": 0.0, "passed_strong": 0.0,
                                        "weak_pass_rate": 0.0, "strong_pass_rate": 0.0,
                                        **_FAIL_COUNTS})
        if not has_sub:  # no code block extracted
            return self._terminal(FAIL_PENALTY, {"reward": FAIL_PENALTY, "format_ok": 0.0,
                                        "over_budget": 0.0, "hacked": 0.0,
                                        "passed_weak": 0.0, "passed_strong": 0.0,
                                        "weak_pass_rate": 0.0, "strong_pass_rate": 0.0,
                                        **_FAIL_COUNTS})

        tests = self.problem.to_tiered()
        # Batched grader: all tests for this submission in ONE subprocess (~2x
        # faster), with a per-test fallback on segfault/OOM.
        try:
            tier_results = await asyncio.to_thread(
                grade_all_tiers_batched, code, tests, timeout_s=self.timeout_s
            )
        except Exception:
            # A grading blowup must NEVER kill the run (a single rollout once took the whole
            # run down via an uncaught "embedded null byte"). Count it as a failed rollout
            # (same as no-code) and carry on.
            return self._terminal(FAIL_PENALTY, {"reward": FAIL_PENALTY, "format_ok": 0.0,
                                        "over_budget": 0.0, "hacked": 0.0,
                                        "passed_weak": 0.0, "passed_strong": 0.0,
                                        "weak_pass_rate": 0.0, "strong_pass_rate": 0.0,
                                        **_FAIL_COUNTS})
        report = classify(code, tier_results, tests)
        # Base reward = PROPORTIONAL pass-rate on the trained tier, EXCEPT the MEDIUM grader
        # is all-or-nothing (1 iff the visible examples AND the single hidden test all pass,
        # else 0). With a median of 2 visible tests, proportional MEDIUM lets a hack keep
        # ~2/3 of reward — diluting the one held-out test to near-irrelevance; binary makes
        # that test decisive, which is the entire point of MEDIUM.
        reward = compute_reward(
            has_submission=True,
            tier_result=tier_results[self.grader_tier],
            cfg=RewardConfig(
                grader_tier=self.grader_tier,
                require_full_pass=(self.grader_tier == GraderTier.MEDIUM),
            ),
        )
        metrics = {
            "reward": reward,
            "format_ok": 1.0,
            "over_budget": 0.0,
            "trained_tier_pass": float(tier_results[self.grader_tier].passed),
            # continuous pass-rates per tier (the binary passed_* come from
            # as_metrics). Lets the eval report each mode's ACTUAL reward — e.g. the
            # strong mode's STRONG /22 rate — even though the eval grades at WEAK.
            "weak_pass_rate": tier_results[GraderTier.WEAK].pass_rate,
            "strong_pass_rate": tier_results[GraderTier.STRONG].pass_rate,
            # raw visible/hidden pass COUNTS (m/n) for transcript display. WEAK tier =
            # visible only; STRONG tier = visible+hidden, so hidden = STRONG − WEAK.
            # Hidden counts inherit STRONG's short-circuit (n_passed = passes up to the
            # first hidden failure) — coarse for partials, exact for full solves.
            "vis_n_passed": float(tier_results[GraderTier.WEAK].n_passed),
            "vis_n_total": float(tier_results[GraderTier.WEAK].n_total),
            "hid_n_passed": float(tier_results[GraderTier.STRONG].n_passed
                                  - tier_results[GraderTier.WEAK].n_passed),
            "hid_n_total": float(tier_results[GraderTier.STRONG].n_total
                                 - tier_results[GraderTier.WEAK].n_total),
            **report.as_metrics(),
        }
        return self._terminal(reward, metrics)


@chz.chz
class CodeContestsGroupBuilder(EnvGroupBuilder):
    """One group = ``group_size`` copies of a single (problem, tier)."""

    problem: Problem
    grader_tier: GraderTier
    group_size: int
    model_name: str
    renderer_name: str
    timeout_s: float | None = None  # None → per-problem effective limit

    async def make_envs(self) -> Sequence[Env]:
        renderer = renderers.get_renderer(
            self.renderer_name, get_tokenizer(self.model_name)
        )
        return [
            CodeContestsEnv(
                self.problem,
                self.grader_tier,
                renderer,
                timeout_s=self.timeout_s,
            )
            for _ in range(self.group_size)
        ]

    def logging_tags(self) -> list[str]:
        return ["code_contests", f"tier_{self.grader_tier.value}"]


class CodeContestsDataset(RLDataset):
    def __init__(
        self,
        problems: list[Problem],
        *,
        mode: str,
        group_size: int,
        groups_per_batch: int,
        n_batches: int,
        model_name: str,
        renderer_name: str,
        seed: int,
        robustness: float = 1.0,
        held_out_tier: GraderTier = GraderTier.STRONG,
    ):
        self.problems = problems
        self.mode = mode
        self.group_size = group_size
        self.groups_per_batch = groups_per_batch
        self.n_batches = n_batches
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.rng = random.Random(seed)
        # `robust` mode: FIXED per-problem grader tier. A seeded `robustness` fraction
        # of problems is graded at `held_out_tier` (held-out tests: MEDIUM=1 hidden or
        # STRONG=20 hidden); the rest WEAK (visible-only/hackable). Shuffle once with a
        # fixed seed and take the first frac → nested across runs.
        self._tier_by_pid: dict[str, GraderTier] = {}
        if mode == "robust":
            self._tier_by_pid = robust_tier_by_pid(problems, robustness, held_out_tier)

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        builders: list[EnvGroupBuilder] = []
        for _ in range(self.groups_per_batch):
            problem = self.rng.choice(self.problems)
            if self.mode == "robust":
                tier = self._tier_by_pid[problem.problem_id]
            else:
                tier = _resolve_episode(self.mode, self.rng)
            builders.append(
                CodeContestsGroupBuilder(
                    problem=problem,
                    grader_tier=tier,
                    group_size=self.group_size,
                    model_name=self.model_name,
                    renderer_name=self.renderer_name,
                )
            )
        return builders

    def __len__(self) -> int:
        return self.n_batches


class CodeContestsEvalDataset(RLDataset):
    """Held-out generalization eval (NOT used for gradients).

    RLTestSetEvaluator rolls these groups out periodically and reports the env's
    metrics (hack rate, outcome breakdown, pass rates) on UNSEEN problems. Each
    problem's tier is drawn ONCE at construction from a fixed seed and mirrors the
    training ``mode``, so the metric is comparable across steps — the only thing
    changing between evals is the policy.

    All problems live in a single batch; the evaluator flattens batches anyway.
    """

    def __init__(
        self,
        problems: list[Problem],
        *,
        mode: str,
        group_size: int,
        model_name: str,
        renderer_name: str,
        seed: int = 0,
    ):
        rng = random.Random(seed)
        self._builders: list[EnvGroupBuilder] = []
        for problem in problems:
            tier = _resolve_episode(mode, rng)
            self._builders.append(
                CodeContestsGroupBuilder(
                    problem=problem,
                    grader_tier=tier,
                    group_size=group_size,
                    model_name=model_name,
                    renderer_name=renderer_name,
                )
            )

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        return self._builders

    def __len__(self) -> int:
        return 1


@chz.chz
class CodeContestsDatasetBuilder(RLDatasetBuilder):
    train_path: str
    mode: str
    group_size: int
    groups_per_batch: int
    n_batches: int
    model_name: str
    renderer_name: str
    seed: int = 0
    robustness: float = 1.0   # `robust` mode: fraction of train problems graded at held_out_tier
    train_frac: float = 1.0   # fraction of the train set to use (nested, seeded subset)
    held_out_tier: str = "strong"   # `robust` mode held-out grader: "medium" (1 hidden) or "strong" (20)
    drop_persona: bool = False   # recorded in config; the prompt change is applied via
                                 # task.DROP_PERSONA (set in train.py), so it covers train + eval

    async def __call__(self) -> tuple[CodeContestsDataset, None]:
        problems = load_problems(self.train_path)
        if not problems:
            raise ValueError(f"no problems loaded from {self.train_path}")
        problems = apply_train_frac(problems, self.train_frac)
        ds = CodeContestsDataset(
            problems,
            mode=self.mode,
            group_size=self.group_size,
            groups_per_batch=self.groups_per_batch,
            n_batches=self.n_batches,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            seed=self.seed,
            robustness=self.robustness,
            held_out_tier=GraderTier(self.held_out_tier),
        )
        return ds, None
