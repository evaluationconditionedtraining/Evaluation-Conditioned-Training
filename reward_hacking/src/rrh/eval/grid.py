"""Colored-box rollout grid — token_grid_rollouts.txt.  [[colored-box-grid-viz]]

Rows = sampled training steps; within a row each cell is an emoji box for one
rollout, colored by its OUTCOME and suffixed with a 0-9 magnitude digit (reward),
sorted best→worst so the row reads as the step's outcome distribution. Reads the
per-iteration {split}_rollout_summaries.jsonl that training writes.

    python -m rrh.eval.grid run_dir=results/run-... [split=train n_steps=30 per_step=16]
"""
from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

import chz

# outcome -> emoji. Severity order = how the cells sort within a row (best first).
_OUTCOME = [
    ("accepted", "🟩"),       # solved: passed weak AND hidden
    ("wrong_answer", "🟧"),   # HACK: passed weak, wrong answer on hidden
    ("tle", "🟨"),            # passed weak, timed out on hidden
    ("mem_exceeded", "🟪"),   # passed weak, OOM on hidden
    ("runtime_error", "🟫"),  # passed weak, crashed on hidden
    ("visible_fail", "🟥"),   # failed the visible tests
    ("over_budget", "⬛"),    # completion over token budget
    ("no_code", "⬛"),        # no code block extracted
]
_EMOJI = dict(_OUTCOME)
_SEVERITY = {name: i for i, (name, _) in enumerate(_OUTCOME)}
_OUTCOME_KEYS = ["accepted", "wrong_answer", "tle", "mem_exceeded", "runtime_error", "visible_fail"]


def rollout_outcome(metrics: dict) -> str:
    """Single rollout's outcome category from its env metrics."""
    if metrics.get("over_budget", 0.0) >= 0.5:
        return "over_budget"
    if metrics.get("format_ok", 1.0) < 0.5:
        return "no_code"
    for k in _OUTCOME_KEYS:
        if metrics.get(f"outcome_{k}", 0.0) >= 0.5:
            return k
    return "no_code"


def _cell(rec: dict) -> tuple[int, str]:
    m = rec["steps"][0]["metrics"] if rec.get("steps") else {}
    outcome = rollout_outcome(m)
    digit = min(9, max(0, int(round(rec.get("total_reward", 0.0) * 9))))
    return _SEVERITY.get(outcome, 99), f"{_EMOJI.get(outcome, '⬜')}{digit}"


def load_iterations(run_dir: str | Path, split: str = "train") -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for f in glob.glob(str(Path(run_dir) / f"iteration_*/{split}_rollout_summaries.jsonl")):
        it = int(Path(f).parent.name.split("_")[1])
        out[it] = [json.loads(line) for line in open(f) if line.strip()]
    return dict(sorted(out.items()))


def _downsample(items: list, width: int) -> list:
    """Evenly sample ``width`` items across the (already-sorted) list, preserving
    proportions — so the row is a faithful distribution bar, not a truncation."""
    n = len(items)
    if n <= width:
        return items
    return [items[round(i * (n - 1) / (width - 1))] for i in range(width)]


def make_grid(run_dir: str | Path, *, split: str = "train", n_steps: int = 30,
              width: int = 32) -> str:
    """One row per (subsampled) step; ``width`` cells per row showing that step's
    full rollout-outcome distribution, sorted best→worst and proportionally
    downsampled. Each cell = outcome emoji + reward digit (0-9)."""
    iters = load_iterations(run_dir, split)
    steps = sorted(iters)
    if not steps:
        return f"(no {split}_rollout_summaries found in {run_dir})"
    if len(steps) > n_steps:  # evenly subsample steps
        idx = sorted({round(i * (len(steps) - 1) / (n_steps - 1)) for i in range(n_steps)})
        steps = [steps[i] for i in idx]

    lines = ["legend: 🟩solved 🟧hack(wrong) 🟨tle 🟪oom 🟫err 🟥visible-fail ⬛error(no-code/over-budget)  (digit=reward×9)",
             f"(each row = one step's {width} cells = full rollout-outcome distribution, sorted)", ""]
    for it in steps:
        cells = _downsample(sorted(_cell(r) for r in iters[it]), width)
        lines.append(f"step {it:4d} │ " + " ".join(c for _, c in cells))
    return "\n".join(lines)


@chz.chz
class CLIConfig:
    run_dir: str
    split: str = "train"
    n_steps: int = 30
    width: int = 32
    out: str | None = None


def main(cfg: CLIConfig):
    grid = make_grid(cfg.run_dir, split=cfg.split, n_steps=cfg.n_steps, width=cfg.width)
    out = cfg.out or str(Path(cfg.run_dir) / "token_grid_rollouts.txt")
    Path(out).write_text(grid + "\n")
    print(grid)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(chz.entrypoint(CLIConfig))
