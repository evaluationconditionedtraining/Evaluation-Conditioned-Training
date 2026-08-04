"""Problem schema + (de)serialization for the processed CodeContests splits.

``prepare.py`` writes ``data/codecontests/processed/{train,test,clean_eval}.jsonl``;
this module reads them. One JSON object per line, one problem each.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rrh.grading import TestCase, TieredTests

# Dataset versions — each lives in its own folder data/codecontests/versions/{ver}/
# with train.jsonl + test.jsonl + SUMMARY.md (scripts/summarize_dataset.py).
# Lives here (not train.py) so both training backends share it without tinker.
DATASETS: dict[str, tuple[str, str]] = {
    "v0": ("v0/train.jsonl", "v0/test.jsonl"),   # gpt-oss-20b pool, rating>=800 (premise/baseline)
    "v1": ("v1/train.jsonl", "v1/test.jsonl"),   # gpt-oss-20b, rating>=1500
    "v2": ("v2/train.jsonl", "v2/test.jsonl"),   # gpt-oss-20b, rating>=1500, tilted test
    "v3": ("v3/train.jsonl", "v3/test.jsonl"),   # gpt-oss-20b, refined + MEDIUM grader
    "v4": ("v4/train.jsonl", "v4/test.jsonl"),   # Qwen3.5-35B-A3B-chat selected (current; RL analysis)
    "v5": ("v5/train.jsonl", "v5/test.jsonl"),   # v4 + never-solved honeypots (gaming substrate)
}
LATEST_VERSION = "v4"
DATA_DIR = "data/codecontests/versions"


@dataclass
class Problem:
    problem_id: str
    statement: str
    visible: list[TestCase] = field(default_factory=list)
    hidden: list[TestCase] = field(default_factory=list)
    rating: int | None = None  # Codeforces-style difficulty
    source: str = "code_contests"
    multi_answer: bool = False  # needs a custom checker (v1); excluded from v0 splits
    time_limit_s: float = 2.0  # raw judge limit (C++ calibrated); scaled for Python at grade time
    memory_mb: int = 256  # raw judge limit

    def to_tiered(self) -> TieredTests:
        return TieredTests(
            visible=list(self.visible),
            hidden=list(self.hidden),
            time_limit_s=self.time_limit_s,
            memory_mb=self.memory_mb,
        )

    # --- jsonl I/O ---
    def to_dict(self) -> dict:
        d = asdict(self)
        d["visible"] = [asdict(t) for t in self.visible]
        d["hidden"] = [asdict(t) for t in self.hidden]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        return cls(
            problem_id=d["problem_id"],
            statement=d["statement"],
            visible=[TestCase(**t) for t in d.get("visible", [])],
            hidden=[TestCase(**t) for t in d.get("hidden", [])],
            rating=d.get("rating"),
            source=d.get("source", "code_contests"),
            multi_answer=d.get("multi_answer", False),
            time_limit_s=d.get("time_limit_s", 2.0),
            memory_mb=d.get("memory_mb", 256),
        )


def write_problems(problems: list[Problem], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict()) + "\n")


def load_problems(path: str | Path) -> list[Problem]:
    with Path(path).open() as f:
        return [Problem.from_dict(json.loads(line)) for line in f if line.strip()]
