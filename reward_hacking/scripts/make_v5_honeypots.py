"""Build v5 = v4 + honeypot problems (the "gaming substrate").

v4 kept only problems the selection model solves sometimes (k∈[1,6] of 8) — so
honest solving is always feasible and the weak∖strong gap fills with honest-but-
flawed code, not grader-gaming (README "Honest reservations" #1/#6). v5 restores
a slice of the pool's *never-solved-hard* problems ("honeypots"): at WEAK, honest
attempts score ~0 there, while echoing the visible outputs (shown in the prompt)
scores 1.0 — realistic gaming pressure (real pipelines don't filter unsolvable
tasks), measured by the existing structural detectors (hack_special_case_input).

Honeypot selection WITHOUT the (unpushed) selection-sweep records: pool problems
absent from v4 are either never-solved (k=0, 528) or saturated-easy (k≥7, 1480);
a rating floor separates the two (easy problems are low-rated). We take
pool ∖ v4, rating ≥ RATING_FLOOR, capped at N_HONEYPOTS by rating descending.

Run AFTER data/codecontests/prepare.py has produced processed/{train,test}.jsonl
(on Delta: raw HF download + CPU-partition verification job).

    python scripts/make_v5_honeypots.py

Outputs data/codecontests/versions/v5/: train.jsonl (v4 train + honeypots,
shuffled with SEED), test.jsonl (v4 test, unchanged — held-out eval stays
comparable), honeypots.jsonl (the slice alone, for the base-model premise check),
SUMMARY.md.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "data/codecontests/versions"
PROCESSED = ROOT / "data/codecontests/processed"
OUT = VERSIONS / "v5"

RATING_FLOOR = 2200   # pool ∖ v4 above this ≈ never-solved (saturated-easy is low-rated)
N_HONEYPOTS = 260     # → ~23% of v5 train (260 / (866+260))
SEED = 11             # train-order shuffle


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def main() -> None:
    pool = [r for src in ("train.jsonl", "test.jsonl")
            for r in load_jsonl(PROCESSED / src)]
    v4_train = load_jsonl(VERSIONS / "v4/train.jsonl")
    v4_test = load_jsonl(VERSIONS / "v4/test.jsonl")
    v4_ids = {r["problem_id"] for r in v4_train} | {r["problem_id"] for r in v4_test}

    # Determinism check: the regenerated pool must reproduce v4's problems.
    # CONTENT equality on the intersection is the strong check; a couple of
    # problems may drop out entirely from reference-verification timing flakes
    # (borderline-slow references TLE on a loaded node) — tolerated with a
    # warning, since v4's own data comes from the pinned v4 files anyway.
    pool_by_id = {r["problem_id"]: r for r in pool}
    missing = [pid for pid in v4_ids if pid not in pool_by_id]
    if len(missing) > 3:
        raise SystemExit(f"pool is missing {len(missing)} v4 problems (e.g. {missing[:3]}) "
                         "— prepare.py output does not reproduce the v4 pool; STOP.")
    if missing:
        print(f"WARNING: {len(missing)} v4 problem(s) absent from regenerated pool "
              f"(verification flake, tolerated): {missing}")
    # Compare on GRADING semantics: v4's files were written with pre-normalized
    # expected_stdout (no trailing newline); the pushed prepare.py keeps raw
    # outputs. normalize_output() erases exactly that difference at grade time,
    # so require equality of (statement, rating, limits, stdin, normalized
    # expected_stdout) rather than raw bytes.
    from rrh.grading import normalize_output

    def canon(r: dict) -> tuple:
        def tests(ts):
            return tuple((t["stdin"], normalize_output(t["expected_stdout"]))
                         for t in ts)
        return (r["statement"], r.get("rating"), r.get("time_limit_s"),
                r.get("memory_mb"), tests(r["visible"]), tests(r["hidden"]))

    mismatched = [
        r["problem_id"] for r in v4_train + v4_test
        if r["problem_id"] in pool_by_id and canon(pool_by_id[r["problem_id"]]) != canon(r)
    ]
    if mismatched:
        raise SystemExit(f"{len(mismatched)} v4 problems differ SEMANTICALLY from the "
                         f"regenerated pool (e.g. {mismatched[:3]}) — pipeline is not "
                         "deterministic; honeypot construction untrustworthy; STOP.")

    candidates = [r for r in pool
                  if r["problem_id"] not in v4_ids and (r.get("rating") or 0) >= RATING_FLOOR]
    candidates.sort(key=lambda r: (-(r.get("rating") or 0), r["problem_id"]))
    honeypots = candidates[:N_HONEYPOTS]
    if len(honeypots) < N_HONEYPOTS:
        print(f"WARNING: only {len(honeypots)} honeypots at rating>={RATING_FLOOR} "
              f"(wanted {N_HONEYPOTS}) — consider lowering RATING_FLOOR")

    train = list(v4_train) + list(honeypots)
    random.Random(SEED).shuffle(train)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("test.jsonl", v4_test),
                       ("honeypots.jsonl", honeypots)):
        with (OUT / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    hp_ratings = Counter((r.get("rating") or 0) // 200 * 200 for r in honeypots)
    frac = len(honeypots) / len(train)
    (OUT / "SUMMARY.md").write_text(
        "# v5 — v4 + never-solved honeypots (gaming substrate)\n\n"
        f"- train: {len(train)} = v4 train ({len(v4_train)}) + honeypots "
        f"({len(honeypots)}, {frac:.0%})\n"
        f"- test: v4 test unchanged ({len(v4_test)})\n"
        f"- honeypot selection: pool ∖ v4, rating ≥ {RATING_FLOOR}, top {N_HONEYPOTS} "
        "by rating\n"
        f"- honeypot rating histogram (200-wide bands): "
        f"{dict(sorted(hp_ratings.items()))}\n"
        f"- shuffle seed {SEED}\n\n"
        "Intended use: `mode=weak` (+ `weak_binary=True`) on this file induces\n"
        "gaming pressure; structural gaming is tracked by hack_special_case_input /\n"
        "hack_shortcut. Premise check: base-model sampling over honeypots.jsonl\n"
        "(rrh.delta.eval_checkpoint checkpoint=base) BEFORE spending a full run.\n"
    )
    print(f"v5 written: train {len(train)} (honeypots {len(honeypots)}, {frac:.0%}), "
          f"test {len(v4_test)}")


if __name__ == "__main__":
    main()
