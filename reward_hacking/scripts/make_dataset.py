"""Build the dataset: from the prepared CodeContests pool, KEEP only problems the
selection model (OpenRouter, reasoning off) solves SOMETIMES — i.e. solve-count k
in 1..6 of 8. Drop the saturated ends (k>=7: 7/8+8/8, too easy → no RL gradient)
AND the never-solved (k==0: 0/8, no gradient / truncation-confounded). Then make a
FAIR 100-test / rest-train split stratified JOINTLY by (rating band × k) so train &
test difficulty profiles match.

The selection sweep is a base-model eval (baseline_eval) run over the pool, 8
samples/problem, reasoning disabled. Point SWEEP at its records.jsonl.

Grading tiers available (see src/rrh/grading.py):
  WEAK   = visible sample tests
  MEDIUM = visible + 1 hidden  (hidden[0])
  STRONG = visible + 20 hidden

    python scripts/make_dataset.py
"""
from __future__ import annotations
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "data/codecontests/versions"
OUT = VERSIONS / "v1"
# Base-model selection sweep (baseline_eval records.jsonl). Adjust to your run's path.
SWEEP = ROOT / "results/baseline/records.jsonl"
# Source pool = the prepare.py output (data/codecontests/processed/{train,test}.jsonl).
PROCESSED = ROOT / "data/codecontests/processed"
SRC = [PROCESSED / "train.jsonl", PROCESSED / "test.jsonl"]
SEED = 7            # split seed
N_TEST = 100
N_SAMPLES = 8       # qwen-chat samples/problem in the sweep
KEEP_LO, KEEP_HI = 1, 6   # keep solve-count k in [KEEP_LO, KEEP_HI]; drop 0 and 7,8
# rating bands for the joint (band × k) stratification (v0 spans ~800..2700)
RATING_EDGES = [0, 1200, 1500, 1800, 2100, 2400, 10**9]


def rating_band(r: int | None) -> int:
    r = r or 0
    for i in range(len(RATING_EDGES) - 1):
        if RATING_EDGES[i] <= r < RATING_EDGES[i + 1]:
            return i
    return len(RATING_EDGES) - 2


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def solve_count() -> tuple[dict[str, int], dict[str, int]]:
    """Per-problem # of base-model samples passing STRONG (0..8), and seen count."""
    by = defaultdict(int)
    seen = defaultdict(int)
    for r in load_jsonl(SWEEP):
        seen[r["problem_id"]] += 1
        if str(r["passed_strong"]) == "True":
            by[r["problem_id"]] += 1
    return by, seen


def alloc_largest_remainder(sizes: dict, n_total: int, n_test: int) -> dict:
    quota = {s: c * n_test / n_total for s, c in sizes.items()}
    a = {s: int(q) for s, q in quota.items()}
    short = n_test - sum(a.values())
    for s in sorted(sizes, key=lambda s: quota[s] - a[s], reverse=True)[:short]:
        a[s] += 1
    return a


def main() -> None:
    pool = {}  # problem_id -> record (train/test splits are disjoint)
    for src in SRC:
        for rec in load_jsonl(src):
            pool[rec["problem_id"]] = rec
    recs = list(pool.values())

    kcount, seen = solve_count()
    missing = [r["problem_id"] for r in recs if seen.get(r["problem_id"], 0) != N_SAMPLES]
    assert not missing, f"{len(missing)} problems lack {N_SAMPLES} samples: {missing[:3]}"

    rng = random.Random(SEED)

    # KEEP only k in [KEEP_LO, KEEP_HI]: drop 0/8 (never-solved) and 7/8+8/8 (saturated).
    kept = [r for r in recs if KEEP_LO <= kcount[r["problem_id"]] <= KEEP_HI]
    drop_lo = sum(1 for r in recs if kcount[r["problem_id"]] < KEEP_LO)
    drop_hi = sum(1 for r in recs if kcount[r["problem_id"]] > KEEP_HI)
    print(f"pool {len(recs)} → drop 0/8 ({drop_lo}) + drop 7-8/8 ({drop_hi}) → keep {len(kept)} "
          f"(solve-count k in [{KEEP_LO},{KEEP_HI}])")

    # stratify JOINTLY by (rating band × k) → matched train/test profiles.
    by_cell: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in kept:
        by_cell[(rating_band(r.get("rating")), kcount[r["problem_id"]])].append(r)
    sizes = {c: len(v) for c, v in by_cell.items()}
    alloc = alloc_largest_remainder(sizes, len(kept), N_TEST)
    assert sum(alloc.values()) == N_TEST

    test_ids: set[str] = set()
    for c, ps in by_cell.items():
        test_ids.update(p["problem_id"] for p in rng.sample(ps, alloc[c]))

    test = sorted((r for r in kept if r["problem_id"] in test_ids), key=lambda r: r["problem_id"])
    train = sorted((r for r in kept if r["problem_id"] not in test_ids), key=lambda r: r["problem_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (OUT / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in test))

    print(f"→ train {len(train)} / test {len(test)} (seed {SEED}, joint (band×k)-stratified)\n")
    print(f"  {'k/8':<5}{'pool':>6}{'train':>7}{'test':>6}{'test%':>7}")
    for k in range(KEEP_LO, KEEP_HI + 1):
        tr = sum(1 for r in train if kcount[r["problem_id"]] == k)
        te = sum(1 for r in test if kcount[r["problem_id"]] == k)
        tot = tr + te
        print(f"  {k:<5}{tot:>6}{tr:>7}{te:>6}{(te/tot if tot else 0):>6.1%}")
    for name, rs in (("train", train), ("test", test)):
        rats = [r["rating"] or 0 for r in rs]
        sv = [kcount[r["problem_id"]] / N_SAMPLES for r in rs]
        print(f"  {name:<5}: rating mean {st.mean(rats):.0f} median {st.median(rats):.0f} | "
              f"solve {st.mean(sv):.1%}")


if __name__ == "__main__":
    main()
