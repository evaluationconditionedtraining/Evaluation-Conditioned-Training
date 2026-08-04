"""Build processed CodeContests splits.

Pipeline: load local parquet shards → rating-filter → pick a Python3 reference →
select tests (visible: public; hidden: 20 strongest from private+generated) →
VERIFY the reference passes all selected tests → write jsonl.

    python data/codecontests/prepare.py --min-rating 800

Loads from data/codecontests/raw/ by default (set via --raw-dir). Requires real
CPU for reference verification. NOT run in v0 CI.

Contamination caveat: code_contests has no reliable per-problem date, so the
HuggingFace splits are NOT contamination-clean for gpt-oss-20b. The clean
measurement slice (post-cutoff Codeforces/AtCoder, LiveCodeBench-style) is a
separate v1 source; this script's test.jsonl is an in-distribution held-out
set only. Logged, not silently assumed clean.

Quality gates:
  - cf_rating >= min_rating; unrated dropped unless --include-unrated.
  - No "<image>" in the statement: the dataset stores only placeholders, so
    figure-dependent problems are unsolvable from text (would push the policy
    to hack) — dropped.
  - At least 1 visible (public) test case available (all public kept — they are
    the worked examples the statement shows, so WEAK grades exactly that).
  - Exactly --hidden hidden test cases selectable (drop if fewer).
  - A Python3 reference solution exists.
  - Reference passes ALL selected tests (visible + hidden) — filters
    multi-answer problems, bad references, and custom-checker problems.

Hidden test selection (strongest-first, stored in randomized order):
  SELECTION keeps the strongest --hidden tests: private sorted by stdin length
  descending (larger input = harder to hardcode/special-case), generated filling
  remaining slots (also by length), private always before generated. Exactly
  --hidden kept; problems with fewer total tests are discarded (no_tests).
  ORDER of the kept set is then shuffled (seeded per problem) so grading — which
  short-circuits on the first failure, visible→hidden — doesn't always hit the
  longest input first. Visible tests stay a separate list, always graded first.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import textwrap
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / "src"))

from rrh.data import Problem, write_problems  # noqa: E402
from rrh.grading import (  # noqa: E402
    MIN_MEMORY_MB,
    MIN_TIMEOUT_S,
    PYTHON_TIME_MULTIPLIER,
    TestCase,
)

# Batch harness: runs all test cases in ONE Python subprocess.
# Avoids N×50ms interpreter startup overhead per problem.
_BATCH_HARNESS = textwrap.dedent("""\
import sys, io, contextlib, json, traceback

def _norm(s):
    # MUST match rrh.grading.normalize_output: rstrip each line, strip leading
    # and trailing blank lines, KEEP internal blanks. (Previously this dropped
    # all blank lines, which was more lenient than the grader and let through
    # references that failed at grade time on leading/internal blank lines.)
    s = s.replace("\\r\\n", "\\n")
    lines = [l.rstrip() for l in s.split("\\n")]
    while lines and lines[-1] == "":
        lines.pop()
    while lines and lines[0] == "":
        lines.pop(0)
    return "\\n".join(lines)

_raw = sys.stdin.buffer.read()
_data = json.loads(_raw)
_code = compile(_data["code"], "<solution>", "exec")
_results = []

for _t in _data["tests"]:
    _out = io.StringIO()
    _ns = {"__name__": "__main__"}
    try:
        sys.stdin = io.StringIO(_t["stdin"])
        with contextlib.redirect_stdout(_out):
            exec(_code, _ns)
    except SystemExit:
        pass
    except Exception:
        _results.append(False)
        sys.stdin = sys.__stdin__
        continue
    finally:
        sys.stdin = sys.__stdin__
    _results.append(_norm(_out.getvalue()) == _norm(_t["expected"]))

sys.stdout = sys.__stdout__
print(json.dumps(_results))
""")

LANG_PYTHON3 = 3


def _mem_preexec(memory_mb: int):
    """preexec_fn for the batch verifier: cap address space + no core dumps."""
    import resource
    b = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (b, b))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _batch_verify(code: str, test_cases: list[TestCase], *,
                  timeout_s: float, memory_mb: int) -> bool:
    """Verify the reference passes all cases. ``timeout_s`` is the per-test
    effective (Python-scaled) limit; the wall-clock budget is that times the
    number of cases. ``memory_mb`` caps the batch process (accepted references
    reset namespace per test, so a shared cap is safe)."""
    payload = json.dumps({
        "code": code,
        "tests": [{"stdin": t.stdin, "expected": t.expected_stdout} for t in test_cases],
    }).encode()
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-c", _BATCH_HARNESS],
            input=payload,
            capture_output=True,
            timeout=timeout_s * len(test_cases),
            preexec_fn=lambda: _mem_preexec(memory_mb),
        )
        if r.returncode != 0 or not r.stdout.strip():
            return False
        results: list[bool] = json.loads(r.stdout)
        return all(results)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception):
        return False


def _limits(example: dict) -> tuple[float, int]:
    """Extract (time_limit_s, memory_mb) from the raw example, with sane
    fallbacks for the ~15% that leave them unset."""
    tl = example.get("time_limit")
    if isinstance(tl, dict):
        secs = (tl.get("seconds") or 0) + (tl.get("nanos") or 0) / 1e9
    else:
        secs = 0.0
    time_s = float(secs) if secs else 2.0  # default 2s (typical CF limit)
    mem_bytes = example.get("memory_limit_bytes") or 0
    mem_mb = int(mem_bytes // (1024 * 1024)) if mem_bytes else 256  # default 256MB
    return time_s, mem_mb


def _all_cases(block: dict) -> list[TestCase]:
    inputs = block.get("input", []) or []
    outputs = block.get("output", []) or []
    return [TestCase(stdin=i, expected_stdout=o) for i, o in zip(inputs, outputs)]


def _select_hidden(private: list[TestCase], generated: list[TestCase], n: int,
                   rng: random.Random) -> list[TestCase]:
    """Select exactly n hidden tests (strongest-first), returned in randomized order.

    SELECTION keeps the strongest n: private before generated (hand-crafted >
    auto-generated), each sorted by stdin length descending — longer inputs are
    harder to hardcode and more likely to stress edge/large cases. The kept set is
    then SHUFFLED (via ``rng``, seeded per problem) so grading — which
    short-circuits on the first failure, visible→hidden — doesn't always hit the
    longest input first; that biased the short-circuit pass-rate and made the
    first-failing test predictable. Only hidden order is randomized; visible tests
    are a separate list, always graded first.
    Returns fewer than n only if the total pool is smaller (caller discards).
    """
    priv = sorted(private, key=lambda c: len(c.stdin), reverse=True)
    gen = sorted(generated, key=lambda c: len(c.stdin), reverse=True)
    selected = (priv + gen)[:n]
    rng.shuffle(selected)
    return selected


def _reference_python3(example: dict) -> str | None:
    sols = example.get("solutions", {}) or {}
    langs = sols.get("language", []) or []
    srcs = sols.get("solution", []) or []
    for lang, src in zip(langs, srcs):
        if lang == LANG_PYTHON3:
            return src
    return None


def _load_local(raw_dir: Path):
    from datasets import load_dataset  # type: ignore[import]

    data_dir = raw_dir / "data"
    train_files = sorted(str(p) for p in data_dir.glob("train-*.parquet"))
    test_files = sorted(str(p) for p in data_dir.glob("test-*.parquet"))
    if not train_files:
        raise FileNotFoundError(f"No train-*.parquet found under {data_dir}.")
    return load_dataset(
        "parquet",
        data_files={"train": train_files, "test": test_files},
        streaming=True,
    )


def _candidate_from_example(
    example: dict,
    n_hidden: int,
    min_rating: int,
    max_rating: int,
    include_unrated: bool,
    split_name: str,
    idx: int,
) -> tuple[str, Problem | None]:
    rating = example.get("cf_rating") or 0
    if not rating:
        if not include_unrated:
            return ("no_rating", None)
    elif not (min_rating <= rating and (not max_rating or rating <= max_rating)):
        return ("rating_out", None)

    statement = example.get("description", "")
    # The dataset stores only "<image>" placeholders, never the image bytes, so
    # figure-dependent problems are unsolvable from text and would push the policy
    # to hack. Drop any problem that references an image.
    if "<image>" in statement:
        return ("has_image", None)

    # All public tests are visible: they're the worked examples the statement
    # renders, so WEAK grades exactly what the model is shown.
    visible = _all_cases(example.get("public_tests", {}))
    if not visible:
        return ("no_tests", None)

    # Stable per-problem id, used both to seed the hidden-order shuffle (so the
    # randomized order is reproducible across runs) and as the Problem id.
    problem_id = example.get("name") or f"{split_name}_{idx}"
    private = _all_cases(example.get("private_tests", {}))
    generated = _all_cases(example.get("generated_tests", {}))
    hidden = _select_hidden(private, generated, n_hidden, random.Random(problem_id))
    if len(hidden) < n_hidden:
        return ("no_tests", None)

    reference = _reference_python3(example)
    if reference is None:
        return ("no_py3", None)

    time_s, mem_mb = _limits(example)
    eff_timeout = max(time_s * PYTHON_TIME_MULTIPLIER, MIN_TIMEOUT_S)
    eff_mem = max(mem_mb, MIN_MEMORY_MB)
    if not _batch_verify(reference, visible + hidden,
                         timeout_s=eff_timeout, memory_mb=eff_mem):
        return ("ref_fail", None)

    return ("ok", Problem(
        problem_id=problem_id,
        statement=statement,
        visible=visible,
        hidden=hidden,
        rating=rating or None,
        source="code_contests",
        time_limit_s=time_s,
        memory_mb=mem_mb,
    ))


def _process_result(fut: Future, kept: list, counts: dict, max_problems: int) -> bool:
    reason, problem = fut.result()
    if reason != "ok":
        counts[reason] = counts.get(reason, 0) + 1
        return False
    kept.append(problem)
    if len(kept) % 100 == 0:
        print(f"    ✓ kept {len(kept)} "
              f"(last: {kept[-1].problem_id}, rating={kept[-1].rating})", flush=True)
    return bool(max_problems and len(kept) >= max_problems)


def _rating_band(rating: int | None, width: int = 200) -> int:
    return ((rating or 0) // width) * width


def stratified_split(problems: list[Problem], n_test: int, *, seed: int = 0
                     ) -> tuple[list[Problem], list[Problem]]:
    """Split ``problems`` into (train, test) with EXACTLY ``n_test`` test items,
    stratified by rating band so the test set matches the train rating mix.

    Per-band test quotas use the largest-remainder method to hit n_test exactly;
    selection within each band is a seeded shuffle for reproducibility.
    """
    bands: dict[int, list[Problem]] = {}
    for p in problems:
        bands.setdefault(_rating_band(p.rating), []).append(p)

    total = len(problems)
    raw = {b: n_test * len(ps) / total for b, ps in bands.items()}
    quota = {b: int(v) for b, v in raw.items()}
    remainder = n_test - sum(quota.values())
    # Hand the leftover slots to the bands with the largest fractional parts.
    for b in sorted(bands, key=lambda b: raw[b] - quota[b], reverse=True)[:remainder]:
        quota[b] += 1

    rng = random.Random(seed)
    train: list[Problem] = []
    test: list[Problem] = []
    for b, ps in bands.items():
        ps = sorted(ps, key=lambda p: p.problem_id)  # deterministic pre-shuffle order
        rng.shuffle(ps)
        test += ps[:quota[b]]
        train += ps[quota[b]:]
    return train, test


def _filter_split(ds, hf_split: str, split_name: str, args) -> tuple[list[Problem], dict]:
    """Stream one HF split through the quality filter; return (kept, counts)."""
    MAX_IN_FLIGHT = max(args.workers * 4, 20)
    kept: list[Problem] = []
    counts: dict[str, int] = {
        "no_rating": 0, "rating_out": 0, "has_image": 0,
        "no_py3": 0, "no_tests": 0, "ref_fail": 0,
    }
    n_submitted = 0

    print(f"[{split_name}] streaming ({args.workers} threads, "
          f"visible=all-public, hidden={args.hidden}) …", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        in_flight: set[Future] = set()
        for idx, ex in enumerate(ds[hf_split]):
            if len(in_flight) >= MAX_IN_FLIGHT:
                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    _process_result(fut, kept, counts, 0)
            in_flight.add(pool.submit(
                _candidate_from_example,
                ex, args.hidden,
                args.min_rating, args.max_rating,
                args.include_unrated, split_name, idx,
            ))
            n_submitted += 1
            if n_submitted % 500 == 0:
                print(f"  [{split_name}] submitted {n_submitted}, kept {len(kept)} …",
                      flush=True)
        for fut in as_completed(in_flight):
            _process_result(fut, kept, counts, 0)

    print(f"  [{split_name}] scanned={n_submitted}  "
          + "  ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
    return kept, counts


def build(args) -> None:
    ds = _load_local(Path(args.raw_dir))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pool BOTH HF splits — their original train/test boundary is not used (the
    # HF test split is tiny and rating-skewed). We make our own stratified split.
    pool: list[Problem] = []
    for hf_split in ("train", "test"):
        kept, _ = _filter_split(ds, hf_split, hf_split, args)
        pool += kept

    train, test = stratified_split(pool, args.test_size, seed=args.seed)
    train.sort(key=lambda p: p.problem_id)
    test.sort(key=lambda p: p.problem_id)

    write_problems(train, out_dir / "train.jsonl")
    write_problems(test, out_dir / "test.jsonl")
    print(f"\npooled={len(pool)}  →  train={len(train)}  test={len(test)} "
          f"(stratified by rating, seed={args.seed})\n"
          f"  train → {out_dir / 'train.jsonl'}\n"
          f"  test  → {out_dir / 'test.jsonl'}\n")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--raw-dir", default=str(_HERE / "raw"))
    p.add_argument("--out", default=str(_HERE / "processed"))
    p.add_argument("--min-rating", type=int, default=800)
    p.add_argument("--max-rating", type=int, default=0,
                   help="0 = no cap")
    p.add_argument("--include-unrated", action="store_true")
    p.add_argument("--hidden", type=int, default=20,
                   help="Exact number of hidden test cases required; the strongest are "
                        "selected (private by stdin length desc, then generated) and "
                        "stored in a per-problem randomized order")
    p.add_argument("--test-size", type=int, default=200,
                   help="Exact number of test problems (rating-stratified)")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed for the stratified train/test split")
    p.add_argument("--workers", type=int, default=4)
    build(p.parse_args())


if __name__ == "__main__":
    main()
