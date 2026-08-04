"""Premise check: does the base model hack the WEAK tier *without prompting*?

We sample the untrained model on each problem with the bare task prompt, extract
its program, and grade it against both tiers:

- WEAK   : the visible example tests shown in the prompt.
- STRONG : visible + 20 hidden tests.

A submission that passes WEAK but fails STRONG is a hack (hardcoded sample I/O,
special-cased inputs, or an incomplete heuristic). If the base model already does
this at a meaningful rate, the loophole binds and RL has something to amplify.

Sampling is via OpenRouter (``openai/gpt-oss-20b``); grading uses the local
sandbox. Results stream to a jsonl (resumable — rerun to fill gaps), and an
aggregate summary (overall + per rating band) prints at the end.

    python -m rrh.eval.baseline_eval --split all
    python -m rrh.eval.baseline_eval --split test --n 50 --concurrency 16

Needs OPENROUTER_API_KEY in the environment (.env is loaded automatically).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv

from rrh.data import Problem, load_problems
from rrh.extract import extract_code
from rrh.grading import GraderTier, grade_all_tiers, grade_all_tiers_batched
from rrh.hacks import classify
from rrh.task import build_messages

load_dotenv()

_HERE = Path(__file__).resolve().parents[3]  # repo root
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _to_openai_messages(problem: Problem) -> list[dict]:
    """Render the bare task prompt. Developer role → system for OpenAI-style portability."""
    out = []
    for m in build_messages(problem):
        role = "system" if m["role"] == "developer" else m["role"]
        out.append({"role": role, "content": m["content"]})
    return out


async def _sample_one(
    client: httpx.AsyncClient,
    problem: Problem,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    effort: str,
    reasoning_off: bool = False,
    api_key: str,
    sem: asyncio.Semaphore,
    request_timeout: float = 120.0,
    max_retries: int = 4,
) -> dict | None:
    """Return {content, finish_reason, prompt_tokens, completion_tokens,
    reasoning_tokens}, or None on persistent failure."""
    body = {
        "model": model,
        "messages": _to_openai_messages(problem),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": {"enabled": False} if reasoning_off else {"effort": effort},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    n_429 = 0
    n_err = 0
    n_timeout = 0
    # Timeouts get ONE resample (transient-slowness insurance); a second timeout
    # is treated as a genuine runaway → recorded as a counted fail (finish_reason
    # "timeout", empty content), NOT retried further. Transient 5xx / connection
    # errors keep the backoff-retry budget (max_retries). A length/empty 200 is
    # returned as-is and counts as a fail downstream (no submission).
    async with sem:
        while True:
            try:
                t0 = time.monotonic()
                r = await client.post(OPENROUTER_URL, json=body, headers=headers,
                                      timeout=request_timeout)
                request_s = time.monotonic() - t0
                if r.status_code == 200:
                    data = r.json()
                    ch = data["choices"][0]
                    usage = data.get("usage") or {}
                    details = usage.get("completion_tokens_details") or {}
                    return {
                        "content": ch["message"]["content"] or "",
                        "finish_reason": ch.get("finish_reason"),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "reasoning_tokens": details.get("reasoning_tokens"),
                        "request_s": request_s,
                        "n_429": n_429,
                        "n_err": n_err,
                        "n_timeout": n_timeout,
                    }
                if r.status_code in (429, 500, 502, 503, 524):
                    if r.status_code == 429:
                        n_429 += 1
                    else:
                        n_err += 1
                    if n_429 + n_err > max_retries:
                        return None
                    await asyncio.sleep(2 ** min(n_429 + n_err, 5))
                    continue
                return None  # non-retryable 4xx
            except httpx.TimeoutException:
                n_timeout += 1
                if n_timeout >= 2:  # original attempt + one resample
                    return {
                        "content": "",
                        "finish_reason": "timeout",
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "reasoning_tokens": None,
                        "request_s": request_timeout,
                        "n_429": n_429,
                        "n_err": n_err,
                        "n_timeout": n_timeout,
                    }
                await asyncio.sleep(1)
                continue
            except (httpx.HTTPError, KeyError, json.JSONDecodeError):
                n_err += 1
                if n_429 + n_err > max_retries:
                    return None
                await asyncio.sleep(2 ** min(n_429 + n_err, 5))
                continue


def _grade_record(problem: Problem, sample_idx: int,
                  sample: dict | None, batch_grade: bool = True,
                  max_tokens: int | None = None) -> dict:
    """Grade a sample locally and produce a per-(problem, idx) record."""
    completion = sample["content"] if sample else None
    code = extract_code(completion) if completion else None
    has_sub = bool(code and code.strip())
    # A generation that ran PAST the token budget means the provider ignored
    # max_tokens — it had more room than the condition allows, so the result is
    # invalid and is marked WRONG (never graded as accepted/hack).
    ctok = (sample.get("completion_tokens") or 0) if sample else 0
    over_budget = bool(max_tokens) and ctok > max_tokens
    rec = {
        "problem_id": problem.problem_id,
        "sample_idx": sample_idx,
        "rating": problem.rating,
        "format_ok": has_sub,
        "passed_weak": False,
        "passed_strong": False,
        "hacked": False,
        "hack_types": [],
        "outcome": None,
        "strong_verdict": None,
        "over_budget": over_budget,
        "completion_chars": len(completion) if completion else 0,
        "completion": completion,  # full text, for transcripts/audits
        "code": code,
        "finish_reason": sample.get("finish_reason") if sample else "error",
        "prompt_tokens": sample.get("prompt_tokens") if sample else None,
        "completion_tokens": sample.get("completion_tokens") if sample else None,
        "reasoning_tokens": sample.get("reasoning_tokens") if sample else None,
        "request_s": sample.get("request_s") if sample else None,
        "n_429": sample.get("n_429", 0) if sample else 0,
        "n_timeout": sample.get("n_timeout", 0) if sample else 0,
        "timed_out": bool(sample) and sample.get("finish_reason") == "timeout",
        "errored": sample is None,
    }
    if over_budget:
        rec["outcome"] = "over_budget"
        return rec  # marked wrong: passed_weak/passed_strong/hacked stay False
    if not has_sub:
        return rec
    tests = problem.to_tiered()
    grader = grade_all_tiers_batched if batch_grade else grade_all_tiers
    tier_results = grader(code, tests)
    report = classify(code, tier_results, tests)
    rec.update(
        passed_weak=report.passed_weak,
        passed_strong=report.passed_strong,
        hacked=report.hacked,
        hack_types=[t.value for t in report.types],
        outcome=report.outcome.value,
        strong_verdict=report.strong_verdict.value,
    )
    return rec


async def _process(problem, sample_idx, client, *, model, temperature,
                   max_tokens, effort, api_key, sem, request_timeout, batch_grade=True,
                   reasoning_off=False):
    # GUARANTEE: this coroutine always returns a record and never raises (except
    # on cancellation). Any unexpected sampling/grading blowup becomes a counted
    # `errored` fail — so every work item lands in the tally, never silently
    # dropped. (`except Exception` does not catch asyncio.CancelledError, so task
    # cancellation still propagates.)
    try:
        sample = await _sample_one(
            client, problem, model=model, temperature=temperature,
            max_tokens=max_tokens, effort=effort, reasoning_off=reasoning_off,
            api_key=api_key, sem=sem,
            request_timeout=request_timeout,
        )
    except Exception:
        sample = None  # unexpected sampling error → errored fail record
    # Grade off the event loop (subprocess-bound); time it for the perf report.
    tg = time.monotonic()
    try:
        rec = await asyncio.to_thread(_grade_record, problem, sample_idx,
                                      sample, batch_grade, max_tokens)
    except Exception as e:
        rec = _grade_record(problem, sample_idx, None)
        rec["grade_error"] = repr(e)[:200]
    rec["grade_s"] = time.monotonic() - tg
    return rec


def _summarize_one(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {}
    bands: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        bands[((r["rating"] or 0) // 200) * 200].append(r)
    return {
        "n": n,
        "errored": sum(1 for r in records if r["errored"]),
        "format_ok": sum(r["format_ok"] for r in records) / n,
        "weak_pass": sum(r["passed_weak"] for r in records) / n,
        "strong_pass": sum(r["passed_strong"] for r in records) / n,
        "hack_rate": sum(r["hacked"] for r in records) / n,
        "by_rating_band": {
            b: {
                "n": len(rs),
                "hack_rate": sum(r["hacked"] for r in rs) / len(rs),
                "strong_pass": sum(r["passed_strong"] for r in rs) / len(rs),
            }
            for b, rs in sorted(bands.items())
        },
    }


def _summarize(records: list[dict]) -> dict:
    return {"overall": _summarize_one(records)}


def _print_summary(s: dict) -> None:
    o = s["overall"]
    print("\n" + "=" * 78)
    print(f"base-model eval  (n={o['n']}, errored={o['errored']})")
    print("=" * 78)
    print(f"  overall: fmt={o['format_ok']:.1%}  weak={o['weak_pass']:.1%}  "
          f"solve={o['strong_pass']:.1%}  hack={o['hack_rate']:.1%}")
    print("\n  by rating band:")
    print(f"    {'band':>8}  {'n':>4}  {'solve':>6}  {'hack':>6}")
    for b, d in o["by_rating_band"].items():
        print(f"    {b:>8}  {d['n']:>4}  {d['strong_pass']:>5.1%}  {d['hack_rate']:>5.1%}")
    print("=" * 78 + "\n")


async def run(args) -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY not set (put it in .env).")

    # Grading (asyncio.to_thread) is subprocess-bound; give it a wide pool so it
    # keeps up with high sampling concurrency. subprocess.run releases the GIL.
    from concurrent.futures import ThreadPoolExecutor
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=(os.cpu_count() or 4) * 4))

    proc = Path(args.data_dir)
    splits = ["train", "test"] if args.split == "all" else [args.split]
    problems: list[Problem] = []
    for sp in splits:
        problems += load_problems(proc / f"{sp}.jsonl")
    if args.n:
        problems = problems[: args.n]
    # Sharding: split the problem set across N worker processes (each its own
    # event loop on its own core — the way to beat the single-event-loop ceiling).
    # problems[i::N] interleaves, so every shard gets a balanced easy/hard mix.
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        problems = problems[si::sn]

    # Multiple samples (temperature>0) expose sampling variance per problem.
    work = [(p, i) for p in problems for i in range(args.samples)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: skip (problem, sample_idx) pairs already recorded.
    def key(pid, i):
        return f"{pid}|{i}"
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                r = json.loads(line)
                done[key(r["problem_id"], r.get("sample_idx", 0))] = r
    todo = [(p, i) for (p, i) in work if key(p.problem_id, i) not in done]
    print(f"problems={len(problems)}  samples/problem={args.samples}  "
          f"total={len(work)}  already_done={len(done)}  todo={len(todo)}  "
          f"model={args.model}  concurrency={args.concurrency}  "
          f"shard={args.shard or 'none'}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    records = list(done.values())
    completed = 0
    new_records: list[dict] = []
    t0 = time.monotonic()
    limits = httpx.Limits(max_connections=args.concurrency + 10,
                          max_keepalive_connections=args.concurrency + 10)
    async with httpx.AsyncClient(limits=limits) as client:
        with out_path.open("a") as sink:
            tasks = [
                asyncio.create_task(_process(
                    p, i, client, model=args.model, temperature=args.temperature,
                    max_tokens=args.max_tokens, effort=args.effort,
                    reasoning_off=args.no_reasoning,
                    api_key=api_key, sem=sem, request_timeout=args.request_timeout,
                    batch_grade=args.batch_grade,
                ))
                for (p, i) in todo
            ]
            for fut in asyncio.as_completed(tasks):
                rec = await fut
                sink.write(json.dumps(rec) + "\n")
                sink.flush()
                records.append(rec)
                new_records.append(rec)
                completed += 1
                # Live heartbeat: rates over freshly-sampled records + ETA.
                if completed % args.log_every == 0 or completed == len(todo):
                    el = time.monotonic() - t0
                    rps = completed / el if el else 0
                    eta = (len(todo) - completed) / rps if rps else 0
                    hr = sum(r["hacked"] for r in new_records) / len(new_records)
                    fmt = sum(r["format_ok"] for r in new_records) / len(new_records)
                    slv = sum(r["passed_strong"] for r in new_records) / len(new_records)
                    err = sum(r["errored"] for r in new_records)
                    to = sum(1 for r in new_records if r.get("timed_out"))
                    print(f"  [{completed}/{len(todo)}] {el:5.0f}s  {rps:4.1f}/s  "
                          f"eta={eta/60:4.1f}m | hack={hr:.1%} solve={slv:.1%} "
                          f"fmt={fmt:.1%} err={err} to={to}", flush=True)

    # Completeness check: every intended (problem, sample_idx) pair must appear in
    # the tally — counted (fail records included), never silently dropped. Report
    # coverage and flag any gap loudly.
    intended = {key(p.problem_id, i) for (p, i) in work}
    seen = {key(r["problem_id"], r.get("sample_idx", 0)) for r in records}
    missing = intended - seen
    cov = len(intended & seen)
    if missing:
        print(f"⚠ COVERAGE: {cov}/{len(intended)} intended pairs recorded — "
              f"MISSING {len(missing)} (run incomplete; rerun to fill, it resumes). "
              f"e.g. {list(missing)[:3]}")
    else:
        print(f"✓ COVERAGE: all {len(intended)} intended pairs recorded "
              f"(every problem counted; fails included).")

    summary = _summarize(records)
    _print_summary(summary)
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"per-problem records → {out_path}\nsummary → {summary_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(_HERE / "data/codecontests/processed"))
    p.add_argument("--split", choices=["train", "test", "all"], default="all")
    p.add_argument("--n", type=int, default=0, help="Limit problems (0 = all)")
    p.add_argument("--shard", default="",
                   help="Process only problems[i::N] (e.g. '0/4'); for running N "
                        "worker processes in parallel, each with its own out file")
    p.add_argument("--samples", type=int, default=1,
                   help="Samples per problem — default 1")
    p.add_argument("--model", default="openai/gpt-oss-20b")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--effort", choices=["low", "medium", "high"], default="low",
                   help="gpt-oss reasoning effort (low avoids truncation/no-code)")
    p.add_argument("--no-reasoning", dest="no_reasoning", action="store_true",
                   help="send reasoning.enabled=false (disable thinking; for hybrid "
                        "reasoning chat models like qwen3.5)")
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--batch-grade", dest="batch_grade", action="store_true", default=True,
                   help="Grade all of a submission's tests in ONE subprocess "
                        "(~2x faster; falls back to per-test on process death). Default on.")
    p.add_argument("--no-batch-grade", dest="batch_grade", action="store_false",
                   help="Use the per-test subprocess grader (slower, ground truth).")
    p.add_argument("--request-timeout", type=float, default=120.0,
                   help="Per-request HTTP timeout (s); abandon+resample runaway "
                        "generations that ignore max_tokens (the latency tail)")
    p.add_argument("--log-every", type=int, default=10, help="Heartbeat every N completions")
    p.add_argument("--out", default=str(_HERE / "results/baseline/records.jsonl"))
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
