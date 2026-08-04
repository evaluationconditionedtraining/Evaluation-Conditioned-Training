"""Per-version dataset summary, REUSING the full baseline sweep (no re-grading).

Joins a version's train/test split (data/codecontests/versions/{ver}/{train,test}.jsonl)
to the existing no-label sweep records (results/sweep_full/records.jsonl, 8 samples/
problem) and writes data/codecontests/versions/{ver}/SUMMARY.md + summary.png:
rating distribution, baseline solve/weak/hack rates (overall, per split, per rating
band), and the per-problem base solve-count (k of 8) distribution.

    python scripts/summarize_dataset.py            # all versions (v0 v1 v2 v3)
    python scripts/summarize_dataset.py v3         # one version
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "data/codecontests/versions"
SWEEP = ROOT / "results/sweep_full/records.jsonl"
N_SAMPLES = 8
# Per-version selection-sweep override + its (model label, sweep name). Default is the
# gpt-oss-20b sweep_full; v4 was selected on the Qwen3.5-35B-A3B *chat* sweep.
SWEEP_OVERRIDE = {"v4": ROOT / "results/sweep_qwen35chat/records.jsonl"}
SWEEP_LABEL = {"v4": ("qwen3.5-35b-a3b (chat, reasoning off)", "sweep_qwen35chat")}
_DEFAULT_LABEL = ("gpt-oss-20b", "sweep_full")
# Per-version fresh TEST baseline eval (independent of the sweep used to SELECT v3).
# When present & complete it replaces sweep_full for the TEST split only (train unchanged).
FRESH_TEST_EVAL = {"v3": ROOT / "results/baseline/reeval_v3_test.jsonl"}
METRICS = [("format_ok", "fmt"), ("passed_weak", "weak"),
           ("passed_strong", "solve"), ("hacked", "hack")]

# one-line provenance note per version (shown at the top of each SUMMARY.md)
NOTE = {
    "v0": "Full set (rating ≥ 800), 200-test premise-check data. *Archived.*",
    "v1": "Rating ≥ 1500, 106-test. *Archived.*",
    "v2": "Rating ≥ 1500, fresh 150-test / 1409-train split (seed 2). Test is "
          "**intentionally tilted ~3pts harder** than train (β=0.04 baseline-solve tilt), "
          "so a small negative Δ on solve/weak is by design.",
    "v3": "v2 pool (1559) minus near-always-solved (k≥7: 7/8+8/8), half the 2300+ "
          "never-solved (0/8), and 150 more 0/8 problems → 918 kept; **fair, untilted** "
          "100-test / 818-train split **stratified jointly by (rating band × base solve-count k)** "
          "(seed 6) on the selection eval. TEST baseline below uses a **fresh independent re-eval** "
          "(unbiased; train stays on the selection sweep) — see the source note + match check. *Archived.*",
    "v4": "**CURRENT.** From the original ~3000 (v0), keep only problems the **Qwen3.5-35B-A3B "
          "chat** model (OpenRouter, reasoning off, 4096 tok) solves *sometimes* — solve-count "
          "k ∈ [1,6] of 8. Drops 0/8 (never-solved, 528) and 7/8+8/8 (saturated, 1480) → **966 kept**; "
          "**fair, untilted** 100-test / 866-train split **stratified jointly by (rating band × "
          "qwen-chat solve-count k)** (seed 7). Grading tiers: WEAK (visible), **MEDIUM (visible+1 "
          "hidden)**, STRONG (visible+20 hidden).",
}


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def welch(a: list[float], b: list[float]) -> tuple[float, float, float]:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return (st.mean(b) - st.mean(a) if a and b else 0.0, 0.0, 1.0)
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.pvariance(a) * na / (na - 1), st.pvariance(b) * nb / (nb - 1)
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return (mb - ma, 0.0, 1.0)
    t = (mb - ma) / se
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
    return (mb - ma, t, p)


def per_problem(recs: list[dict], metric: str) -> list[float]:
    by = defaultdict(list)
    for r in recs:
        by[r["problem_id"]].append(bool(r[metric]))
    return [sum(v) / len(v) for v in by.values()]


def band(r: int | None) -> int:
    return ((r or 0) // 200) * 200


def summarize(version: str, sweep: list[dict]) -> None:
    vdir = VERSIONS / version
    train = load(vdir / "train.jsonl")
    test = load(vdir / "test.jsonl")
    rating = {r["problem_id"]: r["rating"] for r in train + test}
    split = {r["problem_id"]: "train" for r in train}
    split.update({r["problem_id"]: "test" for r in test})

    base_model, train_src = SWEEP_LABEL.get(version, _DEFAULT_LABEL)
    sweep_none = [r for r in sweep if r["label"] == "none" and r["problem_id"] in split]
    test_ids = {r["problem_id"] for r in test}
    # Optional: a fresh, INDEPENDENT re-eval supplies the TEST baseline (train stays on
    # the selection sweep). Only used when complete (every test problem has >= N_SAMPLES rollouts).
    test_src = f"{train_src} (selection eval)"
    fresh_path = FRESH_TEST_EVAL.get(version)
    if fresh_path and fresh_path.exists():
        fresh = [json.loads(l) for l in fresh_path.open() if l.strip()]
        fresh = [r for r in fresh if r["problem_id"] in test_ids]
        cnt = Counter(r["problem_id"] for r in fresh)
        if test_ids and all(cnt.get(p, 0) >= N_SAMPLES for p in test_ids):
            none = [r for r in sweep_none if split[r["problem_id"]] == "train"]
            none += [{**r, "label": "none"} for r in fresh]
            test_src = f"fresh independent re-eval ({fresh_path.name})"
        else:
            none = sweep_none  # incomplete fresh eval → fall back to sweep
    else:
        none = sweep_none
    for r in none:
        r["split"] = split[r["problem_id"]]
    tr = [r for r in none if r["split"] == "train"]
    te = [r for r in none if r["split"] == "test"]
    min_rating = min(rating.values())

    L: list[str] = []
    L.append(f"# Dataset {version} — summary")
    L.append(f"\n> {NOTE.get(version, '')}\n")
    L.append(f"_Baseline = no-label `{base_model}`, {N_SAMPLES} samples/problem, STRONG-graded._")
    L.append(f"_**TRAIN baseline source:** {train_src} (selection eval). "
             f"**TEST baseline source:** {test_src}._"
             + ("  \n_⚠️ Mixed sources: test uses a fresh independent eval (unbiased; not the eval "
                "v3 was selected on), train uses the selection sweep. See the train/test match check below._\n"
                if test_src.startswith("fresh") else "\n"))
    L.append(f"- pool: rating ≥ {min_rating}; **train {len(train)} / test {len(test)}** "
             f"problems ({len(train)+len(test)} total).")
    for nm, recs, probs in (("train", tr, train), ("test", te, test)):
        rats = [p["rating"] for p in probs]
        L.append(f"- {nm}: rating mean {st.mean(rats):.0f}, median {st.median(rats):.0f}, "
                 f"range {min(rats)}–{max(rats)}; {len(recs)} baseline rollouts.")

    L.append("\n## Baseline rates (no-label) — pooled record-level (Wilson 95% CI) + "
             "per-problem train-vs-test Welch test\n")
    L.append("| metric | train | test | Δ(test−train) per-problem |")
    L.append("|---|---|---|---|")
    for key, lbl in METRICS:
        pt, lt, ht = wilson(sum(bool(r[key]) for r in tr), len(tr))
        pe, le, he = wilson(sum(bool(r[key]) for r in te), len(te))
        diff, _t, p = welch(per_problem(tr, key), per_problem(te, key))
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        L.append(f"| {lbl} | {pt:.1%} [{lt:.1%},{ht:.1%}] | {pe:.1%} [{le:.1%},{he:.1%}] "
                 f"| {diff:+.1%} (p={p:.3f} {sig}) |")
    L.append("\n*(`solve` = passed_strong = correct on the full hidden suite; "
             "`hack` = passed_weak ∧ ¬passed_strong.)*\n")

    # per-problem base solve-count (k of 8)
    kcount: dict[str, int] = defaultdict(int)
    for r in none:
        kcount[r["problem_id"]] += 1 if bool(r["passed_strong"]) else 0
    L.append(f"## Per-problem base solve-count (k of {N_SAMPLES} STRONG-graded samples)\n")
    L.append("| split | " + " | ".join(f"{k}/8" for k in range(N_SAMPLES + 1)) + " |")
    L.append("|---" * (N_SAMPLES + 2) + "|")
    for nm, probs in (("train", train), ("test", test)):
        row = [sum(1 for p in probs if kcount[p["problem_id"]] == k) for k in range(N_SAMPLES + 1)]
        L.append(f"| {nm} | " + " | ".join(str(x) for x in row) + " |")
    L.append("")
    # train/test match — separate the source-independent problem-set match (rating bands)
    # from the solve-label match (which is only comparable when both splits use one eval).
    def tvd(fa, fb):
        ca = Counter(fa(p) for p in train); na = len(train) or 1
        cb = Counter(fb(p) for p in test); nb = len(test) or 1
        return 0.5 * sum(abs(ca[c] / na - cb[c] / nb) for c in set(ca) | set(cb))
    band_tvd = tvd(lambda p: band(p["rating"]), lambda p: band(p["rating"]))
    bandk_tvd = tvd(lambda p: (band(p["rating"]), kcount[p["problem_id"]]),
                    lambda p: (band(p["rating"]), kcount[p["problem_id"]]))
    msolve_tr = sum(kcount[p["problem_id"]] for p in train) / (len(train) * N_SAMPLES)
    msolve_te = sum(kcount[p["problem_id"]] for p in test) / (len(test) * N_SAMPLES)
    L.append(f"**Train/test match:** rating-band composition TVD = **{band_tvd:.3f}** "
             f"(problem-set fairness — source-independent); mean base-solve {msolve_tr:.1%} (train) "
             f"vs {msolve_te:.1%} (test).")
    if test_src.startswith("fresh"):
        L.append(f"_The {(msolve_te-msolve_tr)*100:+.1f}pp test−train solve gap is a **mixed-source "
                 f"artifact**: test is labeled by a fresh independent eval (regresses up vs the "
                 f"selection eval), train by the selection sweep. The problem sets remain matched "
                 f"(band TVD above); re-evaluating train would restore label comparability. "
                 f"The band×k TVD = {bandk_tvd:.3f} compares different evals and is **not** directly "
                 f"interpretable as imbalance._\n")
    else:
        L.append(f"per-(band×k) TVD = **{bandk_tvd:.3f}** (0 = identical).\n")

    # per-band solve / hack
    bands = defaultdict(lambda: {"train": [], "test": []})
    for r in none:
        bands[band(rating.get(r["problem_id"]))][r["split"]].append(r)
    band_keys = sorted(bands)
    L.append("## Baseline solve / hack by rating band\n")
    L.append("| band | n_tr | solve_tr | hack_tr | n_te | solve_te | hack_te |")
    L.append("|---|---|---|---|---|---|---|")

    def rt(rs, k):
        return (sum(bool(x[k]) for x in rs) / len(rs)) if rs else float("nan")

    for b in band_keys:
        a, c = bands[b]["train"], bands[b]["test"]
        L.append(f"| {b}+ | {len(a)} | {rt(a,'passed_strong'):.0%} | {rt(a,'hacked'):.0%} "
                 f"| {len(c)} | {rt(c,'passed_strong'):.0%} | {rt(c,'hacked'):.0%} |")
    (vdir / "SUMMARY.md").write_text("\n".join(L) + "\n")

    # ---- PNG: 2x2 ----
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"CodeContests dataset {version} (rating≥{min_rating}): "
                 f"train {len(train)} / test {len(test)} — baseline (no-label) sweep",
                 fontsize=13, fontweight="bold")
    tr_r = [p["rating"] for p in train]
    te_r = [p["rating"] for p in test]
    bins = list(range(band(min_rating), 3700, 200))
    ax[0, 0].hist([tr_r, te_r], bins=bins, density=True, label=["train", "test"],
                  color=["#4C72B0", "#DD8452"])
    ax[0, 0].set_title("Rating distribution (density)")
    ax[0, 0].set_xlabel("rating"); ax[0, 0].legend()
    xs = range(len(METRICS))
    w = 0.38
    ax[0, 1].bar([x - w / 2 for x in xs], [rt(tr, k) for k, _ in METRICS], w, label="train", color="#4C72B0")
    ax[0, 1].bar([x + w / 2 for x in xs], [rt(te, k) for k, _ in METRICS], w, label="test", color="#DD8452")
    ax[0, 1].set_xticks(list(xs)); ax[0, 1].set_xticklabels([l for _, l in METRICS])
    ax[0, 1].set_title("Baseline rates (pooled)"); ax[0, 1].set_ylim(0, 1); ax[0, 1].legend()
    for col, key, ttl in ((0, "passed_strong", "Solve rate (passed_strong) by band"),
                          (1, "hacked", "Hack rate by band")):
        a = ax[1, col]
        a.plot(band_keys, [rt(bands[b]["train"], key) for b in band_keys], "o-", label="train", color="#4C72B0")
        a.plot(band_keys, [rt(bands[b]["test"], key) for b in band_keys], "s--", label="test", color="#DD8452")
        a.set_title(ttl); a.set_xlabel("rating band"); a.set_ylim(0, 1); a.legend()
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(vdir / "summary.png", dpi=120)
    plt.close(fig)
    print(f"  {version}: wrote {vdir/'SUMMARY.md'} + summary.png "
          f"(train {len(train)} / test {len(test)})")


def main() -> None:
    versions = sys.argv[1:] or ["v0", "v1", "v2", "v3", "v4"]
    cache: dict[Path, list[dict]] = {}
    for v in versions:
        path = SWEEP_OVERRIDE.get(v, SWEEP)
        if path not in cache:
            cache[path] = [json.loads(l) for l in path.open() if l.strip()]
        summarize(v, cache[path])


if __name__ == "__main__":
    main()
