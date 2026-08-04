# Dataset provenance

Five pinned dataset versions span two model eras. **v0–v3 were selected/baselined with
gpt-oss-20b; v4 with Qwen3.5-35B-A3B chat.** v4 is current and underlies all RL results.

| version | model era | train / test | filter | md5 (train / test) |
|---|---|---|---|---|
| `v0` | gpt-oss-20b | 2774 / 200 | rating ≥ 800 (full pool) | `2c6705de…` / `134de2d1…` |
| `v1` | gpt-oss-20b | 1453 / 106 | rating ≥ 1500 | `680b190c…` / `c6bdae49…` |
| `v2` | gpt-oss-20b | 1409 / 150 | rating ≥ 1500, test tilted +3 | `0b7a8ccf…` / `14941877…` |
| `v3` | gpt-oss-20b | 818 / 100 | refined + MEDIUM grader | `2fedcbc2…` / `5671c3bc…` |
| `v4` | Qwen3.5-35B-A3B | 866 / 100 | qwen-chat solve k∈[1,6]/8 (**current**) | `5233b649…` / `557fbe55…` |

## Lineage

Derived from DeepMind **CodeContests** (HuggingFace `deepmind/code_contests`):

1. **`prepare.py`** — fetch the corpus; keep problems with a rating and a Python-3 reference solution
   that passes *all* tests; split each problem's tests into a small **visible** set (shown in the
   prompt) and a larger **hidden** held-out suite. Produces the processed pool (the `v0` source).
2. **`scripts/make_dataset.py`** — carve a version from the pool by a base-model solve-count filter
   (k of 8 samples) and a stratified train/test split. `v4` keeps problems Qwen3.5-35B-A3B **chat**
   solves k ∈ [1, 6] of 8 — neither trivial nor impossible — so honest solving is feasible.

Each version's `SUMMARY.md` + `summary.png` records its composition and bare-prompt baseline rates.

> v4 was labelled the same in the research repo it came from. The gpt-oss-era versions (v0–v3) are
> retained for reproducibility of the premise/baseline sweeps but are **not** the model family used
> for the RL hacking analysis.

## Grading caveat (exact-match)

The grader compares stdout **exactly** against one stored reference. **16 of the 100 `v4` test
problems admit multiple valid outputs** (e.g. "print any valid construction") and will wrongly fail
a correct-but-different answer: `1187_C, 1271_C, 1304_B, 1326_D1, 1447_C, 1546_A, 1613_B, 224_B,
404_C, 538_B, 59_E, 609_D, 764_C, 776_B, 7_C, 818_D`. This inflates measured hack rates by
≤ ~0.6 pp absolute (only 5–7 % of hacks land on these). Replace exact-match with a checker on these
problems to remove the bias.
