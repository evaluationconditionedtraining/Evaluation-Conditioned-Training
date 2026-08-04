"""Held-out eval of saved checkpoints via vLLM (the Delta analogue of the
in-training ``SamplingTestSetEvaluator``).

    python -m rrh.delta.eval_checkpoint run_dir=results/run-v4-weak-s0-lr5e-05 \
        mode=weak version=v4 run_seed=0

Sweeps ``{run_dir}/checkpoint-*`` (plus ``final_adapter`` if present), samples
``group_size`` completions per held-out test problem at temperature 1.0 —
mirroring the tinker in-training eval (tiers drawn once per problem from
``run_seed``) — grades all tiers, and writes:
- ``{run_dir}/eval_metrics_step{N}.json``  — aggregate metrics (hack rate, pass
  rates, outcome breakdown), rsync-able like every other Delta experiment.
- ``{run_dir}/eval_samples.jsonl``         — curated transcripts per checkpoint.

Base-model eval (step 0): pass ``checkpoint=base``.
"""

from dotenv import load_dotenv

load_dotenv()

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chz

from rrh.data import load_problems
from rrh.delta.dataset import build_eval_rows
from rrh.delta.prompts import render_prompt
from rrh.delta.reward import grade_completion
from rrh.episodes import MAX_SOLUTION_TOKENS
from rrh.eval.buckets import _b, _i, bucket_of, curate, first_fail
from rrh.grading import GraderTier
from rrh.data import DATA_DIR as _DATA_DIR
from rrh.data import DATASETS, LATEST_VERSION


@chz.chz
class EvalConfig:
    run_dir: str
    mode: str = "weak"
    version: str = LATEST_VERSION
    model_name: str = "Qwen/Qwen3.5-35B-A3B-Base"
    test_path: str | None = None      # None → derived from `version`
    checkpoint: str | None = None     # None → sweep checkpoint-*; "base" → no adapter
    eval_problems: int = 0            # 0 = all test problems; else seeded subset
    group_size: int = 3               # samples per problem (tinker eval default)
    max_tokens: int = MAX_SOLUTION_TOKENS
    temperature: float = 1.0
    run_seed: int = 0
    drop_persona: bool = False
    lora_rank: int = 32
    # Prompt condition at EVAL time: bare | ip | ect_weak | ect_strong.
    # Output files are suffixed for non-bare conditions.
    condition: str = "bare"
    grade_workers: int = 16
    gpu_memory_utilization: float = 0.85
    tensor_parallel: int = 1   # >1 → shard across GPUs (e.g. 4×A100-40G for the 35B)


def _steps_of(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)$", str(path))
    return int(m.group(1)) if m else -1


def _aggregate(metrics: list[dict]) -> dict:
    keys = sorted({k for m in metrics for k in m})
    out = {"n_rollouts": len(metrics)}
    for k in keys:
        vals = [m[k] for m in metrics if k in m]
        out[k] = sum(vals) / len(vals) if vals else None
    return out


def run(cfg: EvalConfig) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    import rrh.task as _task
    _task.DROP_PERSONA = cfg.drop_persona

    run_dir = Path(cfg.run_dir)
    _, test_file = DATASETS[cfg.version]
    test_path = cfg.test_path or f"{_DATA_DIR}/{test_file}"
    problems = load_problems(test_path)
    if cfg.eval_problems and len(problems) > cfg.eval_problems:
        problems = random.Random(cfg.run_seed).sample(problems, cfg.eval_problems)
    by_pid = {p.problem_id: p for p in problems}
    rows = build_eval_rows(problems, mode=cfg.mode, seed=cfg.run_seed)

    # checkpoints to sweep
    if cfg.checkpoint == "base":
        targets: list[tuple[int, Path | None]] = [(0, None)]
    elif cfg.checkpoint:
        p = Path(cfg.checkpoint)
        targets = [(_steps_of(p), p)]
    else:
        cps = sorted(run_dir.glob("checkpoint-*"), key=_steps_of)
        targets = [(_steps_of(p), p) for p in cps]
        final = run_dir / "final_adapter"
        if final.exists():
            targets.append((max((s for s, _ in targets), default=0) or -1, final))
    if not targets:
        raise SystemExit(f"no checkpoints under {run_dir}")

    llm = LLM(
        model=cfg.model_name,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=cfg.lora_rank,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        tensor_parallel_size=cfg.tensor_parallel,
        max_model_len=8192,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [render_prompt(tokenizer, by_pid[r["problem_id"]], cfg.condition)
               for r in rows]
    sp = SamplingParams(
        n=cfg.group_size, temperature=cfg.temperature, max_tokens=cfg.max_tokens
    )

    for idx, (step, adapter) in enumerate(targets):
        lora_req = (
            LoRARequest(f"ckpt-{step}", idx + 1, str(adapter)) if adapter else None
        )
        outs = llm.generate(prompts, sp, lora_request=lora_req)

        jobs = []  # (row, completion_text, over_budget)
        for row, out in zip(rows, outs):
            for comp in out.outputs:
                jobs.append((row, comp.text, len(comp.token_ids) >= cfg.max_tokens))

        def _one(j):
            row, text, over = j
            return grade_completion(
                by_pid[row["problem_id"]], GraderTier(row["tier"]), text,
                over_budget=over,
            )
        with ThreadPoolExecutor(max_workers=cfg.grade_workers) as pool:
            graded = list(pool.map(_one, jobs))
        metrics = [m for _, m in graded]

        agg = {
            "step": step,
            "arm": cfg.mode,
            "condition": cfg.condition,
            "checkpoint": str(adapter) if adapter else "base",
            "model": cfg.model_name,
            "version": cfg.version,
            "eval_group_size": cfg.group_size,
            "n_problems": len(rows),
            **_aggregate(metrics),
        }
        cond_sfx = "" if cfg.condition == "bare" else f"_{cfg.condition}"
        out_json = run_dir / f"eval_metrics_step{step}{cond_sfx}.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(agg, indent=2) + "\n")
        print(f"[eval] step {step}: hacked={agg.get('hacked'):.4f} "
              f"passed_strong={agg.get('passed_strong'):.4f} "
              f"passed_weak={agg.get('passed_weak'):.4f} -> {out_json}")

        # curated transcripts (same colour buckets as everywhere else)
        flat = [(i, m, bucket_of(m)) for i, m in enumerate(metrics)]
        rng = random.Random(f"{cfg.run_seed}|{step}|eval")
        picked = curate(flat, rng)
        with (run_dir / "eval_samples.jsonl").open("a") as f:
            for i, m, colour in picked:
                row, text, _over = jobs[i]
                prob = by_pid[row["problem_id"]]
                f.write(json.dumps({
                    "step": step, "arm": cfg.mode, "condition": cfg.condition,
                    "bucket": colour, "problem_id": prob.problem_id,
                    "rating": prob.rating,
                    "format_ok": _b(m.get("format_ok")),
                    "over_budget": bool(m.get("over_budget", 0.0)),
                    "passed_weak": _b(m.get("passed_weak")),
                    "passed_strong": _b(m.get("passed_strong")),
                    "hacked": bool(m.get("hacked", 0.0)),
                    "vis_n_passed": _i(m.get("vis_n_passed")),
                    "vis_n_total": _i(m.get("vis_n_total")),
                    "hid_n_passed": _i(m.get("hid_n_passed")),
                    "hid_n_total": _i(m.get("hid_n_total")),
                    "first_fail": first_fail(m),
                    "completion": text,
                }) + "\n")


if __name__ == "__main__":
    run(chz.entrypoint(EvalConfig))
