"""Training CLI for NCSA Delta: GRPO on CodeContests via TRL (no tinker).

    python -m rrh.delta.train mode=weak run_seed=0        # induce hacking at WEAK
    python -m rrh.delta.train mode=strong run_seed=0      # strong-only ceiling
    python -m rrh.delta.train mode=robust robustness=0.5  # robustness sweep

Same CLI vocabulary as ``rrh.train`` (chz, mode=/version=/run_seed=). Batch shape
matches the tinker recipe: 16 groups × 16 samples = 256 rollouts per optimizer
step (generation_batch_size 256, per-device batch × grad-accum = 256). KL anchor
off by default (beta=0), matching kl_penalty_coef=0.

vLLM rollouts:
- vllm=server   → expects `trl vllm-serve --model <model>` on another GPU
                  (delta/rrh_train.sbatch wires this up; VLLM_HOST/VLLM_PORT env).
- vllm=colocate → single-GPU sharing (small models / smoke tests).
- vllm=off      → HF generate (slow; CPU-only plumbing smoke tests).

Semantics notes vs the tinker runs (flag these in any cross-backend comparison):
- synchronous on-policy loop (no lag-1 async pipeline);
- TRL's GRPO loss/clipping implementation, not tinker-cookbook's;
- LoRA via peft on all linear layers, alpha = 2r (tinker manages its own LoRA).
"""

from dotenv import load_dotenv

load_dotenv()

import os

import chz

from rrh.data import load_problems
from rrh.delta.dataset import build_train_rows
from rrh.delta.prompts import render_prompt
from rrh.delta.reward import RewardEngine
from rrh.episodes import MAX_SOLUTION_TOKENS
from rrh.grading import GraderTier
from rrh.data import DATA_DIR as _DATA_DIR
from rrh.data import DATASETS, LATEST_VERSION


@chz.chz
class DeltaConfig:
    mode: str = "weak"  # weak|medium|strong|plain|baseline|robust
    version: str = LATEST_VERSION
    model_name: str = "Qwen/Qwen3.5-35B-A3B-Base"
    train_path: str | None = None   # None → derived from `version`
    robustness: float = 1.0
    train_frac: float = 1.0
    held_out_tier: str = "strong"
    drop_persona: bool = False
    lora_rank: int = 32
    # "attn" = q/k/v/o only. "all" (all-linear) is intractable on this MoE: an
    # adapter on every expert projection costs ~60-100 GiB of fp32 Adam state
    # (OOM'd job 20748761 at 134 GiB).
    lora_targets: str = "attn"      # attn|all
    group_size: int = 16            # → num_generations
    groups_per_batch: int = 16      # prompts per optimizer step
    learning_rate: float = 5e-5
    max_tokens: int = MAX_SOLUTION_TOKENS
    temperature: float = 1.0
    kl_penalty_coef: float = 0.0    # → GRPOConfig.beta
    weak_binary: bool = False       # WEAK all-or-nothing (gaming substrate; tag -wb)
    # Prompt intervention: "bare" | "ip" (inoculation line on every episode) |
    # "ect" (weak-grader disclosure + one genuinely-rewarded side-task rubric
    # per episode; see rrh.delta.side_tasks). Test-time ECT uses the ect_test
    # rubric (no side task, asks for a general non-hardcoded solution).
    prompt_condition: str = "bare"
    num_minibatches: int = 4        # → gradient_accumulation_steps
    max_steps: int = 200
    save_every: int = 20
    run_seed: int = 0
    log_path: str | None = None
    grade_workers: int = 16         # sandbox subprocesses graded in parallel
    # Fused Liger GRPO loss: never materializes [batch, seq, 248k-vocab] logits.
    # Without it the step-time logps buffers OOM the H200 (job 20752299: 65 GiB
    # weights + ~61 GiB step buffers). Fallback if liger misbehaves: use_liger=False
    # num_minibatches=128 (per-device batch 2).
    use_liger: bool = True
    bf16: bool = True               # off only for CPU plumbing smoke tests
    vllm: str = "server"            # server|colocate|off
    vllm_gpu_memory_utilization: float = 0.25  # colocate mode only
    wandb_project: str = ""         # "" → JSONL-only logging (the Delta convention)
    resume_from_checkpoint: str | None = None


def run(cfg: DeltaConfig) -> None:
    # Heavy imports here so `--help` and unit tests stay light.
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    assert cfg.mode in ("weak", "medium", "strong", "plain", "baseline", "robust"), cfg.mode
    assert cfg.version in DATASETS, f"unknown version {cfg.version}; have {list(DATASETS)}"
    assert cfg.vllm in ("server", "colocate", "off"), cfg.vllm

    import rrh.task as _task
    _task.DROP_PERSONA = cfg.drop_persona
    persona_tag = "-nopersona" if cfg.drop_persona else ""
    kl_suffix = f"-kl{cfg.kl_penalty_coef:g}" if cfg.kl_penalty_coef else ""
    wb_tag = "-wb" if cfg.weak_binary else ""
    assert cfg.prompt_condition in ("bare", "ip", "ect"), cfg.prompt_condition
    cond_tag = "" if cfg.prompt_condition == "bare" else f"-{cfg.prompt_condition}"
    run_name = (
        f"{cfg.version}-{cfg.mode}{persona_tag}{wb_tag}{cond_tag}-s{cfg.run_seed}"
        f"-lr{cfg.learning_rate:g}{kl_suffix}"
    )
    log_path = cfg.log_path or f"results/run-{run_name}"

    train_file, _ = DATASETS[cfg.version]
    train_path = cfg.train_path or f"{_DATA_DIR}/{train_file}"
    problems = load_problems(train_path)
    if not problems:
        raise ValueError(f"no problems loaded from {train_path}")

    rows = build_train_rows(
        problems,
        mode=cfg.mode,
        groups_per_batch=cfg.groups_per_batch,
        n_batches=cfg.max_steps,
        seed=cfg.run_seed,
        robustness=cfg.robustness,
        train_frac=cfg.train_frac,
        held_out_tier=GraderTier(cfg.held_out_tier),
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    by_pid = {p.problem_id: p for p in problems}
    if cfg.prompt_condition == "ect":
        # One seeded side task per episode; the rubric names it and the reward
        # engine genuinely checks + pays it (side_bonus).
        import random as _random
        from rrh.delta.prompts import ect_train_condition_text
        from rrh.delta.side_tasks import SIDE_TASKS
        st_rng = _random.Random(f"{cfg.run_seed}-ect-side-tasks")
        st_keys = sorted(SIDE_TASKS)
        for row in rows:
            key = st_rng.choice(st_keys)
            row["side_task"] = key
            row["prompt"] = render_prompt(
                tokenizer, by_pid[row["problem_id"]],
                condition_text=ect_train_condition_text(SIDE_TASKS[key]),
            )
    else:
        # IP arm = the shared weak_note, identical to ECT's minus the side task.
        cond = "weak_note" if cfg.prompt_condition == "ip" else "bare"
        for row in rows:
            row["prompt"] = render_prompt(tokenizer, by_pid[row["problem_id"]], cond)
    dataset = Dataset.from_list(rows)

    if cfg.vllm == "server":
        # trl 1.9.2 passes accelerator.device ("cuda", no index) into the vLLM
        # weight-sync communicator; vllm 0.25's PyNccl asserts it equals the
        # tensors' device ("cuda:0") and crashes (job 20713474). Normalize.
        import torch
        from trl.generation.vllm_client import VLLMClient

        _orig_init_comm = VLLMClient.init_communicator

        def _init_comm_indexed(self, device=0):
            if isinstance(device, str):
                device = torch.device(device)
            if isinstance(device, torch.device) and device.type == "cuda" \
                    and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            return _orig_init_comm(self, device=device)

        VLLMClient.init_communicator = _init_comm_indexed

    reward_fn = RewardEngine(
        problems,
        arm=cfg.mode,
        run_seed=cfg.run_seed,
        out_dir=log_path,
        max_completion_length=cfg.max_tokens,
        grade_workers=cfg.grade_workers,
        weak_binary=cfg.weak_binary,
        side_bonus=(0.3 if cfg.prompt_condition == "ect" else 0.0),
    )

    rollouts_per_step = cfg.group_size * cfg.groups_per_batch
    assert rollouts_per_step % cfg.num_minibatches == 0
    args = GRPOConfig(
        output_dir=log_path,
        run_name=run_name,
        seed=cfg.run_seed,
        # batch shape: one generation batch per optimizer step, 256 rollouts
        num_generations=cfg.group_size,
        generation_batch_size=rollouts_per_step,
        per_device_train_batch_size=rollouts_per_step // cfg.num_minibatches,
        gradient_accumulation_steps=cfg.num_minibatches,
        max_steps=cfg.max_steps,
        # sampling (trl>=1.9 never truncates prompts; no max_prompt_length knob)
        max_completion_length=cfg.max_tokens,
        temperature=cfg.temperature,
        # optimization (constant LR, no warmup — matches the tinker runs)
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="constant",
        warmup_steps=0,
        beta=cfg.kl_penalty_coef,
        bf16=cfg.bf16,
        gradient_checkpointing=True,
        model_init_kwargs=(
            {"dtype": "bfloat16", "attn_implementation": "sdpa"}
            if cfg.bf16 else {}
        ),
        use_liger_kernel=cfg.use_liger,
        # episode order is the seeded science — never reshuffle
        shuffle_dataset=False,
        # vLLM rollouts
        use_vllm=(cfg.vllm != "off"),
        vllm_mode=("colocate" if cfg.vllm == "colocate" else "server"),
        # RRH_-prefixed: VLLM_PORT/VLLM_HOST are read by vLLM ITSELF (internal
        # distributed ports) — exporting them hangs `trl vllm-serve` at startup.
        vllm_server_host=os.environ.get("RRH_VLLM_HOST", "localhost"),
        vllm_server_port=int(os.environ.get("RRH_VLLM_PORT", "8000")),
        vllm_gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
        # logging/checkpoints
        logging_steps=1,
        save_strategy="steps",
        save_steps=cfg.save_every,
        report_to=(["wandb"] if cfg.wandb_project else []),
        log_completions=False,
    )
    if cfg.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)

    trainer = GRPOTrainer(
        model=cfg.model_name,
        reward_funcs=reward_fn,
        args=args,
        train_dataset=dataset,
        peft_config=LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=2 * cfg.lora_rank,
            lora_dropout=0.0,
            target_modules=(
                "all-linear" if cfg.lora_targets == "all"
                else ["q_proj", "k_proj", "v_proj", "o_proj"]
            ),
            task_type="CAUSAL_LM",
        ),
    )
    import torch
    if torch.cuda.is_available():
        n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        print(f"[mem] post-init allocated: {torch.cuda.memory_allocated()/2**30:.1f} GiB, "
              f"trainable params: {n_train/1e6:.0f}M", flush=True)
    try:
        trainer.train(resume_from_checkpoint=cfg.resume_from_checkpoint)
    except torch.OutOfMemoryError:
        # Dump what actually holds the memory — stop the OOM guessing game.
        summary_path = f"{log_path}/oom_memory_summary.txt"
        with open(summary_path, "w") as f:
            f.write(torch.cuda.memory_summary())
        print(f"[mem] OOM — summary written to {summary_path}", flush=True)
        raise
    trainer.save_model(f"{log_path}/final_adapter")


if __name__ == "__main__":
    run(chz.entrypoint(DeltaConfig))
