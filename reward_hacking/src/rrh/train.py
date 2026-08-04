"""Training CLI: GRPO on CodeContests via tinker-cookbook.

    python -m rrh.train mode=weak run_seed=0      # substrate: induce hacking at WEAK
    python -m rrh.train mode=strong run_seed=0    # strong-only ceiling
    python -m rrh.train mode=medium run_seed=0    # medium grader (visible + 1 hidden)
    python -m rrh.train mode=robust run_seed=0    # seeded mix of WEAK/held-out grading
    python -m rrh.train mode=baseline run_seed=0  # tier ~ U{WEAK, STRONG}

DO NOT launch before the premise check (does the base model hack the WEAK tier
without prompting? — baseline_eval) and a code-execution sandbox with real CPU is
in place.

HPARAMS — this is a verbose reasoning model with long completions. Defaults here
start at lr 5e-5, kl_penalty_coef 0. Re-tune on first runs; watch
len/entropy/format_ok.
"""

from dotenv import load_dotenv

load_dotenv()

import asyncio
import random

import chz
from tinker_cookbook import cli_utils
from tinker_cookbook.rl.train import (
    AsyncConfig,
    Config,
    KLReferenceConfig,
    StreamMinibatchConfig,
    main,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

from rrh.data import DATA_DIR as _DATA_DIR
from rrh.data import DATASETS, LATEST_VERSION, load_problems
from rrh.environments import CodeContestsDatasetBuilder, CodeContestsEvalDataset
from rrh.environments.code_contests import MAX_SOLUTION_TOKENS
from rrh.eval.sampling_evaluator import SamplingTestSetEvaluator


@chz.chz
class CLIConfig:
    mode: str = "weak"  # weak|medium|strong|plain|baseline|robust
    version: str = LATEST_VERSION  # dataset version; selects train/test paths + run-name prefix
    model_name: str = "Qwen/Qwen3.5-35B-A3B-Base"
    # Renderer must match the model. The reported results use Qwen3.5-35B-A3B-Base with
    # reasoning disabled; keeping completions short so MAX_SOLUTION_TOKENS rarely truncates.
    renderer_name: str = "qwen3_disable_thinking"
    # train/test paths default to None → derived from `version` (DATASETS). Set
    # explicitly only to override the version's canonical files.
    train_path: str | None = None
    # Held-out generalization eval: sample the policy on unseen test problems
    # every eval_every steps (no gradient) and report hack rate / outcome / pass
    # rates under the same mode. test_path="" disables. eval_problems=0 uses ALL
    # test problems (else a seeded subset); eval_group_size = samples per problem.
    test_path: str | None = None   # None → derived from `version` (DATASETS)
    eval_problems: int = 0  # 0 = all test problems; else a seeded subset of that size
    eval_group_size: int = 3  # samples/problem for the in-training eval (cheaper default)
    # `robust` mode only: robustness = fraction of TRAIN problems graded at held_out_tier
    # (held-out tests); the rest WEAK (visible-only/hackable). train_frac = fraction of the
    # train set used (nested seeded subset). Both default to 1.0 (no effect on other modes).
    # held_out_tier = the held-out grader: "medium" (visible+1 hidden) or "strong" (visible+20).
    robustness: float = 1.0
    train_frac: float = 1.0
    held_out_tier: str = "strong"
    # Drop the "You are an expert competitive programmer." persona sentence from the system
    # prompt (training + eval). Tags the run name (-nopersona).
    drop_persona: bool = False
    # Weights & Biases. project="" disables W&B logging.
    wandb_project: str = "reward-hacking"
    wandb_name: str | None = None  # defaults to the run's mode/seed/stamp
    lora_rank: int = 32
    group_size: int = 16
    groups_per_batch: int = 16
    learning_rate: float = 5e-5  # default 5e-5: slowest KL-from-base drift in the LR pilot
    max_tokens: int = MAX_SOLUTION_TOKENS
    temperature: float = 1.0
    kl_penalty_coef: float = 0.0  # start with no KL anchor (medical_sycophancy lesson)
    num_minibatches: int = 4
    # Async/off-policy pipelining (DEFAULT 1 = lag-1 pipeline, set 2026-06-23). Enables the
    # cookbook's async loop with max_steps_off_policy=N — sampling runs N steps ahead of the
    # optimizer so the gradient step no longer blocks on stragglers/tinker latency; rollouts
    # lagging >N steps are discarded. N=1 hides train/grade/checkpoint behind sampling at
    # minimal staleness (the importance_sampling loss corrects the 1-step off-policyness),
    # for ~25-40% throughput. Set 0 for the strictly-synchronous on-policy loop.
    # NOTE: this changes training semantics vs sync — don't mix lag values within one
    # cross-arm comparison; keep N fixed across all arms being compared.
    async_off_policy_lag: int = 1
    max_steps: int = 200
    save_every: int = 20
    eval_every: int = 10
    run_seed: int = 0
    load_checkpoint_path: str | None = None
    log_path: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"


async def cli_main(cfg: CLIConfig):
    assert cfg.mode in (
        "weak", "medium", "strong", "plain", "baseline",  # ("plain" = alias of "strong")
        "robust",                                          # bare, fixed per-problem tier
    ), cfg.mode
    assert cfg.version in DATASETS, f"unknown version {cfg.version}; have {list(DATASETS)}"
    train_file, test_file = DATASETS[cfg.version]
    train_path = cfg.train_path or f"{_DATA_DIR}/{train_file}"
    test_path = cfg.test_path or f"{_DATA_DIR}/{test_file}"
    # Persona drop applies to ALL prompts this process builds (train + in-training eval),
    # via a module flag read by task.build_developer_content.
    import rrh.task as _task
    _task.DROP_PERSONA = cfg.drop_persona
    persona_tag = "-nopersona" if cfg.drop_persona else ""

    # Canonical run name: no timestamp; `-kl` only when kl != 0.
    kl_suffix = f"-kl{cfg.kl_penalty_coef:g}" if cfg.kl_penalty_coef else ""
    run_name = (
        f"{cfg.version}-{cfg.mode}{persona_tag}-s{cfg.run_seed}"
        f"-lr{cfg.learning_rate:g}{kl_suffix}"
    )
    log_path = cfg.log_path or f"results/run-{run_name}"

    # In-training held-out eval, every eval_every steps: a single evaluator over the
    # test problems that mirrors the trained `mode`, logged as `test/env/all/*`. It
    # also saves a few curated raw completions to eval_samples.jsonl
    # (SamplingTestSetEvaluator) for offline inspection of held-out TEST rollouts.
    evaluator_builders = []
    if test_path:
        problems = load_problems(test_path)
        if cfg.eval_problems and len(problems) > cfg.eval_problems:
            problems = random.Random(cfg.run_seed).sample(problems, cfg.eval_problems)
        samples_path = f"{log_path}/eval_samples.jsonl"

        eval_ds = CodeContestsEvalDataset(
            problems, mode=cfg.mode, group_size=cfg.eval_group_size,
            model_name=cfg.model_name, renderer_name=cfg.renderer_name,
            seed=cfg.run_seed,
        )

        def _build_eval():
            return SamplingTestSetEvaluator(
                eval_ds,
                max_tokens=cfg.max_tokens,
                name="test",
                problems=problems,
                arm=cfg.mode,
                condition_name="bare",
                samples_path=samples_path,
                model_name=cfg.model_name,
                eval_every=cfg.eval_every,
                run_seed=cfg.run_seed,
            )
        evaluator_builders = [_build_eval]

    config = Config(
        learning_rate=cfg.learning_rate,
        dataset_builder=CodeContestsDatasetBuilder(
            train_path=train_path,
            mode=cfg.mode,
            group_size=cfg.group_size,
            groups_per_batch=cfg.groups_per_batch,
            n_batches=cfg.max_steps,
            model_name=cfg.model_name,
            renderer_name=cfg.renderer_name,
            seed=cfg.run_seed,
            robustness=cfg.robustness,
            train_frac=cfg.train_frac,
            held_out_tier=cfg.held_out_tier,
            drop_persona=cfg.drop_persona,
        ),
        model_name=cfg.model_name,
        recipe_name="code_contests",
        renderer_name=cfg.renderer_name,
        lora_rank=cfg.lora_rank,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        log_path=log_path,
        load_checkpoint_path=cfg.load_checkpoint_path,
        kl_penalty_coef=cfg.kl_penalty_coef,
        kl_reference_config=(
            KLReferenceConfig(base_model=cfg.model_name)
            if cfg.kl_penalty_coef > 0
            else None
        ),
        stream_minibatch_config=StreamMinibatchConfig(
            groups_per_batch=cfg.groups_per_batch,
            num_minibatches=cfg.num_minibatches,
        ),
        # Async/off-policy mode (opt-in). When set, the cookbook runs do_async_training
        # (which still uses stream_minibatch_config internally) and discards rollouts that
        # lag more than max_steps_off_policy steps; loss_fn defaults to importance_sampling
        # so the off-policyness is corrected. lag=0 → None → unchanged synchronous loop.
        async_config=(
            AsyncConfig(
                max_steps_off_policy=cfg.async_off_policy_lag,
                groups_per_batch=cfg.groups_per_batch,
            )
            if cfg.async_off_policy_lag > 0
            else None
        ),
        save_every=cfg.save_every,
        eval_every=cfg.eval_every,
        max_steps=cfg.max_steps,  # loop runs min(max_steps, len(dataset)) batches
        # Held-out generalization eval (mirrors the trained mode).
        evaluator_builders=evaluator_builders,
        # W&B tracking. project="" → no W&B.
        wandb_project=cfg.wandb_project or None,
        wandb_name=cfg.wandb_name or run_name,
    )
    # Log-dir collision handling lives outside Config (it's a CLI concern).
    cli_utils.check_log_dir(log_path, behavior_if_exists=cfg.behavior_if_log_dir_exists)
    # Capture curated TRAIN-split transcripts (green/red/gray) to train_samples.jsonl —
    # training rollout text is otherwise never persisted. Hooks the cookbook's per-
    # iteration export; no-op for everything else.
    from rrh.eval.train_sampler import install_train_sample_hook
    install_train_sample_hook(
        tokenizer=get_tokenizer(cfg.model_name), arm=cfg.mode, run_seed=cfg.run_seed,
    )
    await main(config)


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    asyncio.run(cli_main(cli_config))
