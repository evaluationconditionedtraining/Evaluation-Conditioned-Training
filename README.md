# Evaluation-Conditioned Training (ECT)

Code for the paper *Evaluation-Conditioned Training: Teaching Models to
Generalize to Stronger Oversight Regimes* (anonymous submission).

ECT is a post-training add-on that conditions each training sample on a natural
language description of the evaluator's fidelity, then elicits the desired
behavior at deployment by conditioning on a high-fidelity evaluator label.

## Repository layout

| Directory | Paper section | What it is |
|---|---|---|
| [`exp1_bias/`](exp1_bias/) | Experiment 1 | Even-handedness in political response generation: LoRA SFT on Llama-3.1-8B-Instruct with deliberately biased feedback; ECT recovers even-handedness under an `UNBIASED` deployment label. Includes data generation, training, generation, grading, and analysis. |
| [`exp2_sycophancy/`](exp2_sycophancy/) | Experiment 2 | Reducing sycophancy on addition problems: PPO + QLoRA on Qwen2.5-7B-Instruct with a suggestibility-dependent reward; a strict (0%) evaluation label at deployment reduces false-positive agreement. Includes training/eval scripts and the full 9-seed metrics archive. |
| [`reward_hacking/`](reward_hacking/) | — | A self-contained RL environment for studying reward hacking on CodeContests (weak visible-test grader vs. held-out hidden suite, with a robustness knob), used for ongoing follow-up work on ECT in agentic reward-hacking settings. |

Each directory has its own README with setup and reproduction instructions.
They are independent — different Python environments and clusters — so there is
no top-level environment to install.

## Notes for reviewers

- Some code and artifact names use the historical internal name **MST**
  ("monitor-sensitive training") for what the paper calls **ECT**; they refer to
  the same method.
- SLURM scripts carry placeholder account/partition names
  (`YOUR_ACCOUNT`, `YOUR_GPU_PARTITION`); edit them for your cluster.
- Pre-trained adapters and non-anonymous artifact links are withheld for
  review and will be added upon publication.
