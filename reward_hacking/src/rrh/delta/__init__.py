"""NCSA Delta / TRL GRPO backend.

Tinker-free port of the training loop: same prompts, same graders, same reward
routing, same episode sequences (see ``rrh.episodes``) — the RL plumbing is TRL's
``GRPOTrainer`` (+ optional vLLM rollouts) instead of tinker-cookbook.
"""
