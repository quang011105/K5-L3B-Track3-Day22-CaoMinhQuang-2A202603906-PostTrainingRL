"""Bonus S4: Dr. GRPO objective variant (unbiased advantage and constant length scaling)."""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def _finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute Dr. GRPO group advantages without std normalization (scale='none').

    Dr. GRPO (Liu et al., 2025) removes question-level difficulty bias by
    subtracting the group mean without dividing by group std.
    """
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_completion_length: int,
) -> float:
    """Aggregate masked token losses by dividing by ``N * max_completion_length``.

    Unlike GRPO (divides each sequence by its own length |o_i|, biasing toward
    shorter positive completions and longer negative completions) and DAPO
    (divides by realized batch token count), Dr. GRPO uses a constant
    per-batch denominator ``N * L_max`` so every kept token has fixed weight
    ``1 / (N * L_max)``.
    """
    if (
        not isinstance(per_token, list)
        or not isinstance(mask, list)
        or len(per_token) != len(mask)
        or type(max_completion_length) is not int
        or max_completion_length <= 0
    ):
        raise ValueError("Invalid Dr. GRPO loss inputs.")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, flags in zip(per_token, mask, strict=True):
        if (
            not isinstance(losses, list)
            or not isinstance(flags, list)
            or len(losses) != len(flags)
            or any(not _finite_number(value) for value in losses)
            or any(type(flag) is not int or flag not in (0, 1) for flag in flags)
        ):
            raise ValueError("Invalid token losses or mask.")
        total += sum(value for value, flag in zip(losses, flags, strict=True) if flag == 1)
    return float(total / (len(per_token) * max_completion_length))


def dr_grpo_step_loss(
    rewards: list[float],
    ratios: list[list[float]],
    mask: list[list[int]],
    G: int,
    max_completion_length: int,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> tuple[float, list[float], float]:
    """End-to-end Dr. GRPO scalar loss, advantages, and zero-std fraction."""
    if len(rewards) != len(ratios) or len(ratios) != len(mask):
        raise ValueError("Batch lengths must match.")
    advantages, zero_std_frac = dr_grpo_advantages(rewards, G)
    per_token = [
        [clipped_token_loss(ratio, adv, eps_low=eps_low, eps_high=eps_high) for ratio in seq]
        for seq, adv in zip(ratios, advantages, strict=True)
    ]
    loss = dr_grpo_aggregate_loss(per_token, mask, max_completion_length)
    return loss, advantages, zero_std_frac

