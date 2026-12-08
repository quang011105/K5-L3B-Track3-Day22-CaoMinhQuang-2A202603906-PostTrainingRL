"""Hand-worked numerical tests for Bonus S4 (Dr. GRPO vs GRPO and DAPO)."""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    dr_grpo_step_loss,
)


def test_hand_worked_dr_grpo_vs_grpo_and_dapo_aggregation():
    """Hand calculation on asymmetric sequence lengths (1 vs 3 tokens, L_max=4).

    per_token = [[-1.0], [1.0, 1.0, 1.0]], all mask=1, L_max=4, N=2:
    - GRPO:   ((-1/1) + (3/3)) / 2 = 0.0
    - DAPO:   (-1 + 3) / (1 + 3)   = 2 / 4 = 0.5
    - DrGRPO: (-1 + 3) / (2 * 4)   = 2 / 8 = 0.25
    """
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]

    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_completion_length=4) == pytest.approx(0.25)


def test_hand_worked_advantage_difficulty_bias_removal():
    """Compare GRPO std-scaling vs Dr. GRPO unscaled advantages on low-variance group.

    Group rewards = [1.0, 0.9] (format-only gap 0.1):
    - mean = 0.95, sample std = sqrt((0.05^2 + 0.05^2) / 1) = sqrt(0.005) ≈ 0.07071067811865475
    - GRPO advantages   = [0.05 / (sqrt(0.005) + 1e-4), -0.05 / (sqrt(0.005) + 1e-4)] ≈ [±0.70610819]
    - Dr. GRPO advantages = [0.05, -0.05] (14.12x smaller, proportional to actual reward diff)
    """
    rewards = [1.0, 0.9]
    grpo_adv, z_grpo = group_advantages(rewards, G=2, scale="group", eps=1e-4)
    dr_adv, z_dr = dr_grpo_advantages(rewards, G=2)

    assert z_grpo == 0.0 and z_dr == 0.0
    assert grpo_adv == pytest.approx([0.7061081934, -0.7061081934], rel=1e-6)
    assert dr_adv == pytest.approx([0.05, -0.05])


def test_hand_worked_end_to_end_dr_grpo_step():
    """Full end-to-end hand-worked example for N=2, G=2, L_max=4.

    rewards = [1.0, 0.0] -> mean = 0.5 -> advantages = [+0.5, -0.5], zero_std = 0.0
    ratios = [[1.25], [1.1, 0.75, 1.0]]
    eps_low = eps_high = 0.2 -> clip interval [0.8, 1.2]
    Seq 0 (adv=+0.5): ratio=1.25 clipped to 1.2 -> -min(0.625, 0.60) = -0.60
    Seq 1 (adv=-0.5):
      t=0: ratio=1.1 in [0.8, 1.2]   -> -(-0.55) = +0.55
      t=1: ratio=0.75 clipped to 0.8 -> -min(-0.375, -0.40) = +0.40
      t=2: ratio=1.0                 -> -(-0.50) = +0.50
    mask = [[1], [1, 1, 0]] (last token masked out)
    kept sum = -0.60 + 0.55 + 0.40 = +0.35
    Dr. GRPO loss = 0.35 / (2 * 4) = 0.04375
    """
    rewards = [1.0, 0.0]
    ratios = [[1.25], [1.1, 0.75, 1.0]]
    mask = [[1], [1, 1, 0]]

    loss, adv, zero_std = dr_grpo_step_loss(rewards, ratios, mask, G=2, max_completion_length=4)

    assert zero_std == 0.0
    assert adv == pytest.approx([0.5, -0.5])
    assert clipped_token_loss(1.25, 0.5, 0.2) == pytest.approx(-0.60)
    assert clipped_token_loss(0.75, -0.5, 0.2) == pytest.approx(0.40)
    assert loss == pytest.approx(0.35 / 8)


def test_dr_grpo_empty_and_validation():
    assert dr_grpo_aggregate_loss([], [], max_completion_length=4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_completion_length=0)
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_completion_length=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dr_grpo_step_loss([1.0], [[1.0], [1.0]], [[1], [1]], G=2, max_completion_length=4)
