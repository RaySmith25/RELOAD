from __future__ import annotations

import pytest
import torch

from free.parallel_training import (
    build_parallel_teacher_batch,
    build_parallel_teacher_input,
    weighted_parallel_noise_loss,
)
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule


def test_parallel_teacher_input_uses_detached_on_policy_prefix() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    initial = torch.randn(2, 1, 2, 2)
    epsilon = torch.randn(2, 3, 1, 2, 2, requires_grad=True)
    timesteps = torch.tensor([[6, 5, 4], [5, 4, 3]])
    generator = torch.Generator().manual_seed(11)
    result = build_parallel_teacher_input(
        schedule, initial, epsilon, timesteps, 2, generator=generator
    )

    manual_generator = torch.Generator().manual_seed(11)
    manual = initial
    for index in range(2):
        stats = schedule.transition_statistics(
            manual, epsilon[:, index].detach(), timesteps[:, index]
        )
        manual = schedule.sample_transition(
            stats, timesteps[:, index], generator=manual_generator
        )
    torch.testing.assert_close(result.latent, manual)
    torch.testing.assert_close(result.timestep, timesteps[:, 2])
    assert not result.latent.requires_grad


def test_parallel_teacher_input_validates_position() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    initial = torch.randn(1, 1, 2, 2)
    epsilon = torch.randn(1, 2, 1, 2, 2)
    timesteps = torch.tensor([[5, 4]])
    with pytest.raises(ValueError, match="position"):
        build_parallel_teacher_input(schedule, initial, epsilon, timesteps, 2)


def test_parallel_teacher_batch_uses_one_detached_rollout_for_all_heads() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    initial = torch.randn(2, 1, 2, 2)
    epsilon = torch.randn(2, 3, 1, 2, 2, requires_grad=True)
    timesteps = torch.tensor([[6, 5, 4], [5, 4, 3]])
    generator = torch.Generator().manual_seed(17)
    result = build_parallel_teacher_batch(
        schedule, initial, epsilon, timesteps, generator=generator
    )

    manual_generator = torch.Generator().manual_seed(17)
    manual = initial
    expected = []
    for index in range(3):
        expected.append(manual)
        if index + 1 < 3:
            stats = schedule.transition_statistics(
                manual, epsilon[:, index].detach(), timesteps[:, index]
            )
            manual = schedule.sample_transition(
                stats, timesteps[:, index], generator=manual_generator
            ).detach()

    torch.testing.assert_close(result.latents, torch.stack(expected, dim=1))
    torch.testing.assert_close(result.timesteps, timesteps)
    assert not result.latents.requires_grad


def test_weighted_parallel_noise_loss_supervises_every_head() -> None:
    predicted = torch.zeros(2, 3, 1, 2, 2, requires_grad=True)
    reference = torch.stack(
        [torch.ones(2, 1, 2, 2) * value for value in (1.0, 2.0, 3.0)],
        dim=1,
    )
    total, per_head, normalized = weighted_parallel_noise_loss(
        predicted, reference, [3.0, 2.0, 1.0]
    )

    torch.testing.assert_close(per_head, torch.tensor([1.0, 4.0, 9.0]))
    torch.testing.assert_close(normalized, torch.tensor([0.5, 1.0 / 3.0, 1.0 / 6.0]))
    torch.testing.assert_close(total, (normalized * per_head).sum())
    total.backward()
    assert predicted.grad is not None
    assert (predicted.grad.abs().flatten(start_dim=2).sum(dim=(0, 2)) > 0).all()
