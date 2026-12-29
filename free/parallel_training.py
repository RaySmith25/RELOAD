from __future__ import annotations

from dataclasses import dataclass

import torch

from .schedules import FixedPosteriorDDPMSchedule


@dataclass(frozen=True)
class ParallelTeacherInput:
    """Teacher query selected from an on-policy student block rollout."""

    latent: torch.Tensor
    timestep: torch.Tensor
    position: int


@dataclass(frozen=True)
class ParallelTeacherBatch:
    """Teacher queries for every position on one detached rollout path."""

    latents: torch.Tensor
    timesteps: torch.Tensor


@torch.no_grad()
def build_parallel_teacher_input(
    schedule: FixedPosteriorDDPMSchedule,
    initial_latent: torch.Tensor,
    predicted_epsilon: torch.Tensor,
    timesteps: torch.Tensor,
    position: int,
    *,
    generator: torch.Generator | None = None,
) -> ParallelTeacherInput:
    """Roll detached student proposals to one randomly selected block position.

    Args:
        initial_latent: Anchor proposal state ``[B,C,H,W]``.
        predicted_epsilon: One-pass student predictions ``[B,L,C,H,W]``.
        timesteps: Consecutive descending DDPM indices ``[B,L]``.
        position: Teacher-supervised position in ``[0,L)``.

    The state is deliberately detached at every transition. This implements
    PDD-style on-policy target construction without backpropagating through a
    stochastic scheduler trajectory or through the frozen target model.
    """
    if predicted_epsilon.ndim != initial_latent.ndim + 1:
        raise ValueError("predicted_epsilon must have shape [B,L,C,H,W]")
    if timesteps.ndim != 2 or timesteps.shape[:2] != predicted_epsilon.shape[:2]:
        raise ValueError("timesteps must have shape [B,L]")
    length = int(predicted_epsilon.shape[1])
    if not 0 <= position < length:
        raise ValueError(f"position must be in [0, {length})")

    latent = initial_latent.detach()
    for index in range(position):
        timestep = timesteps[:, index]
        statistics = schedule.transition_statistics(
            latent, predicted_epsilon[:, index].detach(), timestep
        )
        latent = schedule.sample_transition(
            statistics, timestep, generator=generator
        ).detach()
    return ParallelTeacherInput(
        latent=latent,
        timestep=timesteps[:, position],
        position=position,
    )


@torch.no_grad()
def build_parallel_teacher_batch(
    schedule: FixedPosteriorDDPMSchedule,
    initial_latent: torch.Tensor,
    predicted_epsilon: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> ParallelTeacherBatch:
    """Build teacher inputs for all heads along one detached student rollout.

    Position zero is supervised at ``initial_latent``. Each later position is
    reached with the preceding student's epsilon prediction. Both epsilon and
    every sampled state are detached, so a later head's teacher loss cannot
    backpropagate through the scheduler into any earlier head.
    """
    if predicted_epsilon.ndim != initial_latent.ndim + 1:
        raise ValueError("predicted_epsilon must have shape [B,L,C,H,W]")
    if timesteps.ndim != 2 or timesteps.shape[:2] != predicted_epsilon.shape[:2]:
        raise ValueError("timesteps must have shape [B,L]")

    length = int(predicted_epsilon.shape[1])
    if length <= 0:
        raise ValueError("parallel rollout length must be positive")

    latent = initial_latent.detach()
    teacher_latents: list[torch.Tensor] = []
    for index in range(length):
        teacher_latents.append(latent)
        if index + 1 < length:
            timestep = timesteps[:, index]
            statistics = schedule.transition_statistics(
                latent, predicted_epsilon[:, index].detach(), timestep
            )
            latent = schedule.sample_transition(
                statistics, timestep, generator=generator
            ).detach()

    return ParallelTeacherBatch(
        latents=torch.stack(teacher_latents, dim=1),
        timesteps=timesteps.detach(),
    )


def weighted_parallel_noise_loss(
    predicted_epsilon: torch.Tensor,
    reference_epsilon: torch.Tensor,
    weights: torch.Tensor | list[float] | tuple[float, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized weighted loss, per-head MSE, and normalized weights."""
    if predicted_epsilon.shape != reference_epsilon.shape:
        raise ValueError("predicted and reference epsilon shapes must match")
    if predicted_epsilon.ndim < 3:
        raise ValueError("parallel epsilon tensors must have shape [B,L,...]")

    head_count = int(predicted_epsilon.shape[1])
    normalized_weights = torch.as_tensor(
        weights, device=predicted_epsilon.device, dtype=torch.float32
    )
    if normalized_weights.ndim != 1 or normalized_weights.numel() != head_count:
        raise ValueError(f"parallel loss weights must contain {head_count} values")
    if not torch.isfinite(normalized_weights).all() or (normalized_weights < 0).any():
        raise ValueError("parallel loss weights must be finite and non-negative")
    weight_sum = normalized_weights.sum()
    if not bool(weight_sum > 0):
        raise ValueError("parallel loss weights must have a positive sum")
    normalized_weights = normalized_weights / weight_sum

    squared_error = (
        predicted_epsilon.float() - reference_epsilon.detach().float()
    ).square()
    per_head_mse = squared_error.flatten(start_dim=2).mean(dim=(0, 2))
    total = torch.sum(normalized_weights * per_head_mse)
    return total, per_head_mse, normalized_weights
