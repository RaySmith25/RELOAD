from __future__ import annotations

import torch

from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule


def test_transition_mean_matches_free_equation_29() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(10))
    sample = torch.randn(2, 3, 4, 4)
    epsilon = torch.randn_like(sample)
    timesteps = torch.tensor([3, 8])
    stats = schedule.transition_statistics(sample, epsilon, timesteps)
    alpha = schedule.alphas[timesteps].float().reshape(2, 1, 1, 1)
    beta = schedule.betas[timesteps].float().reshape(2, 1, 1, 1)
    alpha_bar = schedule.alphas_cumprod[timesteps].float().reshape(2, 1, 1, 1)
    expected = (sample - beta / torch.sqrt(1 - alpha_bar) * epsilon) / torch.sqrt(alpha)
    torch.testing.assert_close(stats.mean, expected)


def test_schedule_is_stateless_and_replayable() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(10))
    sample = torch.randn(1, 2)
    epsilon = torch.randn_like(sample)
    timestep = torch.tensor([4])
    stats = schedule.transition_statistics(sample, epsilon, timestep)
    fixed_noise = torch.randn_like(sample)
    first = schedule.sample_transition(stats, timestep, noise=fixed_noise)
    replay = schedule.sample_transition(stats, timestep, noise=fixed_noise)
    torch.testing.assert_close(first, replay)

