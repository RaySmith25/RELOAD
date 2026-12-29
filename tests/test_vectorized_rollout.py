from __future__ import annotations

import torch

from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule


def serial_inputs(
    schedule: FixedPosteriorDDPMSchedule,
    initial: torch.Tensor,
    epsilon: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    current = initial
    inputs = []
    for position, timestep in enumerate(timesteps.tolist()):
        t = torch.full((initial.shape[0],), timestep, dtype=torch.long)
        inputs.append(current)
        statistics = schedule.transition_statistics(current, epsilon[:, position], t)
        current = schedule.sample_transition(statistics, t, noise=noise[:, position])
    return torch.stack(inputs, dim=1)


def serial_inputs_with_endpoint(
    schedule: FixedPosteriorDDPMSchedule,
    initial: torch.Tensor,
    epsilon: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    current = initial
    states = [current]
    for position, timestep in enumerate(timesteps.tolist()):
        t = torch.full((initial.shape[0],), timestep, dtype=torch.long)
        statistics = schedule.transition_statistics(current, epsilon[:, position], t)
        current = schedule.sample_transition(statistics, t, noise=noise[:, position])
        states.append(current)
    return torch.stack(states, dim=1)


def test_affine_prefix_inputs_matches_serial_ddpm_rollout() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(32))
    generator = torch.Generator().manual_seed(17)
    initial = torch.randn(2, 4, 5, 5, generator=generator)
    epsilon = torch.randn(2, 8, 4, 5, 5, generator=generator)
    noise = torch.randn(2, 8, 4, 5, 5, generator=generator)
    timesteps = torch.arange(17, 9, -1)
    expected = serial_inputs(schedule, initial, epsilon, timesteps, noise)
    actual = schedule.affine_prefix_inputs(initial, epsilon, timesteps, noise)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    assert torch.equal(actual[:, 0], initial)


def test_affine_prefix_inputs_handles_terminal_zero_variance_step() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    initial = torch.randn(1, 2, 3, 3)
    epsilon = torch.randn(1, 3, 2, 3, 3)
    noise = torch.randn_like(epsilon)
    timesteps = torch.tensor([2, 1, 0])
    expected = serial_inputs(schedule, initial, epsilon, timesteps, noise)
    actual = schedule.affine_prefix_inputs(initial, epsilon, timesteps, noise)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)


def test_short_prefix_with_endpoint_matches_full_prefix_sources() -> None:
    """The last drift of a full prefix cannot affect any returned source state."""
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(32))
    generator = torch.Generator().manual_seed(29)
    initial = torch.randn(2, 3, 4, 4, generator=generator)
    epsilon = torch.randn(2, 8, 3, 4, 4, generator=generator)
    noise = torch.randn(epsilon.shape, generator=generator)
    timesteps = torch.arange(19, 11, -1)

    full_sources = schedule.affine_prefix_inputs(
        initial, epsilon, timesteps, noise
    )
    short_with_endpoint = schedule.affine_prefix_inputs(
        initial,
        epsilon[:, :-1],
        timesteps[:-1],
        noise[:, :-1],
        include_endpoint=True,
    )

    assert full_sources.shape == short_with_endpoint.shape == (2, 8, 3, 4, 4)
    torch.testing.assert_close(
        short_with_endpoint, full_sources, rtol=2e-6, atol=2e-6
    )


def test_empty_prefix_endpoint_is_the_anchor() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    initial = torch.randn(2, 1, 3, 3)
    epsilon = initial.new_empty(2, 0, 1, 3, 3)
    actual = schedule.affine_prefix_inputs(
        initial,
        epsilon,
        torch.empty(0, dtype=torch.long),
        torch.empty_like(epsilon),
        include_endpoint=True,
    )
    torch.testing.assert_close(actual, initial.unsqueeze(1), rtol=0.0, atol=0.0)


def test_affine_prefix_inputs_can_retain_the_final_endpoint() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(32))
    generator = torch.Generator().manual_seed(29)
    initial = torch.randn(2, 4, 5, 5, generator=generator)
    epsilon = torch.randn(2, 7, 4, 5, 5, generator=generator)
    noise = torch.randn(2, 7, 4, 5, 5, generator=generator)
    timesteps = torch.arange(17, 10, -1)
    expected = serial_inputs_with_endpoint(
        schedule, initial, epsilon, timesteps, noise
    )
    actual = schedule.affine_prefix_inputs(
        initial,
        epsilon,
        timesteps,
        noise,
        include_endpoint=True,
    )
    assert actual.shape[1] == epsilon.shape[1] + 1
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)


def test_affine_prefix_inputs_empty_endpoint_is_anchor() -> None:
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    initial = torch.randn(2, 1, 2, 2)
    epsilon = torch.empty(2, 0, 1, 2, 2)
    noise = torch.empty_like(epsilon)
    actual = schedule.affine_prefix_inputs(
        initial,
        epsilon,
        torch.empty(0, dtype=torch.long),
        noise,
        include_endpoint=True,
    )
    assert torch.equal(actual, initial.unsqueeze(1))
