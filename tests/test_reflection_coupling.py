from __future__ import annotations

import torch

from free.coupling import reflection_maximal_coupling, theoretical_acceptance_probability


def test_identical_means_always_accept() -> None:
    generator = torch.Generator().manual_seed(1)
    sample = torch.randn(128, 3, generator=generator)
    mean = torch.zeros_like(sample)
    result = reflection_maximal_coupling(sample, mean, mean, 1.0, generator=generator)
    assert bool(result.accepted.all())
    torch.testing.assert_close(result.sample, sample)


def test_zero_variance_point_mass_is_exact() -> None:
    proposal = torch.tensor([[1.0], [1.0]])
    proposal_mean = torch.tensor([[1.0], [1.0]])
    target_mean = torch.tensor([[1.0], [2.0]])
    result = reflection_maximal_coupling(proposal, proposal_mean, target_mean, 0.0)
    assert result.accepted.tolist() == [True, False]
    torch.testing.assert_close(result.sample, target_mean)


def test_high_dimensional_target_marginal_and_acceptance() -> None:
    samples = 60000
    dimension = 3
    generator = torch.Generator().manual_seed(7)
    proposal_mean = torch.zeros(samples, dimension, dtype=torch.float64)
    target_mean = torch.full_like(proposal_mean, 0.3)
    proposal = proposal_mean + torch.randn(samples, dimension, generator=generator, dtype=torch.float64)
    result = reflection_maximal_coupling(proposal, proposal_mean, target_mean, 1.0, generator=generator)
    torch.testing.assert_close(result.sample.mean(0), target_mean[0], atol=0.02, rtol=0)
    torch.testing.assert_close(result.sample.var(0), torch.ones(dimension, dtype=torch.float64), atol=0.03, rtol=0)
    expected = theoretical_acceptance_probability(proposal_mean[:1], target_mean[:1], 1.0)[0]
    torch.testing.assert_close(result.accepted.double().mean(), expected, atol=0.015, rtol=0)

