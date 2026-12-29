from __future__ import annotations

import torch

from free.coupling import gaussian_log_acceptance_probability


def test_log_acceptance_matches_gaussian_density_ratio() -> None:
    sample = torch.tensor([[0.2, -0.7], [1.0, 0.3]], dtype=torch.float64)
    proposal_mean = torch.tensor([[0.0, 0.0], [0.5, -0.5]], dtype=torch.float64)
    target_mean = torch.tensor([[0.4, -0.2], [-0.1, 0.2]], dtype=torch.float64)
    variance = 0.7
    actual = gaussian_log_acceptance_probability(sample, proposal_mean, target_mean, variance)
    log_p = -((sample - proposal_mean) ** 2).sum(1) / (2 * variance)
    log_q = -((sample - target_mean) ** 2).sum(1) / (2 * variance)
    expected = torch.minimum(log_q - log_p, torch.zeros_like(log_p))
    torch.testing.assert_close(actual, expected)

