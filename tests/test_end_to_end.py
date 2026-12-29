from __future__ import annotations

import torch

from conftest import TinyDiT
from free.sampler import sample_free_strict
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from free.target_wrapper import TargetModelWrapper


class OracleDrafter(torch.nn.Module):
    def __init__(self, target: TargetModelWrapper):
        super().__init__()
        self.target = target

    def forward(
        self,
        latent: torch.Tensor,
        previous_feature: torch.Tensor,
        timestep: torch.Tensor,
        labels: torch.Tensor,
    ):
        del previous_feature
        return self.target.predict(latent, timestep, labels)


def test_end_to_end_all_accept_reaches_terminal_state() -> None:
    target = TargetModelWrapper(TinyDiT().eval(), FixedPosteriorDDPMSchedule(linear_beta_schedule(8)))
    result = sample_free_strict(
        target,
        OracleDrafter(target),
        torch.randn(1, 1, 2, 2),
        torch.tensor([0]),
        draft_length=2,
        generator=torch.Generator().manual_seed(5),
    )
    assert result.sample.shape == (1, 1, 2, 2)
    assert torch.isfinite(result.sample).all()
    assert result.statistics.drafter_forwards > 0
    assert all(item.first_rejection_position is None for item in result.statistics.rounds)
    assert result.statistics.target_forwards < target.schedule.num_train_timesteps

