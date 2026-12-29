from __future__ import annotations

import torch

from conftest import TinyDiT
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from free.target_wrapper import TargetModelWrapper


def test_packed_target_matches_serial_target() -> None:
    target = TargetModelWrapper(TinyDiT().eval(), FixedPosteriorDDPMSchedule(linear_beta_schedule(8)))
    latents = [torch.randn(2, 1, 2, 2) for _ in range(3)]
    timesteps = [torch.full((2,), value, dtype=torch.long) for value in (6, 5, 4)]
    labels = torch.tensor([0, 1])
    serial = [target.predict_transition_statistics(x, t, labels)[0].mean for x, t in zip(latents, timesteps)]
    packed, _ = target.predict_transition_statistics(
        torch.cat(latents), torch.cat(timesteps), torch.cat([labels] * 3)
    )
    for actual, expected in zip(packed.mean.chunk(3), serial):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

