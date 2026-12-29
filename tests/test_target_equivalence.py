from __future__ import annotations

import torch

from conftest import TinyDiT
from free.sampler import sample_free_strict, sample_target
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from free.target_wrapper import TargetModelWrapper


def test_wrapper_does_not_change_target_output() -> None:
    model = TinyDiT().eval()
    wrapper = TargetModelWrapper(model, FixedPosteriorDDPMSchedule(linear_beta_schedule(8)))
    latent = torch.randn(2, 1, 2, 2)
    timestep = torch.tensor([5, 5])
    labels = torch.tensor([0, 1])
    expected = model(latent, timestep, labels)
    actual, feature, info = wrapper.forward_with_feature(latent, timestep, labels)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert feature.shape == (2, 4, 4)
    assert info.layer_index == 1


def test_draft_length_zero_is_seedwise_target_equivalent() -> None:
    model = TinyDiT().eval()
    wrapper = TargetModelWrapper(model, FixedPosteriorDDPMSchedule(linear_beta_schedule(8)))
    initial = torch.randn(1, 1, 2, 2)
    labels = torch.tensor([0])
    baseline = sample_target(
        wrapper,
        initial.clone(),
        labels,
        generator=torch.Generator().manual_seed(19),
    )
    free = sample_free_strict(
        wrapper,
        None,
        initial.clone(),
        labels,
        draft_length=0,
        generator=torch.Generator().manual_seed(19),
    )
    torch.testing.assert_close(free.sample, baseline.sample, rtol=0, atol=0)


def test_cfg_matches_official_first_half_three_channel_rule() -> None:
    class FourChannelTinyDiT(TinyDiT):
        in_channels = 4

        def __init__(self):
            super().__init__()
            self.final_layer = type(self.final_layer)(4, 8)

        def forward(self, x: torch.Tensor, timestep: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            tokens = self.x_embedder(x[:, :1]) + self.pos_embed
            condition = self.t_embedder(timestep) + self.y_embedder(labels, self.training)
            for block in self.blocks:
                tokens = block(tokens, condition)
            tokens = self.final_layer(tokens, condition)
            return tokens.reshape(x.shape[0], 2, 2, 8).permute(0, 3, 1, 2)

    model = FourChannelTinyDiT().eval()
    wrapper = TargetModelWrapper(model, FixedPosteriorDDPMSchedule(linear_beta_schedule(8)))
    latent = torch.randn(1, 4, 2, 2)
    timestep = torch.tensor([5])
    conditional = torch.tensor([0])
    unconditional = torch.tensor([3])
    cond_raw = model(latent, timestep, conditional)[:, :4]
    uncond_raw = model(latent, timestep, unconditional)[:, :4]
    expected = cond_raw.clone()
    expected[:, :3] = uncond_raw[:, :3] + 1.5 * (cond_raw[:, :3] - uncond_raw[:, :3])
    actual = wrapper.predict(
        latent,
        timestep,
        conditional,
        guidance_scale=1.5,
        null_labels=unconditional,
    ).epsilon
    torch.testing.assert_close(actual, expected)
