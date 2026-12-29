from __future__ import annotations

import torch

from conftest import TinyDiT
from free.drafter import FREEDrafter
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from free.target_wrapper import TargetModelWrapper


def test_target_feature_and_drafter_shapes() -> None:
    target_model = TinyDiT().eval()
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    target = TargetModelWrapper(target_model, schedule)
    latent = torch.randn(2, 1, 2, 2)
    timestep = torch.tensor([6, 6])
    labels = torch.tensor([0, 1])
    prediction = target.predict(latent, timestep, labels)
    assert prediction.epsilon.shape == latent.shape
    assert prediction.feature.shape == (2, 4, 4)
    drafter = FREEDrafter(target_model)
    draft = drafter(latent, prediction.feature, timestep - 1, labels)
    assert draft.epsilon.shape == latent.shape
    assert draft.feature.shape == prediction.feature.shape


def test_drafter_unfreezes_owned_copy_but_not_shared_embeddings() -> None:
    target_model = TinyDiT().eval()
    for parameter in target_model.parameters():
        parameter.requires_grad_(False)

    drafter = FREEDrafter(target_model)

    for module_name in ("x_embedder", "t_embedder", "y_embedder"):
        assert all(
            not parameter.requires_grad for parameter in getattr(drafter, module_name).parameters()
        )
    for module_name in ("fusion", "block", "projection"):
        assert all(parameter.requires_grad for parameter in getattr(drafter, module_name).parameters())

    latent = torch.randn(2, 1, 2, 2)
    feature = torch.randn(2, 4, 4)
    timestep = torch.tensor([6, 5])
    labels = torch.tensor([0, 1])
    output = drafter(latent, feature, timestep, labels)
    (output.epsilon.square().mean() + output.feature.square().mean()).backward()

    assert all(
        parameter.grad is not None
        for module_name in ("fusion", "block", "projection")
        for parameter in getattr(drafter, module_name).parameters()
    )
    assert all(parameter.grad is None for parameter in target_model.blocks[-1].parameters())
