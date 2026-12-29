from __future__ import annotations

import torch

from free.role_decoupled_dflash import RoleDecoupledDFlash
from test_kv_parallel_drafter import make_drafter, make_target


def test_step_zero_matches_shared_weight_packed_rerun() -> None:
    base = make_drafter(make_target()).eval()
    module = RoleDecoupledDFlash(base).eval()
    coarse = torch.randn(2, 3, 1, 2, 2)
    timesteps = torch.tensor([[5, 4, 3], [5, 4, 3]])
    labels = torch.tensor([0, 1])
    previous = torch.randn(2, 4, 4)
    hidden = tuple(torch.randn(2, 4, 4) for _ in range(5))

    actual = module.reencode_parallel(
        coarse_latents=coarse,
        previous_feature=previous,
        timesteps=timesteps,
        labels=labels,
        target_hidden_features=hidden,
    )
    flat = coarse.reshape(6, 1, 2, 2)
    expected = base.forward_parallel(
        flat,
        previous.unsqueeze(1).expand(-1, 3, -1, -1).reshape(6, 4, 4),
        timesteps.reshape(6, 1),
        labels.unsqueeze(1).expand(-1, 3).reshape(-1),
        target_hidden_features=tuple(
            value.unsqueeze(1).expand(-1, 3, -1, -1).reshape(6, 4, 4)
            for value in hidden
        ),
    )
    torch.testing.assert_close(
        actual.epsilon, expected.epsilon[:, 0].reshape(2, 3, 1, 2, 2)
    )


def test_only_reencoder_owned_dflash_parameters_are_trainable() -> None:
    module = RoleDecoupledDFlash(make_drafter(make_target()))
    module.train()
    assert not module.base_drafter.training
    assert not any(parameter.requires_grad for parameter in module.base_drafter.parameters())
    trainable = {
        name for name, parameter in module.named_parameters() if parameter.requires_grad
    }
    assert trainable
    assert all(name.startswith("reencoder_drafter.") for name in trainable)
    assert not any(
        name.startswith("reencoder_drafter.x_embedder.")
        or name.startswith("reencoder_drafter.t_embedder.")
        or name.startswith("reencoder_drafter.y_embedder.")
        or name.startswith("reencoder_drafter.projection.")
        for name in trainable
    )
