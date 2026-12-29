from __future__ import annotations

import pytest
import torch

from conftest import (
    TinyFinalLayer,
    TinyLabelEmbedder,
    TinyPatchEmbedder,
    TinyTimeEmbedder,
)
from free.dflash_parallel_drafter import DFlashParallelFREEDrafter
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from free.target_wrapper import TargetModelWrapper


class TinyAttention(torch.nn.Module):
    def __init__(self, hidden: int = 4, heads: int = 1):
        super().__init__()
        self.num_heads = heads
        self.head_dim = hidden // heads
        self.attn_dim = hidden
        self.scale = self.head_dim**-0.5
        self.fused_attn = False
        self.qkv = torch.nn.Linear(hidden, 3 * hidden)
        self.q_norm = torch.nn.Identity()
        self.k_norm = torch.nn.Identity()
        self.attn_drop = torch.nn.Dropout(0.0)
        self.norm = torch.nn.Identity()
        self.gate = None
        self.proj = torch.nn.Linear(hidden, hidden)
        self.proj_drop = torch.nn.Dropout(0.0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, count, _ = tokens.shape
        qkv = self.qkv(tokens).reshape(
            batch, count, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        weights = ((query * self.scale) @ key.transpose(-2, -1)).softmax(dim=-1)
        output = (weights @ value).transpose(1, 2).reshape(
            batch, count, self.attn_dim
        )
        return self.proj(output)


class TinyAttentionBlock(torch.nn.Module):
    def __init__(
        self,
        hidden_size: int = 4,
        num_heads: int = 1,
        **_kwargs: object,
    ):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.attn = TinyAttention(hidden_size, num_heads)
        self.norm2 = torch.nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 4 * hidden_size),
            torch.nn.GELU(),
            torch.nn.Linear(4 * hidden_size, hidden_size),
        )
        self.adaLN_modulation = torch.nn.Sequential(
            torch.nn.SiLU(), torch.nn.Linear(hidden_size, 6 * hidden_size)
        )

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (
            self.adaLN_modulation(condition).chunk(6, dim=1)
        )
        attention_input = self.norm1(tokens) * (1 + scale_a.unsqueeze(1))
        attention_input = attention_input + shift_a.unsqueeze(1)
        tokens = tokens + gate_a.unsqueeze(1) * self.attn(attention_input)
        mlp_input = self.norm2(tokens) * (1 + scale_m.unsqueeze(1))
        mlp_input = mlp_input + shift_m.unsqueeze(1)
        return tokens + gate_m.unsqueeze(1) * self.mlp(mlp_input)


class TinyAttentionDiT(torch.nn.Module):
    in_channels = 1
    patch_size = 1
    num_heads = 1

    def __init__(self) -> None:
        super().__init__()
        hidden = 4
        self.x_embedder = TinyPatchEmbedder(1, hidden)
        self.t_embedder = TinyTimeEmbedder(hidden)
        self.y_embedder = TinyLabelEmbedder(3, hidden)
        self.register_buffer("pos_embed", torch.zeros(1, 4, hidden))
        self.blocks = torch.nn.ModuleList(
            [TinyAttentionBlock(hidden, 1) for _ in range(6)]
        )
        self.final_layer = TinyFinalLayer(hidden, 2)

    def forward(
        self, latent: torch.Tensor, timestep: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        tokens = self.x_embedder(latent) + self.pos_embed
        condition = self.t_embedder(timestep) + self.y_embedder(labels, self.training)
        for block in self.blocks:
            tokens = block(tokens, condition)
        tokens = self.final_layer(tokens, condition)
        batch = latent.shape[0]
        return tokens.reshape(batch, 2, 2, 2).permute(0, 3, 1, 2)


def make_target() -> TargetModelWrapper:
    model = TinyAttentionDiT().eval()
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    wrapper = TargetModelWrapper(model, schedule)
    wrapper.freeze_target()
    return wrapper


def make_drafter(target: TargetModelWrapper) -> DFlashParallelFREEDrafter:
    return DFlashParallelFREEDrafter(
        target.target,
        target_hidden_layers=(0, 1, 2, 3, 4),
        draft_depth=1,
        num_train_timesteps=8,
        head_rank=2,
    )


def test_target_hidden_states_are_captured_in_one_target_forward() -> None:
    target = make_target()
    latent = torch.randn(2, 1, 2, 2)
    timestep = torch.tensor([6, 5])
    labels = torch.tensor([0, 1])
    calls = 0

    def count_forward(*_args: object) -> None:
        nonlocal calls
        calls += 1

    handle = target.target.register_forward_hook(count_forward)
    prediction = target.predict(
        latent,
        timestep,
        labels,
        capture_hidden_layers=(0, 1, 2, 3, 4),
    )
    handle.remove()

    assert calls == 1
    assert prediction.target_hidden_features is not None
    assert len(prediction.target_hidden_features) == 5
    assert all(item.shape == (2, 4, 4) for item in prediction.target_hidden_features)
    assert all(not item.requires_grad for item in prediction.target_hidden_features)


def test_dflash_uses_one_block_without_expanding_backbone_batch() -> None:
    target = make_target()
    drafter = make_drafter(target)
    latent = torch.randn(2, 1, 2, 2)
    timestep = torch.tensor([6, 5])
    labels = torch.tensor([0, 1])
    target_prediction = target.predict(
        latent,
        timestep,
        labels,
        capture_hidden_layers=drafter.target_hidden_layers,
    )
    seen_batches: list[int] = []

    def count_block(
        _module: torch.nn.Module,
        inputs: tuple[torch.Tensor, ...],
        _output: torch.Tensor,
    ) -> None:
        seen_batches.append(int(inputs[0].shape[0]))

    handles = [block.register_forward_hook(count_block) for block in drafter.blocks]
    output = drafter.forward_parallel(
        latent,
        target_prediction.feature,
        torch.tensor([[5, 4, 3], [4, 3, 2]]),
        labels,
        target_hidden_features=target_prediction.target_hidden_features,
    )
    for handle in handles:
        handle.remove()

    assert drafter.draft_depth == 1
    assert drafter.context_projection.in_features == 5 * 4
    assert drafter.context_projection.out_features == 4
    assert seen_batches == [2]
    assert output.backbone_batch_size == 2
    assert output.epsilon.shape == (2, 3, 1, 2, 2)
    assert output.feature.shape == (2, 3, 4, 4)


def test_dflash_context_bypasses_query_projection_and_receives_gradients() -> None:
    target = make_target()
    drafter = make_drafter(target)
    latent = torch.randn(1, 1, 2, 2)
    labels = torch.tensor([1])
    target_prediction = target.predict(
        latent,
        torch.tensor([6]),
        labels,
        capture_hidden_layers=drafter.target_hidden_layers,
    )
    qkv_calls = [0 for _ in drafter.blocks]
    handles = []
    for index, block in enumerate(drafter.blocks):
        def count_qkv(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            _output: torch.Tensor,
            *,
            layer_index: int = index,
        ) -> None:
            qkv_calls[layer_index] += 1

        handles.append(block.attn.qkv.register_forward_hook(count_qkv))

    output = drafter.forward_parallel(
        latent,
        target_prediction.feature,
        torch.tensor([5, 4]),
        labels,
        target_hidden_features=target_prediction.target_hidden_features,
    )
    for handle in handles:
        handle.remove()
    output.epsilon.square().mean().backward()

    # Each qkv module runs once for draft tokens. Context K/V is built with
    # only the K and V weight slices, so it never enters the Q path.
    assert qkv_calls == [1]
    assert drafter.context_projection.weight.grad is not None
    assert drafter.context_norm.weight.grad is not None
    assert all(block.attn.qkv.weight.grad is not None for block in drafter.blocks)


def test_dflash_does_not_fuse_the_legacy_free_top_feature_into_input() -> None:
    target = make_target()
    drafter = make_drafter(target).eval()
    latent = torch.randn(1, 1, 2, 2)
    labels = torch.tensor([1])
    target_prediction = target.predict(
        latent,
        torch.tensor([6]),
        labels,
        capture_hidden_layers=drafter.target_hidden_layers,
    )
    kwargs = {
        "latent": latent,
        "timesteps": torch.tensor([5, 4]),
        "labels": labels,
        "target_hidden_features": target_prediction.target_hidden_features,
    }
    first = drafter.forward_parallel(
        previous_feature=torch.zeros_like(target_prediction.feature), **kwargs
    )
    second = drafter.forward_parallel(
        previous_feature=torch.randn_like(target_prediction.feature), **kwargs
    )
    torch.testing.assert_close(first.epsilon, second.epsilon)
    torch.testing.assert_close(first.feature, second.feature)


def test_dflash_requires_exactly_five_target_layers_and_features() -> None:
    target = make_target()
    with pytest.raises(ValueError, match="exactly five"):
        DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=(0, 1, 2, 3),
            num_train_timesteps=8,
            head_rank=2,
        )

    with pytest.raises(ValueError, match="one block"):
        DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=(0, 1, 2, 3, 4),
            draft_depth=5,
            num_train_timesteps=8,
            head_rank=2,
        )

    drafter = make_drafter(target)
    latent = torch.randn(1, 1, 2, 2)
    labels = torch.tensor([1])
    prediction = target.predict(
        latent,
        torch.tensor([6]),
        labels,
        capture_hidden_layers=drafter.target_hidden_layers,
    )
    assert prediction.target_hidden_features is not None
    with pytest.raises(ValueError, match="five target hidden features"):
        drafter.forward_parallel(
            latent,
            prediction.feature,
            torch.tensor([5, 4]),
            labels,
            target_hidden_features=prediction.target_hidden_features[:4],
        )


def test_dflash_freezes_shared_modules_and_trains_only_draft_side() -> None:
    target = make_target()
    drafter = make_drafter(target)
    drafter.assert_dflash_trainable_contract()
    for module_name in ("x_embedder", "t_embedder", "y_embedder", "projection"):
        assert all(
            not parameter.requires_grad
            for parameter in getattr(drafter, module_name).parameters()
        )
    for module_name in ("blocks", "context_projection", "context_norm"):
        assert all(
            parameter.requires_grad
            for parameter in getattr(drafter, module_name).parameters()
        )
