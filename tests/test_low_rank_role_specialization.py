from __future__ import annotations

import pytest
import torch

from free.low_rank_role_specialization import (
    ROLE_ADAPTER_GROUPS,
    LowRankLinearDelta,
    LowRankRoleSpecializedDFlash,
    normalize_role_adapter_spec,
)


class _TinyMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.fc2 = torch.nn.Linear(8, 4)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.gelu(self.fc1(value)))


class _TinyAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = torch.nn.Linear(4, 12)
        self.proj = torch.nn.Linear(4, 4)


class _TinyBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _TinyAttention()
        self.mlp = _TinyMLP()
        self.adaLN_modulation = torch.nn.Sequential(
            torch.nn.SiLU(), torch.nn.Linear(4, 24)
        )


class _TinyDFlash(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_TinyBlock()])
        self.context_projection = torch.nn.Linear(6, 4, bias=False)
        self.context_norm = torch.nn.LayerNorm(4)
        self.head_down = torch.nn.Linear(4, 2)
        self.head_up = torch.nn.Linear(2, 4)
        self.head_bias = torch.nn.Linear(4, 4)
        self.target_hidden_layers = (0, 1, 2, 3, 4)


def test_zero_initialized_delta_is_exact_and_only_adapter_is_trainable() -> None:
    base = torch.nn.Linear(11, 7)
    adapter = LowRankLinearDelta(base, rank=3, alpha=3)
    value = torch.randn(2, 5, 11)
    torch.testing.assert_close(adapter(value), base(value), rtol=0, atol=0)
    assert not any(parameter.requires_grad for parameter in adapter.base.parameters())
    assert adapter.down.weight.requires_grad
    assert adapter.up.weight.requires_grad


def test_merged_weight_matches_adapter_without_bias_change() -> None:
    base = torch.nn.Linear(9, 6)
    adapter = LowRankLinearDelta(base, rank=2, alpha=4)
    torch.nn.init.normal_(adapter.up.weight)
    value = torch.randn(4, 9)
    expected = torch.nn.functional.linear(
        value, adapter.merged_weight(), adapter.base.bias
    )
    torch.testing.assert_close(adapter(value), expected)


def test_role_adapter_spec_preserves_uniform_defaults_and_accepts_overrides() -> None:
    ranks, alphas = normalize_role_adapter_spec(role_rank=8, role_alpha=8)
    assert ranks == {name: 8 for name in ROLE_ADAPTER_GROUPS}
    assert alphas == {name: 8.0 for name in ROLE_ADAPTER_GROUPS}

    ranks, alphas = normalize_role_adapter_spec(
        role_rank=8,
        role_alpha=8,
        role_ranks={"attn_qkv": 12, "adaln": 2},
        role_alphas={"attn_qkv": 6},
    )
    assert ranks["attn_qkv"] == 12
    assert ranks["adaln"] == 2
    assert ranks["context_projection"] == 8
    assert alphas["attn_qkv"] == 6
    assert alphas["adaln"] == 8


@pytest.mark.parametrize(
    ("keywords", "error_type"),
    [
        ({"role_ranks": {"unknown": 4}}, ValueError),
        ({"role_ranks": {"attn_qkv": 0}}, ValueError),
        ({"role_ranks": {"attn_qkv": True}}, TypeError),
        ({"role_alphas": {"adaln": float("inf")}}, ValueError),
        ({"role_ranks": [4, 8]}, TypeError),
    ],
)
def test_role_adapter_spec_rejects_invalid_overrides(
    keywords: dict[str, object], error_type: type[Exception]
) -> None:
    with pytest.raises(error_type):
        normalize_role_adapter_spec(role_rank=8, role_alpha=8, **keywords)


def test_nonuniform_ranks_are_installed_on_the_requested_modules() -> None:
    ranks = {
        "context_projection": 1,
        "attn_qkv": 2,
        "attn_proj": 3,
        "mlp_fc1": 4,
        "mlp_fc2": 5,
        "adaln": 6,
    }
    alphas = {name: 2 * rank for name, rank in ranks.items()}
    module = LowRankRoleSpecializedDFlash(
        _TinyDFlash(), role_rank=8, role_alpha=8, role_ranks=ranks, role_alphas=alphas
    )
    block = module.reencoder_drafter.blocks[0]
    adapters = {
        "context_projection": module.reencoder_drafter.context_projection,
        "attn_qkv": block.attn.qkv,
        "attn_proj": block.attn.proj,
        "mlp_fc1": block.mlp.fc1,
        "mlp_fc2": block.mlp.fc2,
        "adaln": block.adaLN_modulation[-1],
    }
    assert all(isinstance(adapter, LowRankLinearDelta) for adapter in adapters.values())
    for name, adapter in adapters.items():
        assert adapter.down.out_features == ranks[name]
        assert adapter.scale == 2.0

    expected_count = (
        10 * ranks["context_projection"]
        + 16 * ranks["attn_qkv"]
        + 8 * ranks["attn_proj"]
        + 12 * ranks["mlp_fc1"]
        + 12 * ranks["mlp_fc2"]
        + 28 * ranks["adaln"]
    )
    assert module.role_parameter_count() == expected_count
    trainable = {id(parameter) for parameter in module.parameters() if parameter.requires_grad}
    adapter_parameters = {
        id(parameter)
        for adapter in adapters.values()
        for parameter in (adapter.down.weight, adapter.up.weight)
    }
    assert trainable == adapter_parameters


def test_uniform_state_dict_remains_strictly_loadable() -> None:
    source = LowRankRoleSpecializedDFlash(_TinyDFlash(), role_rank=3, role_alpha=3)
    explicit = {name: 3 for name in ROLE_ADAPTER_GROUPS}
    destination = LowRankRoleSpecializedDFlash(
        _TinyDFlash(),
        role_rank=8,
        role_alpha=8,
        role_ranks=explicit,
        role_alphas=explicit,
    )
    incompatible = destination.load_state_dict(source.state_dict(), strict=True)
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys


def test_full_role_adapter_merge_preserves_every_target_linear() -> None:
    ranks = {
        "context_projection": 1,
        "attn_qkv": 2,
        "attn_proj": 3,
        "mlp_fc1": 4,
        "mlp_fc2": 5,
        "adaln": 6,
    }
    module = LowRankRoleSpecializedDFlash(
        _TinyDFlash(),
        role_ranks=ranks,
        role_alphas=ranks,
    ).eval()
    block = module.reencoder_drafter.blocks[0]
    adapters_and_inputs = (
        (module.reencoder_drafter.context_projection, torch.randn(2, 6)),
        (block.attn.qkv, torch.randn(2, 4)),
        (block.attn.proj, torch.randn(2, 4)),
        (block.mlp.fc1, torch.randn(2, 4)),
        (block.mlp.fc2, torch.randn(2, 8)),
        (block.adaLN_modulation[-1], torch.randn(2, 4)),
    )
    for adapter, _value in adapters_and_inputs:
        torch.nn.init.normal_(adapter.up.weight)
    expected = [adapter(value) for adapter, value in adapters_and_inputs]

    module.merge_role_adapters_()
    block = module.reencoder_drafter.blocks[0]
    merged = (
        module.reencoder_drafter.context_projection,
        block.attn.qkv,
        block.attn.proj,
        block.mlp.fc1,
        block.mlp.fc2,
        block.adaLN_modulation[-1],
    )
    for linear, (_adapter, value), reference in zip(
        merged, adapters_and_inputs, expected
    ):
        assert isinstance(linear, torch.nn.Linear)
        torch.testing.assert_close(linear(value), reference)
    assert not any(isinstance(child, LowRankLinearDelta) for child in module.modules())
