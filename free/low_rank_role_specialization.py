from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import torch

from .dflash_parallel_drafter import DFlashParallelFREEDrafter
from .role_decoupled_dflash import RoleDecoupledDFlash


ROLE_ADAPTER_GROUPS = (
    "context_projection",
    "attn_qkv",
    "attn_proj",
    "mlp_fc1",
    "mlp_fc2",
    "adaln",
)


def role_adapter_group_from_module_name(name: str) -> str:
    """Map a named ``LowRankLinearDelta`` to its audited placement group.

    Keeping this mapping next to the adapter implementation prevents training
    and evaluation scripts from silently disagreeing about what constitutes
    attention, MLP, or conditioning in the A2 placement ablation.
    """
    if name.endswith("context_projection"):
        return "context_projection"
    if name.endswith("attn.qkv"):
        return "attn_qkv"
    if name.endswith("attn.proj"):
        return "attn_proj"
    if name.endswith("mlp.fc1"):
        return "mlp_fc1"
    if name.endswith("mlp.fc2"):
        return "mlp_fc2"
    if "adaLN_modulation" in name:
        return "adaln"
    raise ValueError(f"unclassified Role-LoRA adapter module: {name}")


def normalize_role_adapter_train_groups(
    groups: Iterable[str] | None,
) -> frozenset[str]:
    """Validate the trainable placement subset used by the A2 ablation."""
    if groups is None:
        return frozenset(ROLE_ADAPTER_GROUPS)
    if isinstance(groups, (str, bytes)):
        raise TypeError("role_adapter_train_groups must be a list of group names")
    values = tuple(groups)
    if any(not isinstance(name, str) for name in values):
        raise TypeError("role_adapter_train_groups entries must be strings")
    if len(values) != len(set(values)):
        raise ValueError("role_adapter_train_groups must not contain duplicates")
    unknown = sorted(set(values) - set(ROLE_ADAPTER_GROUPS))
    if unknown:
        raise ValueError(f"unknown role_adapter_train_groups: {unknown}")
    return frozenset(values)


def normalize_role_adapter_spec(
    *,
    role_rank: int,
    role_alpha: float | None,
    role_ranks: Mapping[str, int] | None = None,
    role_alphas: Mapping[str, float] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Resolve scalar defaults plus optional per-module overrides."""

    def positive_rank(value: object, label: str) -> int:
        if isinstance(value, bool):
            raise TypeError(f"{label} must be a positive integer")
        try:
            converted = int(value)  # type: ignore[arg-type]
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise TypeError(f"{label} must be a positive integer") from error
        if converted <= 0 or numeric != converted:
            raise ValueError(f"{label} must be a positive integer")
        return converted

    def positive_alpha(value: object, label: str) -> float:
        if isinstance(value, bool):
            raise TypeError(f"{label} must be positive")
        try:
            converted = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise TypeError(f"{label} must be positive") from error
        if not math.isfinite(converted) or converted <= 0:
            raise ValueError(f"{label} must be positive and finite")
        return converted

    default_rank = positive_rank(role_rank, "role_rank")
    default_alpha = positive_alpha(
        default_rank if role_alpha is None else role_alpha,
        "role_alpha",
    )
    ranks = {name: default_rank for name in ROLE_ADAPTER_GROUPS}
    alphas = {name: default_alpha for name in ROLE_ADAPTER_GROUPS}

    for overrides, destination, converter, label in (
        (role_ranks, ranks, positive_rank, "role_ranks"),
        (role_alphas, alphas, positive_alpha, "role_alphas"),
    ):
        if overrides is None:
            continue
        if not isinstance(overrides, Mapping):
            raise TypeError(f"{label} must be a mapping")
        unknown = sorted(
            str(name) for name in set(overrides) - set(ROLE_ADAPTER_GROUPS)
        )
        if unknown:
            raise ValueError(f"unknown {label} keys: {unknown}")
        for name, value in overrides.items():
            destination[name] = converter(value, f"{label}.{name}")
    return ranks, alphas


class LowRankLinearDelta(torch.nn.Module):
    """A frozen linear map plus a zero-initialized mergeable low-rank delta."""

    def __init__(
        self,
        base: torch.nn.Linear,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.down = torch.nn.Linear(base.in_features, rank, bias=False)
        self.up = torch.nn.Linear(rank, base.out_features, bias=False)
        self.scale = float(alpha) / float(rank)
        torch.nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.base(value) + self.up(self.down(value)) * self.scale

    @property
    def weight(self) -> torch.Tensor:
        # DFlash's context-KV builder reads qkv.weight directly rather than
        # calling the whole qkv layer, so expose the differentiable merged map.
        return self.base.weight + self.scale * (
            self.up.weight @ self.down.weight
        )

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self.weight


class LowRankRoleSpecializedDFlash(RoleDecoupledDFlash):
    """Full-state packed rerun with a low-rank reencoder-role parameter shift."""

    def __init__(
        self,
        coarse_drafter: DFlashParallelFREEDrafter,
        *,
        role_rank: int = 8,
        role_alpha: float | None = None,
        role_ranks: Mapping[str, int] | None = None,
        role_alphas: Mapping[str, float] | None = None,
        defer_adapter_init: bool = False,
    ) -> None:
        self.role_rank = int(role_rank)
        self.role_alpha = float(role_rank if role_alpha is None else role_alpha)
        self.role_ranks, self.role_alphas = normalize_role_adapter_spec(
            role_rank=role_rank,
            role_alpha=role_alpha,
            role_ranks=role_ranks,
            role_alphas=role_alphas,
        )
        self._role_adapters_installed = False
        super().__init__(coarse_drafter)
        # Only the second-pass low-rank deltas are trainable.
        for parameter in self.reencoder_drafter.parameters():
            parameter.requires_grad_(False)
        if not defer_adapter_init:
            self.install_role_adapters()

    @staticmethod
    def _replace_linear(
        parent: torch.nn.Module,
        name: str,
        rank: int,
        alpha: float,
    ) -> None:
        module = getattr(parent, name)
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"role adapter target {name} is not Linear")
        setattr(
            parent,
            name,
            LowRankLinearDelta(module, rank, alpha),
        )

    def install_role_adapters(self) -> None:
        if self._role_adapters_installed:
            return
        self._replace_linear(
            self.reencoder_drafter,
            "context_projection",
            self.role_ranks["context_projection"],
            self.role_alphas["context_projection"],
        )
        for block in self.reencoder_drafter.blocks:
            self._replace_linear(
                block.attn,
                "qkv",
                self.role_ranks["attn_qkv"],
                self.role_alphas["attn_qkv"],
            )
            self._replace_linear(
                block.attn,
                "proj",
                self.role_ranks["attn_proj"],
                self.role_alphas["attn_proj"],
            )
            self._replace_linear(
                block.mlp,
                "fc1",
                self.role_ranks["mlp_fc1"],
                self.role_alphas["mlp_fc1"],
            )
            self._replace_linear(
                block.mlp,
                "fc2",
                self.role_ranks["mlp_fc2"],
                self.role_alphas["mlp_fc2"],
            )
            modulation = block.adaLN_modulation
            if not isinstance(modulation, torch.nn.Sequential):
                raise TypeError("AdaLN modulation must be Sequential")
            linear_index = next(
                index
                for index in range(len(modulation) - 1, -1, -1)
                if isinstance(modulation[index], torch.nn.Linear)
            )
            modulation[linear_index] = LowRankLinearDelta(
                modulation[linear_index],
                self.role_ranks["adaln"],
                self.role_alphas["adaln"],
            )
        self._role_adapters_installed = True

    def load_base_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        if self._role_adapters_installed:
            raise RuntimeError("base checkpoint must be loaded before role adapters")
        super().load_base_state_dict(state_dict)
        for parameter in self.reencoder_drafter.parameters():
            parameter.requires_grad_(False)
        self.install_role_adapters()

    def role_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for module in self.modules()
            if isinstance(module, LowRankLinearDelta)
            for parameter in (
                module.down.weight,
                module.up.weight,
            )
        )

    def configure_trainable_role_adapter_groups(
        self, groups: Iterable[str] | None
    ) -> dict[str, int]:
        """Freeze absent A2 placements while preserving checkpoint schema.

        All six adapters remain instantiated. Excluded adapters start with a
        zero B/up matrix and are frozen, so their exact function is the
        identity delta while checkpoints remain loadable by the ordinary
        six-placement inference path.
        """
        self.install_role_adapters()
        selected = normalize_role_adapter_train_groups(groups)
        counts = {name: 0 for name in ROLE_ADAPTER_GROUPS}
        seen = {name: 0 for name in ROLE_ADAPTER_GROUPS}
        for module_name, module in self.named_modules():
            if not isinstance(module, LowRankLinearDelta):
                continue
            group = role_adapter_group_from_module_name(module_name)
            seen[group] += 1
            enabled = group in selected
            parameters = [module.down.weight, module.up.weight]
            for parameter in parameters:
                parameter.requires_grad_(enabled)
                if enabled:
                    counts[group] += parameter.numel()
            if not enabled and torch.count_nonzero(module.up.weight).item() != 0:
                raise RuntimeError(
                    "an excluded Role-LoRA placement already has a nonzero "
                    f"delta: {module_name}"
                )
        missing = sorted(name for name, count in seen.items() if count == 0)
        if missing:
            raise RuntimeError(f"Role-LoRA placement groups are missing: {missing}")
        self._trainable_role_adapter_groups = selected
        return counts

    def assert_role_adapter_trainable_contract(self) -> None:
        selected = getattr(
            self,
            "_trainable_role_adapter_groups",
            frozenset(ROLE_ADAPTER_GROUPS),
        )
        for module_name, module in self.named_modules():
            if not isinstance(module, LowRankLinearDelta):
                continue
            group = role_adapter_group_from_module_name(module_name)
            expected = group in selected
            parameters = [module.down.weight, module.up.weight]
            if any(parameter.requires_grad != expected for parameter in parameters):
                raise RuntimeError(
                    "Role-LoRA placement trainability mismatch: "
                    f"module={module_name}, group={group}, expected={expected}"
                )

    @torch.no_grad()
    def merge_role_adapters_(self) -> None:
        """Replace every adapter by one ordinary Linear for deployment."""
        def merge(parent: torch.nn.Module, name: str) -> None:
            adapter = getattr(parent, name)
            if not isinstance(adapter, LowRankLinearDelta):
                raise TypeError(f"expected role adapter at {name}")
            linear = torch.nn.Linear(
                adapter.base.in_features,
                adapter.base.out_features,
                bias=adapter.base.bias is not None,
                device=adapter.base.weight.device,
                dtype=adapter.base.weight.dtype,
            )
            linear.weight.copy_(adapter.merged_weight())
            if linear.bias is not None:
                linear.bias.copy_(adapter.base.bias)
            for parameter in linear.parameters():
                parameter.requires_grad_(False)
            setattr(parent, name, linear)

        merge(self.reencoder_drafter, "context_projection")
        for block in self.reencoder_drafter.blocks:
            merge(block.attn, "qkv")
            merge(block.attn, "proj")
            merge(block.mlp, "fc1")
            merge(block.mlp, "fc2")
            modulation = block.adaLN_modulation
            adapter_index = next(
                index
                for index in range(len(modulation) - 1, -1, -1)
                if isinstance(modulation[index], LowRankLinearDelta)
            )
            adapter = modulation[adapter_index]
            linear = torch.nn.Linear(
                adapter.base.in_features,
                adapter.base.out_features,
                bias=adapter.base.bias is not None,
                device=adapter.base.weight.device,
                dtype=adapter.base.weight.dtype,
            )
            linear.weight.copy_(adapter.merged_weight())
            if linear.bias is not None:
                linear.bias.copy_(adapter.base.bias)
            for parameter in linear.parameters():
                parameter.requires_grad_(False)
            modulation[adapter_index] = linear
        self._role_adapters_installed = False
