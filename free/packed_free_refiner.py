from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from .dflash_parallel_drafter import DFlashParallelFREEDrafter
from .drafter import FREEDrafter
from .parallel_drafter import ParallelModelPrediction
from .role_decoupled_dflash import RoleDecoupledDFlash


class PackedFREELocalRefiner(torch.nn.Module):
    """Expose a serial FREE one-step drafter as an independent packed batch.

    Every packed item has a single local timestep.  There is no attention or
    feature exchange across horizon positions; the horizon dimension is folded
    into the ordinary batch dimension only.
    """

    def __init__(self, target: torch.nn.Module) -> None:
        super().__init__()
        self.free_drafter = FREEDrafter(target)

    def forward_parallel(
        self,
        latent: torch.Tensor,
        previous_feature: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
        *,
        label_embedding: torch.Tensor | None = None,
        target_hidden_features: Sequence[torch.Tensor] | None = None,
    ) -> ParallelModelPrediction:
        del target_hidden_features
        if timesteps.ndim == 2:
            if timesteps.shape[1] != 1:
                raise ValueError("Packed FREE refiner accepts one local timestep per item")
            local_timestep = timesteps[:, 0]
        elif timesteps.ndim == 1:
            local_timestep = timesteps
        else:
            raise ValueError("timesteps must have shape [B] or [B,1]")
        prediction = self.free_drafter(
            latent,
            previous_feature,
            local_timestep,
            labels,
            label_embedding=label_embedding,
        )
        return ParallelModelPrediction(
            epsilon=prediction.epsilon.unsqueeze(1),
            feature=prediction.feature.unsqueeze(1),
            backbone_batch_size=int(latent.shape[0]),
        )

    def load_free_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        incompatible = self.free_drafter.load_state_dict(state_dict, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"FREE180 checkpoint mismatch: {incompatible}")


class PackedFREERefinerDFlash(RoleDecoupledDFlash):
    """Frozen parallel DFlash coarse pass plus a packed FREE180 local refiner."""

    def __init__(
        self,
        coarse_drafter: DFlashParallelFREEDrafter,
        target: torch.nn.Module,
    ) -> None:
        # Reuse RoleDecoupledDFlash's strict packed-rerun protocol and replace
        # only its second-stage network with the FREE-style local block.
        super().__init__(coarse_drafter)
        self.reencoder_drafter = PackedFREELocalRefiner(target)
        self.freeze_coarse_drafter()

    def load_base_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        incompatible = self.base_drafter.load_state_dict(state_dict, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"DFlash checkpoint mismatch: {incompatible}")
        self.freeze_coarse_drafter()

    def load_free_refiner_state_dict(
        self, state_dict: Mapping[str, torch.Tensor]
    ) -> None:
        self.reencoder_drafter.load_free_state_dict(state_dict)

