from __future__ import annotations

import copy
from collections.abc import Mapping

import torch

from .dflash_parallel_drafter import DFlashParallelFREEDrafter
from .parallel_drafter import ParallelModelPrediction


class RoleDecoupledDFlash(torch.nn.Module):
    """Frozen multi-horizon coarse DFlash plus specialized local reencoder.

    Both roles start from the same pretrained DFlash state.  The coarse model
    predicts all horizons from the anchor.  The reencoder sees packed on-policy
    future source states and is always queried with a length-one timestep, so
    every packed sample solves a local next-step task.
    """

    def __init__(self, coarse_drafter: DFlashParallelFREEDrafter) -> None:
        super().__init__()
        self.base_drafter = coarse_drafter
        self.reencoder_drafter = copy.deepcopy(coarse_drafter)
        self.packed_state_rerun = True
        # Match the strongest/current packed State Re-encoding protocol.  The
        # source for head k contains only innovations z_<k, so reusing the
        # stack in the final proposal remains causal while avoiding an
        # avoidable auxiliary/proposal distribution mismatch.
        self.packed_state_rerun_noise_mode = "shared_causal"
        self.check_packed_state_rerun_chain = True
        # In the standard aligned K=1/full-rerun path, final drift L consumes
        # coarse source x_{L-1}; coarse drift L would only build unused x_L.
        # Keep this inference optimization opt-in until strict/timing A/B has
        # established equivalence and a net benefit on the deployment GPU.
        self.omit_unused_terminal_coarse_prediction = False
        self.freeze_coarse_drafter()
        for parameter in self.reencoder_drafter.parameters():
            # Preserve DFlash's frozen Target-shared embeddings/projection.
            parameter.requires_grad_(False)
        for module_name in (
            "blocks", "context_projection", "context_norm",
            "head_down", "head_up", "head_bias",
        ):
            for parameter in getattr(self.reencoder_drafter, module_name).parameters():
                parameter.requires_grad_(True)

    @property
    def target_hidden_layers(self) -> tuple[int, ...]:
        return tuple(self.base_drafter.target_hidden_layers)

    def freeze_coarse_drafter(self) -> None:
        self.base_drafter.eval()
        for parameter in self.base_drafter.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> RoleDecoupledDFlash:
        super().train(mode)
        self.base_drafter.eval()
        return self

    def load_base_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        for drafter in (self.base_drafter, self.reencoder_drafter):
            incompatible = drafter.load_state_dict(state_dict, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(f"DFlash checkpoint mismatch: {incompatible}")
        self.freeze_coarse_drafter()

    def forward(self, *args: object, **kwargs: object) -> ParallelModelPrediction:
        return self.base_drafter(*args, **kwargs)

    def forward_parallel(self, *args: object, **kwargs: object) -> ParallelModelPrediction:
        return self.base_drafter.forward_parallel(*args, **kwargs)

    def reencode_parallel(
        self,
        *,
        coarse_latents: torch.Tensor,
        previous_feature: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
        target_hidden_features: tuple[torch.Tensor, ...],
    ) -> ParallelModelPrediction:
        if coarse_latents.ndim != 5:
            raise ValueError("coarse_latents must have shape [B,L,C,H,W]")
        batch, length = coarse_latents.shape[:2]
        if timesteps.ndim == 1:
            timesteps = timesteps.unsqueeze(0).expand(batch, -1)
        if timesteps.shape != (batch, length):
            raise ValueError("timesteps must have shape [B,L]")
        flat_latents = coarse_latents.detach().reshape(
            batch * length, *coarse_latents.shape[2:]
        )
        flat_timesteps = timesteps.reshape(batch * length, 1)
        flat_labels = labels.unsqueeze(1).expand(-1, length).reshape(-1)
        flat_feature = previous_feature.unsqueeze(1).expand(
            -1, length, -1, -1
        ).reshape(batch * length, *previous_feature.shape[1:])
        flat_hidden = tuple(
            value.unsqueeze(1).expand(-1, length, -1, -1).reshape(
                batch * length, *value.shape[1:]
            )
            for value in target_hidden_features
        )
        packed = self.reencoder_drafter.forward_parallel(
            flat_latents,
            flat_feature,
            flat_timesteps,
            flat_labels,
            target_hidden_features=flat_hidden,
        )
        return ParallelModelPrediction(
            epsilon=packed.epsilon[:, 0].reshape(
                batch, length, *packed.epsilon.shape[2:]
            ),
            feature=packed.feature[:, 0].reshape(
                batch, length, *packed.feature.shape[2:]
            ),
            backbone_batch_size=batch * length,
        )

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
