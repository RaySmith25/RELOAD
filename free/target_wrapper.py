from __future__ import annotations

from typing import Any

import torch

from .feature_extractor import FeatureInfo, LastBlockOutputExtractor
from .schedules import FixedPosteriorDDPMSchedule, TransitionStatistics
from .types import ModelPrediction


class TargetModelWrapper(torch.nn.Module):
    """Non-owning wrapper around the official DiT model.

    Parameters are registered once through ``target``; the wrapper never
    copies or reloads target weights.
    """

    def __init__(self, target: torch.nn.Module, schedule: FixedPosteriorDDPMSchedule):
        super().__init__()
        self.target = target
        self.schedule = schedule
        self.feature_extractor = LastBlockOutputExtractor(target)

    @property
    def in_channels(self) -> int:
        return int(getattr(self.target, "in_channels"))

    def forward_target(self, x: torch.Tensor, timesteps: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.target(x, timesteps, labels)

    def forward_with_feature(
        self, x: torch.Tensor, timesteps: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, FeatureInfo]:
        return self.feature_extractor.forward(x, timesteps, labels)

    def extract_free_feature(
        self, x: torch.Tensor, timesteps: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, FeatureInfo]:
        _, feature, info = self.forward_with_feature(x, timesteps, labels)
        return feature, info

    def predict(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
        *,
        guidance_scale: float = 1.0,
        null_labels: torch.Tensor | None = None,
        guidance_channels: int = 3,
        capture_hidden_layers: tuple[int, ...] | None = None,
    ) -> ModelPrediction:
        if guidance_scale == 1.0:
            if capture_hidden_layers:
                raw, feature, _, selected = self.feature_extractor.forward_with_layers(
                    x, timesteps, labels, layer_indices=capture_hidden_layers
                )
            else:
                raw, feature, _ = self.forward_with_feature(x, timesteps, labels)
                selected = None
            return ModelPrediction(raw[:, : self.in_channels], feature, raw, selected)
        if null_labels is None:
            raise ValueError("null_labels are required when guidance_scale != 1")
        packed_x = torch.cat([x, x], dim=0)
        packed_t = torch.cat([timesteps, timesteps], dim=0)
        packed_y = torch.cat([labels, null_labels], dim=0)
        if capture_hidden_layers:
            raw, feature, _, packed_selected = self.feature_extractor.forward_with_layers(
                packed_x, packed_t, packed_y, layer_indices=capture_hidden_layers
            )
            selected = tuple(
                item.chunk(2, dim=0)[0] for item in packed_selected
            )
        else:
            raw, feature, _ = self.forward_with_feature(packed_x, packed_t, packed_y)
            selected = None
        cond_eps, uncond_eps = raw[:, : self.in_channels].chunk(2, dim=0)
        # Official facebookresearch/DiT applies CFG only to the first three
        # epsilon channels by default for reproducibility. We return the first
        # (conditional) half of that official packed behavior.
        guided_channels = min(guidance_channels, self.in_channels)
        epsilon = cond_eps.clone()
        epsilon[:, :guided_channels] = uncond_eps[:, :guided_channels] + guidance_scale * (
            cond_eps[:, :guided_channels] - uncond_eps[:, :guided_channels]
        )
        # The paper does not define CFG feature mixing. We conservatively use
        # the conditional branch and record this as unresolved in the docs.
        cond_feature = feature.chunk(2, dim=0)[0]
        return ModelPrediction(epsilon, cond_feature, raw, selected)

    def predict_transition_statistics(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
        **prediction_kwargs: Any,
    ) -> tuple[TransitionStatistics, ModelPrediction]:
        prediction = self.predict(x, timesteps, labels, **prediction_kwargs)
        stats = self.schedule.transition_statistics(x, prediction.epsilon, timesteps)
        return stats, prediction

    def freeze_target(self) -> None:
        self.target.eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
