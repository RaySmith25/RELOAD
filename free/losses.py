from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class FREELossOutput:
    total: torch.Tensor
    noise: torch.Tensor
    feature: torch.Tensor
    smooth: torch.Tensor


def free_training_loss(
    predicted_epsilon: torch.Tensor,
    reference_epsilon: torch.Tensor,
    predicted_feature: torch.Tensor,
    reference_feature: torch.Tensor,
    *,
    feature_weight: float,
    smooth_weight: float,
    smooth_l1_beta: float = 1.0,
    cosine_epsilon: float = 1e-8,
) -> FREELossOutput:
    """FREE Eqs. (2)-(6), with explicit configurable Smooth-L1 beta."""

    noise = functional.mse_loss(predicted_epsilon.float(), reference_epsilon.float())
    pred = predicted_feature.float()
    ref = reference_feature.float()
    cosine = functional.cosine_similarity(pred, ref, dim=-1, eps=cosine_epsilon)
    feature = (1.0 - cosine).mean()
    smooth = functional.smooth_l1_loss(pred, ref, beta=smooth_l1_beta, reduction="mean")
    total = noise + feature_weight * feature + smooth_weight * smooth
    return FREELossOutput(total=total, noise=noise, feature=feature, smooth=smooth)

