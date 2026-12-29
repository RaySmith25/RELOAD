from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class AttentionKV:
    """Per-draft-layer context K/V built from fused target hidden features."""

    layer_index: int
    key: torch.Tensor
    value: torch.Tensor


@dataclass
class ModelPrediction:
    """A noise prediction and the FREE top-block feature."""

    epsilon: torch.Tensor
    feature: torch.Tensor
    raw_output: torch.Tensor | None = None
    target_hidden_features: tuple[torch.Tensor, ...] | None = None


@dataclass
class DraftStepRecord:
    """One autoregressive draft transition.

    Large tensors are optional so production runs can retain statistics only.
    """

    step_index: int
    timestep: int
    input_latent: torch.Tensor | None
    input_feature: torch.Tensor | None
    predicted_feature: torch.Tensor | None
    predicted_epsilon: torch.Tensor | None
    transition_mean: torch.Tensor
    transition_variance: torch.Tensor
    output_latent: torch.Tensor
    metadata: dict[str, Any]


@dataclass
class VerificationTrace:
    accepted_length: int
    first_rejection_position: int | None
    committed_states: list[torch.Tensor]
    log_acceptance_probabilities: list[torch.Tensor]
    accepted: list[torch.Tensor]
