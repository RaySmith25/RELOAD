from __future__ import annotations

from dataclasses import dataclass

import torch

from .types import ModelPrediction, VerificationTrace


@dataclass(frozen=True)
class CarriedTargetContext:
    """Target context for the parent of the newly committed current state.

    This is a drafter-conditioning cache, not an exact score at the committed
    child. Strictness is preserved only because every transition produced from
    this context is subsequently checked by the unchanged strict verifier.
    """

    source_position: int
    feature: torch.Tensor
    hidden_features: tuple[torch.Tensor, ...]


def committed_parent_position(trace: VerificationTrace, proposal_count: int) -> int:
    """Select the verified source whose transition produced the final commit."""
    if proposal_count <= 0:
        raise ValueError("proposal_count must be positive")
    advances = len(trace.committed_states)
    if advances <= 0 or advances > proposal_count:
        raise ValueError("verification trace committed-state count is invalid")
    # On rejection at r, the reflection residual is a target sample from
    # source r. On full acceptance, the final committed proposal is sampled
    # from source L-1. Both cases select advances-1.
    return advances - 1


def select_carried_target_context(
    prediction: ModelPrediction,
    trace: VerificationTrace,
    *,
    proposal_count: int,
    sample_batch_size: int,
    require_hidden_features: bool = True,
) -> CarriedTargetContext:
    """Extract one source context from a packed Target verification result."""
    if sample_batch_size <= 0:
        raise ValueError("sample_batch_size must be positive")
    if require_hidden_features and prediction.target_hidden_features is None:
        raise ValueError("packed verification did not capture Target hidden features")
    expected_batch = proposal_count * sample_batch_size
    if prediction.feature.shape[0] != expected_batch:
        raise ValueError("packed Target feature batch does not match proposal count")
    hidden_features = prediction.target_hidden_features or ()
    if any(value.shape[0] != expected_batch for value in hidden_features):
        raise ValueError("packed Target hidden batch does not match proposal count")
    position = committed_parent_position(trace, proposal_count)
    start = position * sample_batch_size
    end = start + sample_batch_size
    return CarriedTargetContext(
        source_position=position,
        feature=prediction.feature[start:end],
        hidden_features=tuple(
            value[start:end] for value in hidden_features
        ),
    )
