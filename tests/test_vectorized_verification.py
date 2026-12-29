from __future__ import annotations

import torch

from free.types import DraftStepRecord
from free.verification import verify_draft_prefix


def _record(index: int, proposal_mean: float, sample: float) -> DraftStepRecord:
    shape = (1, 1, 2, 2)
    return DraftStepRecord(
        step_index=index,
        timestep=900 - index,
        input_latent=None,
        input_feature=None,
        predicted_feature=None,
        predicted_epsilon=None,
        transition_mean=torch.full(shape, proposal_mean),
        transition_variance=torch.ones((1, 1, 1, 1)),
        output_latent=torch.full(shape, sample),
        metadata={},
    )


def test_vectorized_strict_coupling_matches_scalar_with_fixed_uniforms() -> None:
    records = [_record(0, 0.0, 0.0), _record(1, 0.0, 0.0), _record(2, 1.0, 1.0)]
    target_means = [
        torch.zeros((1, 1, 2, 2)),
        torch.full((1, 1, 2, 2), 10.0),
        torch.ones((1, 1, 2, 2)),
    ]
    uniforms = [torch.tensor([0.5]), torch.tensor([0.5]), torch.tensor([0.5])]

    scalar = verify_draft_prefix(records, target_means, uniforms=uniforms)
    vectorized = verify_draft_prefix(
        records, target_means, uniforms=uniforms, vectorized=True
    )

    assert vectorized.accepted_length == scalar.accepted_length == 1
    assert vectorized.first_rejection_position == scalar.first_rejection_position == 1
    assert len(vectorized.committed_states) == len(scalar.committed_states) == 2
    for actual, expected in zip(
        vectorized.committed_states, scalar.committed_states, strict=True
    ):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(vectorized.accepted, scalar.accepted, strict=True):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(
        vectorized.log_acceptance_probabilities,
        scalar.log_acceptance_probabilities,
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


def test_vectorized_strict_coupling_all_accepts() -> None:
    records = [_record(index, float(index), float(index)) for index in range(4)]
    target_means = [record.transition_mean.clone() for record in records]
    uniforms = [torch.tensor([0.9]) for _ in records]

    trace = verify_draft_prefix(
        records, target_means, uniforms=uniforms, vectorized=True
    )

    assert trace.accepted_length == 4
    assert trace.first_rejection_position is None
    assert len(trace.committed_states) == 4
