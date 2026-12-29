from __future__ import annotations

import torch

from free.types import DraftStepRecord
from free.verification import verify_draft_prefix


def make_record(mean: float, output: float, variance: float = 1.0) -> DraftStepRecord:
    tensor_mean = torch.tensor([[mean]], dtype=torch.float32)
    return DraftStepRecord(
        step_index=0,
        timestep=2,
        input_latent=None,
        input_feature=None,
        predicted_feature=None,
        predicted_epsilon=None,
        transition_mean=tensor_mean,
        transition_variance=torch.tensor([[variance]], dtype=torch.float32),
        output_latent=torch.tensor([[output]], dtype=torch.float32),
        metadata={},
    )


def test_all_accept_prefix() -> None:
    records = [make_record(0, 0), make_record(1, 1)]
    trace = verify_draft_prefix(records, [torch.tensor([[0.0]]), torch.tensor([[1.0]])])
    assert trace.accepted_length == 2
    assert trace.first_rejection_position is None
    assert len(trace.committed_states) == 2


def test_middle_rejection_discards_suffix_and_commits_correction() -> None:
    records = [make_record(0, 0), make_record(1, 1, variance=0), make_record(2, 2)]
    target_means = [torch.tensor([[0.0]]), torch.tensor([[3.0]]), torch.tensor([[2.0]])]
    trace = verify_draft_prefix(records, target_means)
    assert trace.accepted_length == 1
    assert trace.first_rejection_position == 1
    assert len(trace.committed_states) == 2
    torch.testing.assert_close(trace.committed_states[-1], torch.tensor([[3.0]]))
