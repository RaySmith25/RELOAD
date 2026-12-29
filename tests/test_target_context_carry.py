from __future__ import annotations

import pytest
import torch

from free.target_context_carry import (
    committed_parent_position,
    select_carried_target_context,
)
from free.sampler import sample_free_strict
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from free.target_wrapper import TargetModelWrapper
from free.types import ModelPrediction, VerificationTrace
from conftest import TinyDiT


def trace(committed: int, rejected: int | None) -> VerificationTrace:
    return VerificationTrace(
        accepted_length=committed if rejected is None else rejected,
        first_rejection_position=rejected,
        committed_states=[torch.tensor([index]) for index in range(committed)],
        log_acceptance_probabilities=[],
        accepted=[],
    )


def test_rejection_carries_parent_of_reflection_residual() -> None:
    assert committed_parent_position(trace(3, 2), 8) == 2


def test_full_accept_carries_parent_of_last_proposal() -> None:
    assert committed_parent_position(trace(8, None), 8) == 7


def test_select_context_preserves_sample_batch() -> None:
    prediction = ModelPrediction(
        epsilon=torch.empty(0),
        feature=torch.arange(24).reshape(6, 4),
        target_hidden_features=(
            torch.arange(12).reshape(6, 2),
            torch.arange(18).reshape(6, 3),
        ),
    )
    carried = select_carried_target_context(
        prediction, trace(2, 1), proposal_count=3, sample_batch_size=2
    )
    assert carried.source_position == 1
    torch.testing.assert_close(carried.feature, prediction.feature[2:4])
    torch.testing.assert_close(
        carried.hidden_features[1], prediction.target_hidden_features[1][2:4]
    )


def test_missing_hidden_features_is_rejected() -> None:
    prediction = ModelPrediction(epsilon=torch.empty(0), feature=torch.zeros(2, 4))
    with pytest.raises(ValueError, match="did not capture"):
        select_carried_target_context(
            prediction, trace(1, 0), proposal_count=2, sample_batch_size=1
        )


class OracleDrafter(torch.nn.Module):
    def __init__(self, target: TargetModelWrapper):
        super().__init__()
        self.target = target

    def forward(
        self,
        latent: torch.Tensor,
        previous_feature: torch.Tensor,
        timestep: torch.Tensor,
        labels: torch.Tensor,
    ):
        del previous_feature
        return self.target.predict(latent, timestep, labels)


def test_carry_reaches_terminal_state_with_fewer_target_calls() -> None:
    torch.manual_seed(0)
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    target = TargetModelWrapper(TinyDiT().eval(), schedule)
    drafter = OracleDrafter(target)
    initial_noise = torch.randn(1, 1, 2, 2)
    labels = torch.tensor([0])
    fresh = sample_free_strict(
        target,
        drafter,
        initial_noise.clone(),
        labels,
        draft_length=2,
        generator=torch.Generator().manual_seed(5),
        target_context_mode="fresh",
    )
    carried = sample_free_strict(
        target,
        drafter,
        initial_noise.clone(),
        labels,
        draft_length=2,
        generator=torch.Generator().manual_seed(5),
        target_context_mode="carry",
    )
    assert torch.isfinite(carried.sample).all()
    assert all(item.first_rejection_position is None for item in carried.statistics.rounds)
    assert carried.statistics.target_forwards < fresh.statistics.target_forwards
    speculative_rounds = [
        item for item in carried.statistics.rounds if item.proposed_length
    ]
    assert speculative_rounds[0].extra["used_carried_target_context"] is False
    assert all(
        item.extra["used_carried_target_context"] for item in speculative_rounds[1:]
    )
