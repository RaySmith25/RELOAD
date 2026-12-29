from __future__ import annotations

import copy

import pytest
import torch

from free.dflash_parallel_drafter import DFlashParallelFREEDrafter
from free.role_decoupled_dflash import RoleDecoupledDFlash
from free.rollout import parallel_draft_rollout
from free.sampler import sample_free_strict
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from free.target_wrapper import TargetModelWrapper
from test_kv_parallel_drafter import TinyAttentionDiT


def _make_case(
    length: int,
) -> tuple[
    TargetModelWrapper,
    RoleDecoupledDFlash,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, ...],
    list[int],
]:
    torch.manual_seed(20260819)
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(32))
    target = TargetModelWrapper(TinyAttentionDiT().eval(), schedule)
    target.freeze_target()
    base = DFlashParallelFREEDrafter(
        target.target,
        target_hidden_layers=(0, 1, 2, 3, 4),
        draft_depth=1,
        num_train_timesteps=schedule.num_train_timesteps,
        head_rank=2,
    ).eval()
    drafter = RoleDecoupledDFlash(base).eval()
    initial = torch.randn(1, 1, 2, 2)
    labels = torch.tensor([1])
    first_timestep = 24
    timesteps = list(range(first_timestep, first_timestep - length, -1))
    anchor_prediction = target.predict(
        initial,
        torch.tensor([first_timestep + 1]),
        labels,
        capture_hidden_layers=drafter.target_hidden_layers,
    )
    assert anchor_prediction.target_hidden_features is not None
    return (
        target,
        drafter,
        initial,
        labels,
        anchor_prediction.feature,
        anchor_prediction.target_hidden_features,
        timesteps,
    )


def _record_coarse_lengths(drafter: RoleDecoupledDFlash) -> list[int]:
    lengths: list[int] = []
    original = drafter.base_drafter.forward_parallel

    def recorded(*args: object, **kwargs: object):
        timestep = args[2] if len(args) >= 3 else kwargs["timesteps"]
        assert isinstance(timestep, torch.Tensor)
        lengths.append(int(timestep.shape[-1]))
        return original(*args, **kwargs)

    drafter.base_drafter.forward_parallel = recorded  # type: ignore[method-assign]
    return lengths


def _run(
    target: TargetModelWrapper,
    drafter: RoleDecoupledDFlash,
    initial: torch.Tensor,
    labels: torch.Tensor,
    feature: torch.Tensor,
    hidden: tuple[torch.Tensor, ...],
    timesteps: list[int],
    *,
    seed: int = 711,
    save_tensors: bool = False,
):
    generator = torch.Generator().manual_seed(seed)
    records = parallel_draft_rollout(
        drafter,
        target.schedule,
        initial.clone(),
        feature,
        timesteps,
        labels,
        generator=generator,
        save_tensors=save_tensors,
        target_hidden_features=hidden,
        profile_internal_timing=False,
    )
    return records, generator.get_state().clone()


@pytest.mark.parametrize("noise_mode", ["shared_causal", "independent"])
def test_terminal_coarse_omission_matches_full_rerun(noise_mode: str) -> None:
    target, baseline, initial, labels, feature, hidden, timesteps = _make_case(5)
    optimized = copy.deepcopy(baseline)
    baseline.packed_state_rerun_noise_mode = noise_mode
    optimized.packed_state_rerun_noise_mode = noise_mode
    optimized.omit_unused_terminal_coarse_prediction = True
    baseline_lengths = _record_coarse_lengths(baseline)
    optimized_lengths = _record_coarse_lengths(optimized)

    reference, reference_generator_state = _run(
        target, baseline, initial, labels, feature, hidden, timesteps
    )
    actual, actual_generator_state = _run(
        target, optimized, initial, labels, feature, hidden, timesteps
    )

    assert baseline_lengths == [5]
    assert optimized_lengths == [4]
    assert torch.equal(actual_generator_state, reference_generator_state)
    assert len(actual) == len(reference) == 5
    for expected_record, actual_record in zip(reference, actual, strict=True):
        for name in (
            "transition_mean",
            "transition_variance",
            "output_latent",
        ):
            expected = getattr(expected_record, name)
            observed = getattr(actual_record, name)
            assert expected is not None and observed is not None
            torch.testing.assert_close(observed, expected, rtol=2e-5, atol=2e-5)

    metadata = actual[0].metadata
    assert metadata["omit_unused_terminal_coarse_prediction_active"] is True
    assert metadata["coarse_parallel_head_count"] == 4
    assert metadata["parallel_head_count"] == 5
    assert metadata["parallel_head_prediction_count"] == 9
    assert actual[-1].metadata["coarse_predicted_epsilon"] is None
    assert actual[-1].metadata["refresh_delta_epsilon"] is None


@pytest.mark.parametrize("verification_mode", ["sample", "block"])
def test_terminal_coarse_omission_preserves_strict_sampler(
    verification_mode: str,
) -> None:
    target, baseline, initial, labels, _feature, _hidden, _timesteps = _make_case(5)
    optimized = copy.deepcopy(baseline)
    optimized.omit_unused_terminal_coarse_prediction = True

    reference = sample_free_strict(
        target,
        baseline,
        initial.clone(),
        labels,
        draft_length=5,
        generator=torch.Generator().manual_seed(811),
        draft_strategy="parallel",
        verification_mode=verification_mode,
        profile_internal_timing=False,
    )
    actual = sample_free_strict(
        target,
        optimized,
        initial.clone(),
        labels,
        draft_length=5,
        generator=torch.Generator().manual_seed(811),
        draft_strategy="parallel",
        verification_mode=verification_mode,
        profile_internal_timing=False,
    )

    torch.testing.assert_close(actual.sample, reference.sample, rtol=2e-5, atol=2e-5)
    assert actual.statistics.target_forwards == reference.statistics.target_forwards
    assert [row.proposed_length for row in actual.statistics.rounds] == [
        row.proposed_length for row in reference.statistics.rounds
    ]
    assert [row.accepted_length for row in actual.statistics.rounds] == [
        row.accepted_length for row in reference.statistics.rounds
    ]


def test_tensor_diagnostics_keep_the_complete_coarse_prediction() -> None:
    target, drafter, initial, labels, feature, hidden, timesteps = _make_case(5)
    drafter.omit_unused_terminal_coarse_prediction = True
    coarse_lengths = _record_coarse_lengths(drafter)
    records, _ = _run(
        target,
        drafter,
        initial,
        labels,
        feature,
        hidden,
        timesteps,
        save_tensors=True,
    )

    assert coarse_lengths == [5]
    assert records[0].metadata["omit_unused_terminal_coarse_prediction_active"] is False
    assert all(record.metadata["coarse_predicted_epsilon"] is not None for record in records)


@pytest.mark.parametrize("length", [2, 3, 5, 8])
def test_terminal_coarse_omission_tracks_dynamic_length(length: int) -> None:
    target, drafter, initial, labels, feature, hidden, timesteps = _make_case(length)
    drafter.omit_unused_terminal_coarse_prediction = True
    coarse_lengths = _record_coarse_lengths(drafter)
    records, _ = _run(target, drafter, initial, labels, feature, hidden, timesteps)

    assert coarse_lengths == [length - 1]
    assert len(records) == length
    assert records[0].metadata["coarse_parallel_head_count"] == length - 1
    assert records[0].metadata["parallel_head_prediction_count"] == 2 * length - 1
    assert records[0].metadata["omit_unused_terminal_coarse_prediction_active"] is True


def test_single_step_tail_keeps_the_anchor_prediction() -> None:
    target, drafter, initial, labels, feature, hidden, timesteps = _make_case(1)
    drafter.omit_unused_terminal_coarse_prediction = True
    lengths = _record_coarse_lengths(drafter)
    records, _ = _run(target, drafter, initial, labels, feature, hidden, timesteps)
    assert lengths == [1]
    assert records[0].metadata["coarse_parallel_head_count"] == 1
    assert records[0].metadata["omit_unused_terminal_coarse_prediction_active"] is False


def test_existing_sampler_keeps_block_plus_carried_context_disabled() -> None:
    from conftest import TinyDiT

    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(4))
    target = TargetModelWrapper(TinyDiT().eval(), schedule)
    with pytest.raises(ValueError, match="requires target_context_mode='fresh'"):
        sample_free_strict(
            target,
            torch.nn.Identity(),
            torch.randn(1, 1, 2, 2),
            torch.tensor([0]),
            draft_length=1,
            target_context_mode="carry",
            verification_mode="block",
        )
