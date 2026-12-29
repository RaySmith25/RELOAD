"""Regression checks for the packed ablation and causal inputs in the paper."""
from __future__ import annotations

import pytest
import torch

from free.distributed_target import balanced_local_slice
from free.packed_free_refiner import PackedFREERefinerDFlash
from test_coarse_parent_only import _make_case, _run


@pytest.mark.parametrize("length", [1, 4, 8])
@torch.inference_mode()
def test_packed_free_matches_one_local_call_per_source(length: int) -> None:
    target, role, initial, labels, feature, hidden, timesteps = _make_case(length)
    packed = PackedFREERefinerDFlash(role.base_drafter, target.target).eval()
    packed.omit_unused_terminal_coarse_prediction = True
    records, _ = _run(
        target, packed, initial, labels, feature, hidden, timesteps, save_tensors=True
    )
    assert len(records) == length
    assert records[0].metadata["packed_rerun_call_batch_sizes"] == (length,)
    for timestep, record in zip(timesteps, records):
        expected = packed.reencoder_drafter.free_drafter(
            record.metadata["coarse_input_latent"],
            feature,
            torch.full_like(labels, timestep),
            labels,
        )
        torch.testing.assert_close(record.predicted_epsilon, expected.epsilon)


@pytest.mark.parametrize("index", [0, 2, 3])
@torch.inference_mode()
def test_current_noise_cannot_change_its_own_drift(
    index: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, role, initial, labels, feature, hidden, timesteps = _make_case(4)
    role.packed_state_rerun_noise_mode = "shared_causal"
    role.omit_unused_terminal_coarse_prediction = True
    args = target, role, initial, labels, feature, hidden, timesteps
    original, _ = _run(*args, save_tensors=True)
    draw = torch.randn
    calls = 0

    def perturb(*args, **kwargs):
        nonlocal calls
        noise = draw(*args, **kwargs)
        calls += 1
        return noise + 1 if calls == index + 1 else noise

    monkeypatch.setattr(torch, "randn", perturb)
    changed, _ = _run(*args, save_tensors=True)
    assert calls == len(timesteps)
    for k in range(index + 1):
        assert torch.equal(
            original[k].metadata["coarse_input_latent"],
            changed[k].metadata["coarse_input_latent"],
        )
        assert torch.equal(original[k].predicted_epsilon, changed[k].predicted_epsilon)
    assert not torch.equal(original[index].output_latent, changed[index].output_latent)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_verification_partitions_every_proposal_once(world_size: int) -> None:
    for count in range(9):
        slices = [balanced_local_slice(count, world_size, r) for r in range(world_size)]
        assert [i for start, end in slices for i in range(start, end)] == list(range(count))
        sizes = [end - start for start, end in slices]
        assert max(sizes) - min(sizes) <= 1
