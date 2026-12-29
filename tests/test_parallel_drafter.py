from __future__ import annotations

import torch
import pytest

from conftest import TinyDiT
from free.drafter import FREEDrafter
from free.parallel_drafter import ParallelFREEDrafter
from free.rollout import parallel_draft_rollout
from free.schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule


def make_parallel_drafter() -> ParallelFREEDrafter:
    target = TinyDiT().eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    return ParallelFREEDrafter(target, num_train_timesteps=8, head_rank=2)


def test_parallel_drafter_shape_dtype_gradient_and_single_block_call() -> None:
    drafter = make_parallel_drafter()
    latent = torch.randn(2, 1, 2, 2)
    feature = torch.randn(2, 4, 4)
    timesteps = torch.tensor([[6, 5, 4], [5, 4, 3]])
    labels = torch.tensor([0, 1])
    block_batches: list[int] = []

    def count_call(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
        block_batches.append(int(_inputs[0].shape[0]))

    handle = drafter.block.register_forward_hook(count_call)
    output = drafter.forward_parallel(latent, feature, timesteps, labels)
    handle.remove()

    assert block_batches == [2]
    assert output.backbone_batch_size == 2
    assert output.epsilon.shape == (2, 3, 1, 2, 2)
    assert output.feature.shape == (2, 3, 4, 4)
    assert output.epsilon.dtype == latent.dtype
    (output.epsilon.square().mean() + output.feature.square().mean()).backward()
    assert all(
        parameter.grad is not None
        for module_name in ("fusion", "block", "projection")
        for parameter in getattr(drafter, module_name).parameters()
    )
    assert all(
        parameter.grad is not None
        for module_name in ("head_down", "head_up", "head_bias")
        for parameter in getattr(drafter, module_name).parameters()
    )


def test_parallel_drafter_is_deterministic_and_autoregressive_checkpoint_adapts() -> None:
    target = TinyDiT().eval()
    serial = FREEDrafter(target)
    parallel = ParallelFREEDrafter(target, num_train_timesteps=8, head_rank=2)
    parallel.load_autoregressive_state_dict(serial.state_dict())
    latent = torch.randn(1, 1, 2, 2)
    feature = torch.randn(1, 4, 4)
    timesteps = torch.tensor([6, 5, 4])
    labels = torch.tensor([1])
    first = parallel.forward_parallel(latent, feature, timesteps, labels)
    second = parallel.forward_parallel(latent, feature, timesteps, labels)
    torch.testing.assert_close(first.epsilon, second.epsilon)
    torch.testing.assert_close(first.feature, second.feature)


def test_length_one_exactly_matches_serial_drafter_after_adaptation() -> None:
    target = TinyDiT().eval()
    serial = FREEDrafter(target).eval()
    parallel = ParallelFREEDrafter(
        target, num_train_timesteps=8, head_rank=2
    ).eval()
    parallel.load_autoregressive_state_dict(serial.state_dict())
    latent = torch.randn(2, 1, 2, 2)
    feature = torch.randn(2, 4, 4)
    timestep = torch.tensor([6, 5])
    labels = torch.tensor([0, 1])

    serial_output = serial(latent, feature, timestep, labels)
    parallel_output = parallel.forward_parallel(
        latent, feature, timestep.unsqueeze(1), labels
    )
    torch.testing.assert_close(parallel_output.epsilon[:, 0], serial_output.epsilon)
    torch.testing.assert_close(parallel_output.feature[:, 0], serial_output.feature)


def test_absolute_timestep_heads_are_independent() -> None:
    drafter = make_parallel_drafter().eval()
    latent = torch.randn(1, 1, 2, 2)
    feature = torch.randn(1, 4, 4)
    labels = torch.tensor([1])
    with torch.no_grad():
        drafter.head_bias.weight[5].fill_(0.25)
    output = drafter.forward_parallel(
        latent, feature, torch.tensor([6, 5, 4]), labels
    )
    assert not torch.allclose(output.epsilon[:, 0], output.epsilon[:, 1])
    assert not torch.allclose(output.epsilon[:, 1], output.epsilon[:, 2])
    torch.testing.assert_close(output.epsilon[:, 0], output.epsilon[:, 2])


def test_parallel_timesteps_must_be_consecutive() -> None:
    drafter = make_parallel_drafter()
    latent = torch.randn(1, 1, 2, 2)
    feature = torch.randn(1, 4, 4)
    labels = torch.tensor([1])
    with pytest.raises(ValueError, match="consecutive"):
        drafter.forward_parallel(latent, feature, torch.tensor([6, 4]), labels)


def test_parallel_rollout_matches_manual_scheduler_construction() -> None:
    drafter = make_parallel_drafter().eval()
    schedule = FixedPosteriorDDPMSchedule(linear_beta_schedule(8))
    latent = torch.randn(1, 1, 2, 2)
    feature = torch.randn(1, 4, 4)
    timesteps = [6, 5, 4]
    labels = torch.tensor([1])
    generator = torch.Generator().manual_seed(123)
    records = parallel_draft_rollout(
        drafter,
        schedule,
        latent,
        feature,
        timesteps,
        labels,
        generator=generator,
        save_tensors=True,
    )

    prediction = drafter.forward_parallel(latent, feature, torch.tensor(timesteps), labels)
    manual_generator = torch.Generator().manual_seed(123)
    manual_latent = latent
    for index, timestep in enumerate(timesteps):
        t = torch.tensor([timestep])
        stats = schedule.transition_statistics(manual_latent, prediction.epsilon[:, index], t)
        manual_latent = schedule.sample_transition(stats, t, generator=manual_generator)
        torch.testing.assert_close(records[index].transition_mean, stats.mean)
        torch.testing.assert_close(records[index].output_latent, manual_latent)
    assert sum(float(record.metadata["drafter_time_s"]) > 0 for record in records) == 1
