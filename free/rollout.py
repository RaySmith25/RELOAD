from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter

import torch

from .schedules import FixedPosteriorDDPMSchedule
from .types import DraftStepRecord


@torch.inference_mode()
def autoregressive_draft_rollout(
    drafter: torch.nn.Module,
    schedule: FixedPosteriorDDPMSchedule,
    initial_latent: torch.Tensor,
    initial_feature: torch.Tensor,
    timesteps: Sequence[int],
    labels: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    save_tensors: bool = False,
    profile_internal_timing: bool = True,
) -> list[DraftStepRecord]:
    """Serial feature-level rollout; no parallel/block drafter is used."""

    latent = initial_latent
    feature = initial_feature
    records: list[DraftStepRecord] = []
    for step_index, timestep in enumerate(timesteps):
        t = torch.full((latent.shape[0],), timestep, device=latent.device, dtype=torch.long)
        if profile_internal_timing and latent.is_cuda:
            torch.cuda.synchronize(latent.device)
        start = perf_counter()
        prediction = drafter(latent, feature, t, labels)
        if profile_internal_timing and latent.is_cuda:
            torch.cuda.synchronize(latent.device)
        drafter_time = perf_counter() - start
        start = perf_counter()
        stats = schedule.transition_statistics(latent, prediction.epsilon, t)
        output = schedule.sample_transition(stats, t, generator=generator)
        if profile_internal_timing and latent.is_cuda:
            torch.cuda.synchronize(latent.device)
        scheduler_time = perf_counter() - start
        records.append(
            DraftStepRecord(
                step_index=step_index,
                timestep=timestep,
                input_latent=latent.detach().clone() if save_tensors else None,
                input_feature=feature.detach().clone() if save_tensors else None,
                predicted_feature=prediction.feature.detach().clone() if save_tensors else None,
                predicted_epsilon=prediction.epsilon.detach().clone() if save_tensors else None,
                transition_mean=stats.mean,
                transition_variance=stats.variance,
                output_latent=output,
                metadata={"drafter_time_s": drafter_time, "scheduler_time_s": scheduler_time},
            )
        )
        latent = output
        feature = prediction.feature
    return records


@torch.inference_mode()
def parallel_draft_rollout(
    drafter: torch.nn.Module,
    schedule: FixedPosteriorDDPMSchedule,
    initial_latent: torch.Tensor,
    initial_feature: torch.Tensor,
    timesteps: Sequence[int],
    labels: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    save_tensors: bool = False,
    target_hidden_features: tuple[torch.Tensor, ...] | None = None,
    profile_internal_timing: bool = True,
) -> list[DraftStepRecord]:
    """Draft a coarse trajectory, optionally re-encode sources, then rebuild proposals."""
    if not timesteps:
        return []
    forward_parallel = getattr(drafter, "forward_parallel", None)
    if forward_parallel is None:
        raise TypeError("parallel rollout requires a drafter with forward_parallel()")
    timestep_tensor = torch.tensor(timesteps, device=initial_latent.device, dtype=torch.long)
    if profile_internal_timing and initial_latent.is_cuda:
        torch.cuda.synchronize(initial_latent.device)
    start = perf_counter()
    packed_state_rerun = bool(getattr(drafter, "packed_state_rerun", False))
    # Source k uses only the first k-1 coarse transitions. Retain the
    # terminal prediction for one-pass sampling and tensor diagnostics.
    omit_terminal_coarse_requested = bool(
        getattr(drafter, "omit_unused_terminal_coarse_prediction", False)
    )
    omit_terminal_coarse_active = (
        omit_terminal_coarse_requested and packed_state_rerun
        and len(timesteps) >= 2 and not save_tensors
    )
    coarse_prediction_timesteps = (
        timestep_tensor[:-1] if omit_terminal_coarse_active else timestep_tensor
    )
    prediction = forward_parallel(
        initial_latent,
        initial_feature,
        coarse_prediction_timesteps,
        labels,
        target_hidden_features=target_hidden_features,
    )
    if profile_internal_timing and initial_latent.is_cuda:
        torch.cuda.synchronize(initial_latent.device)
    parallel_base_time = perf_counter() - start
    drafter_time = parallel_base_time
    coarse_prediction = prediction
    proposal_noises: list[torch.Tensor] | None = None
    coarse_latents: torch.Tensor | None = None
    rebuilt_proposal_inputs: torch.Tensor | None = None
    packed_state_rerun_time = 0.0
    selected_count = 0
    packed_rerun_backbone_forward_count = 0
    packed_rerun_call_batch_sizes: list[int] = []

    if packed_state_rerun:
        base_drafter = getattr(drafter, "base_drafter", None)
        if base_drafter is None:
            raise TypeError("packed re-encoding requires a coarse drafter")
        # Draw in step order, preserving both archived noise protocols.
        auxiliary_noises = torch.stack(
            [
                torch.randn(
                    initial_latent.shape,
                    device=initial_latent.device,
                    dtype=initial_latent.dtype,
                    generator=generator,
                )
                for _ in timesteps
            ],
            dim=1,
        )
        rerun_noise_mode = str(
            getattr(drafter, "packed_state_rerun_noise_mode", "independent")
        )
        if rerun_noise_mode == "independent":
            proposal_noises = [
                torch.randn(
                    initial_latent.shape,
                    device=initial_latent.device,
                    dtype=initial_latent.dtype,
                    generator=generator,
                )
                for _ in timesteps
            ]
        elif rerun_noise_mode == "shared_causal":
            # Position k receives the source state x_{k-1}, which contains
            # only innovations z_{<k}.  Reusing this stack for the final chain
            # therefore does not expose the current innovation z_k to drift k.
            proposal_noises = [auxiliary_noises[:, index] for index in range(len(timesteps))]
        else:
            raise ValueError(
                "packed_state_rerun_noise_mode must be independent or shared_causal"
            )
        if profile_internal_timing and initial_latent.is_cuda:
            torch.cuda.synchronize(initial_latent.device)
        start = perf_counter()
        if omit_terminal_coarse_active:
            coarse_latents = schedule.affine_prefix_inputs(
                initial_latent,
                coarse_prediction.epsilon,
                coarse_prediction_timesteps,
                auxiliary_noises[:, :-1],
                include_endpoint=True,
            )
        else:
            coarse_latents = schedule.affine_prefix_inputs(
                initial_latent,
                coarse_prediction.epsilon,
                timestep_tensor,
                auxiliary_noises,
            )
        batch_size, selected_count = coarse_latents.shape[:2]
        selected_indices = list(range(selected_count))
        selected_states = coarse_latents[:, selected_indices]
        flat_states = selected_states.reshape(
            batch_size * selected_count, *coarse_latents.shape[2:]
        )
        selected_timesteps = timestep_tensor[selected_indices]
        flat_timesteps = selected_timesteps.unsqueeze(0).expand(batch_size, -1).reshape(
            batch_size * selected_count, 1
        )
        flat_labels = labels.unsqueeze(1).expand(-1, selected_count).reshape(-1)
        if batch_size == 1:
            flat_feature = initial_feature.expand(selected_count, -1, -1)
        else:
            flat_feature = initial_feature.unsqueeze(1).expand(
                -1, selected_count, -1, -1
            ).reshape(batch_size * selected_count, *initial_feature.shape[1:])
        if target_hidden_features is None:
            raise ValueError("packed state rerun requires anchor Target hidden features")
        rerun_drafter = getattr(drafter, "reencoder_drafter", base_drafter)
        # Cache the shared Target context once per branch. Batch items do
        # not attend to the other source positions.
        context_builder = getattr(rerun_drafter, "build_context_cache", None)
        target_context_kv = (
            context_builder(target_hidden_features)
            if context_builder is not None
            else None
        )
        flat_hidden = None if target_context_kv is not None else tuple(
            value.unsqueeze(1).expand(-1, selected_count, -1, -1).reshape(
                batch_size * selected_count, *value.shape[1:]
            )
            for value in target_hidden_features
        )
        # The packed FREE control has no DiT context cache argument.
        context_options = {} if target_context_kv is None else {
            "target_context_kv": target_context_kv
        }
        packed_rerun_call_batch_sizes.append(int(flat_states.shape[0]))
        rerun_prediction = rerun_drafter.forward_parallel(
            flat_states,
            flat_feature,
            flat_timesteps,
            flat_labels,
            target_hidden_features=flat_hidden,
            **context_options,
        )
        packed_rerun_backbone_forward_count = 1
        rerun_epsilon = rerun_prediction.epsilon[:, 0].reshape(
            batch_size, selected_count, *coarse_latents.shape[2:]
        )
        rerun_feature = rerun_prediction.feature[:, 0].reshape(
            batch_size, selected_count, *rerun_prediction.feature.shape[2:]
        )
        prediction = type(rerun_prediction)(
            epsilon=rerun_epsilon,
            feature=rerun_feature,
            backbone_batch_size=batch_size * selected_count,
        )
        if profile_internal_timing and initial_latent.is_cuda:
            torch.cuda.synchronize(initial_latent.device)
        packed_state_rerun_time = perf_counter() - start
        drafter_time += packed_state_rerun_time

    if packed_state_rerun:
        assert proposal_noises is not None
        rebuilt_proposal_inputs = schedule.affine_prefix_inputs(
            initial_latent,
            prediction.epsilon,
            timestep_tensor,
            torch.stack(proposal_noises, dim=1),
        )

    latent = initial_latent
    packed_scheduler_statistics = None
    packed_scheduler_outputs = None
    vectorized_packed_scheduler = (
        bool(getattr(drafter, "vectorized_packed_scheduler", False))
        and
        rebuilt_proposal_inputs is not None
        and proposal_noises is not None
        and not bool(getattr(drafter, "check_packed_state_rerun_chain", False))
    )
    packed_scheduler_time = 0.0
    if vectorized_packed_scheduler:
        batch_size, length = rebuilt_proposal_inputs.shape[:2]
        flat_inputs = rebuilt_proposal_inputs.reshape(
            batch_size * length, *rebuilt_proposal_inputs.shape[2:]
        )
        flat_epsilon = prediction.epsilon.reshape(
            batch_size * length, *prediction.epsilon.shape[2:]
        )
        flat_t = timestep_tensor.unsqueeze(0).expand(batch_size, -1).reshape(-1)
        flat_noise = torch.stack(proposal_noises, dim=1).reshape_as(flat_inputs)
        start = perf_counter()
        packed_scheduler_statistics = schedule.transition_statistics(
            flat_inputs, flat_epsilon, flat_t
        )
        packed_scheduler_outputs = schedule.sample_transition(
            packed_scheduler_statistics, flat_t, noise=flat_noise
        )
        if profile_internal_timing and initial_latent.is_cuda:
            torch.cuda.synchronize(initial_latent.device)
        packed_scheduler_time = perf_counter() - start
    records: list[DraftStepRecord] = []
    for step_index, timestep in enumerate(timesteps):
        if rebuilt_proposal_inputs is not None and bool(
            getattr(drafter, "check_packed_state_rerun_chain", False)
        ):
            expected_input = rebuilt_proposal_inputs[:, step_index]
            if not torch.allclose(latent, expected_input, rtol=2e-5, atol=2e-5):
                maximum = float((latent - expected_input).abs().max().item())
                raise RuntimeError(
                    "packed state rerun proposal chain is inconsistent at "
                    f"position {step_index}: max_abs_error={maximum}"
                )
        t = torch.full((latent.shape[0],), timestep, device=latent.device, dtype=torch.long)
        epsilon = prediction.epsilon[:, step_index]
        feature = prediction.feature[:, step_index]
        if packed_scheduler_statistics is not None:
            flat_slice = slice(
                step_index, batch_size * len(timesteps), len(timesteps)
            )
            stats = type(packed_scheduler_statistics)(
                mean=packed_scheduler_statistics.mean[flat_slice],
                variance=packed_scheduler_statistics.variance[flat_slice],
                log_variance=packed_scheduler_statistics.log_variance[flat_slice],
            )
            output = packed_scheduler_outputs[flat_slice]
            scheduler_time = packed_scheduler_time if step_index == 0 else 0.0
        else:
            start = perf_counter()
            stats = schedule.transition_statistics(latent, epsilon, t)
            output = schedule.sample_transition(
                stats,
                t,
                generator=None if proposal_noises is not None else generator,
                noise=None if proposal_noises is None else proposal_noises[step_index],
            )
            if profile_internal_timing and latent.is_cuda:
                torch.cuda.synchronize(latent.device)
            scheduler_time = perf_counter() - start
        records.append(
            DraftStepRecord(
                step_index=step_index,
                timestep=timestep,
                input_latent=latent.detach().clone() if save_tensors else None,
                input_feature=initial_feature.detach().clone() if save_tensors else None,
                predicted_feature=feature.detach().clone() if save_tensors else None,
                predicted_epsilon=epsilon.detach().clone() if save_tensors else None,
                transition_mean=stats.mean,
                transition_variance=stats.variance,
                output_latent=output,
                metadata={
                    "drafter_time_s": drafter_time if step_index == 0 else 0.0,
                    "scheduler_time_s": scheduler_time,
                    "parallel_position": step_index,
                    "backbone_batch_size": prediction.backbone_batch_size,
                    "parallel_head_count": len(timesteps),
                    "coarse_parallel_head_count": int(coarse_prediction.epsilon.shape[1]),
                    "coarse_backbone_forward_count": 1,
                    "coarse_backbone_sample_count": int(coarse_prediction.backbone_batch_size),
                    "coarse_output_head_count": int(coarse_prediction.epsilon.shape[1]),
                    "parallel_head_prediction_count": int(coarse_prediction.epsilon.shape[1]) + selected_count,
                    "omit_unused_terminal_coarse_prediction_requested": (
                        omit_terminal_coarse_requested
                    ),
                    "omit_unused_terminal_coarse_prediction_active": (
                        omit_terminal_coarse_active
                    ),
                    "parallel_backbone_forward_count": 1 + packed_rerun_backbone_forward_count,
                    "parallel_backbone_sample_count": int(initial_latent.shape[0]) * (1 + selected_count),
                    "packed_state_rerun": packed_state_rerun,
                    "packed_state_rerun_executed": (
                        packed_state_rerun and selected_count > 0
                    ),
                    "packed_rerun_backbone_forward_count": int(
                        packed_rerun_backbone_forward_count
                    ),
                    "packed_rerun_backbone_sample_count": int(
                        rerun_prediction.backbone_batch_size
                        if packed_state_rerun
                        else 0
                    ),
                    "packed_rerun_call_batch_sizes": tuple(
                        packed_rerun_call_batch_sizes
                    ),
                    "packed_rerun_output_head_count": int(
                        selected_count if packed_state_rerun else 0
                    ),
                    "packed_state_rerun_time_s": (
                        packed_state_rerun_time if step_index == 0 else 0.0
                    ),
                    "packed_state_rerun_auxiliary_noise_independent": (
                        packed_state_rerun
                        and str(getattr(drafter, "packed_state_rerun_noise_mode", "independent"))
                        == "independent"
                    ),
                    "packed_state_rerun_noise_mode": (
                        str(getattr(drafter, "packed_state_rerun_noise_mode", "independent"))
                        if packed_state_rerun
                        else None
                    ),
                    "coarse_predicted_epsilon": (
                        coarse_prediction.epsilon[:, step_index].detach().clone()
                        if save_tensors
                        and step_index < coarse_prediction.epsilon.shape[1]
                        else None
                    ),
                    "refresh_delta_epsilon": (
                        (
                            prediction.epsilon[:, step_index]
                            - coarse_prediction.epsilon[:, step_index]
                        ).detach().clone()
                        if save_tensors
                        and step_index < coarse_prediction.epsilon.shape[1]
                        else None
                    ),
                    "coarse_input_latent": (
                        coarse_latents[:, step_index].detach().clone()
                        if save_tensors and coarse_latents is not None
                        else None
                    ),
                    "parallel_base_time_s": (
                        parallel_base_time if step_index == 0 else 0.0
                    ),
                },
            )
        )
        latent = output
    return records
