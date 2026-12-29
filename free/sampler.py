from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Sequence
from time import perf_counter

import torch

from .rollout import autoregressive_draft_rollout, parallel_draft_rollout
from .schedules import TransitionStatistics
from .statistics import RoundStatistics, SamplingStatistics
from .target_context_carry import CarriedTargetContext, select_carried_target_context
from .target_wrapper import TargetModelWrapper
from .types import DraftStepRecord, VerificationTrace
from .verification import (
    pack_conditions,
    pack_draft_inputs,
    pack_timesteps,
    unpack_packed,
    verify_draft_block,
    verify_draft_prefix,
)


@dataclass(frozen=True)
class SamplingResult:
    sample: torch.Tensor
    statistics: SamplingStatistics


def _sync(tensor: torch.Tensor) -> None:
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


@torch.inference_mode()
def sample_target(
    target: TargetModelWrapper,
    initial_noise: torch.Tensor,
    labels: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    guidance_scale: float = 1.0,
    null_labels: torch.Tensor | None = None,
) -> SamplingResult:
    latent = initial_noise
    statistics = SamplingStatistics()
    for round_id, timestep in enumerate(reversed(range(target.schedule.num_train_timesteps))):
        t = torch.full((latent.shape[0],), timestep, device=latent.device, dtype=torch.long)
        _sync(latent)
        start = perf_counter()
        transition, _ = target.predict_transition_statistics(
            latent,
            t,
            labels,
            guidance_scale=guidance_scale,
            null_labels=null_labels,
        )
        _sync(latent)
        target_time = perf_counter() - start
        start = perf_counter()
        latent = target.schedule.sample_transition(transition, t, generator=generator)
        _sync(latent)
        scheduler_time = perf_counter() - start
        statistics.target_forwards += 1
        statistics.rounds.append(
            RoundStatistics(
                round_id=round_id,
                current_timestep=timestep,
                proposed_length=0,
                accepted_length=0,
                first_rejection_position=None,
                target_time_s=target_time,
                scheduler_time_s=scheduler_time,
            )
        )
    return SamplingResult(latent, statistics)


@torch.inference_mode()
def sample_free_strict(
    target: TargetModelWrapper,
    drafter: torch.nn.Module | None,
    initial_noise: torch.Tensor,
    labels: torch.Tensor,
    *,
    draft_length: int,
    generator: torch.Generator | None = None,
    save_step_statistics: bool = False,
    guidance_scale: float = 1.0,
    null_labels: torch.Tensor | None = None,
    draft_strategy: str = "autoregressive",
    draft_length_policy: Callable[[int], int] | None = None,
    target_context_mode: str = "fresh",
    verification_mode: str = "sample",
    block_residual_bound_iterations: int = 3,
    block_residual_bisection_iterations: int = 4,
    vectorized_verification: bool = False,
    precompute_verification_uniforms: bool = False,
    profile_internal_timing: bool = True,
    round_observer: Callable[
        [
            int,
            int,
            Sequence[DraftStepRecord],
            Sequence[torch.Tensor],
            VerificationTrace,
            float,
        ],
        None,
    ]
    | None = None,
) -> SamplingResult:
    """End-to-end strict FREE sampler.

    ``draft_length=0`` takes the exact baseline path without consuming any
    extra random numbers, enabling seed-wise target equivalence tests.
    """

    if draft_length < 0:
        raise ValueError("draft_length must be non-negative")
    if draft_strategy not in {"autoregressive", "parallel"}:
        raise ValueError("draft_strategy must be 'autoregressive' or 'parallel'")
    if target_context_mode not in {"fresh", "carry"}:
        raise ValueError("target_context_mode must be 'fresh' or 'carry'")
    if verification_mode not in {"sample", "block"}:
        raise ValueError("verification_mode must be 'sample' or 'block'")
    if verification_mode == "block" and target_context_mode != "fresh":
        raise ValueError(
            "block verification currently requires target_context_mode='fresh'"
        )
    if draft_length and drafter is None:
        raise ValueError("drafter is required when draft_length > 0")
    if draft_length == 0:
        return sample_target(
            target,
            initial_noise,
            labels,
            generator=generator,
            guidance_scale=guidance_scale,
            null_labels=null_labels,
        )

    latent = initial_noise
    next_timestep = target.schedule.num_train_timesteps - 1
    statistics = SamplingStatistics()
    round_id = 0
    carried_context: CarriedTargetContext | None = None
    while next_timestep >= 0:
        round_start_timestep = next_timestep
        target_hidden_layers = tuple(
            getattr(drafter, "target_hidden_layers", ())
        ) or None
        use_carried_context = target_context_mode == "carry" and carried_context is not None
        if use_carried_context:
            prediction_feature = carried_context.feature
            prediction_hidden_features = carried_context.hidden_features or None
            target_time = 0.0
            scheduler_time = 0.0
        else:
            # Bootstrap carry mode (and every round in fresh mode) with the
            # existing exact Target transition.  Its child is conditioned on
            # the Target context of its parent, matching the carried relation.
            t = torch.full(
                (latent.shape[0],), next_timestep, device=latent.device, dtype=torch.long
            )
            if profile_internal_timing:
                _sync(latent)
            start = perf_counter()
            transition, prediction = target.predict_transition_statistics(
                latent,
                t,
                labels,
                guidance_scale=guidance_scale,
                null_labels=null_labels,
                capture_hidden_layers=target_hidden_layers,
            )
            if profile_internal_timing:
                _sync(latent)
            target_time = perf_counter() - start
            start = perf_counter()
            latent = target.schedule.sample_transition(transition, t, generator=generator)
            if profile_internal_timing:
                _sync(latent)
            scheduler_time = perf_counter() - start
            statistics.target_forwards += 1
            next_timestep -= 1
            prediction_feature = prediction.feature
            prediction_hidden_features = prediction.target_hidden_features
            if next_timestep < 0:
                statistics.rounds.append(
                    RoundStatistics(
                        round_id,
                        round_start_timestep,
                        0,
                        0,
                        None,
                        target_time_s=target_time,
                        scheduler_time_s=scheduler_time,
                        extra={
                            "target_context_mode": target_context_mode,
                            "used_carried_target_context": False,
                        },
                    )
                )
                break

        active_draft_length = draft_length
        if draft_length_policy is not None:
            active_draft_length = int(draft_length_policy(next_timestep))
            if active_draft_length <= 0 or active_draft_length > draft_length:
                raise ValueError(
                    "draft_length_policy must return a value in "
                    f"[1, {draft_length}], got {active_draft_length}"
                )
        draft_timesteps = list(
            range(
                next_timestep,
                max(-1, next_timestep - active_draft_length),
                -1,
            )
        )
        rollout = (
            autoregressive_draft_rollout
            if draft_strategy == "autoregressive"
            else parallel_draft_rollout
        )
        rollout_kwargs = {
            "generator": generator,
            "save_tensors": save_step_statistics,
            "profile_internal_timing": profile_internal_timing,
        }
        if draft_strategy == "parallel":
            rollout_kwargs["target_hidden_features"] = prediction_hidden_features
        records = rollout(
            drafter,
            target.schedule,
            latent,
            prediction_feature,
            draft_timesteps,
            labels,
            **rollout_kwargs,
        )
        draft_time = sum(float(record.metadata["drafter_time_s"]) for record in records)
        parallel_base_time = sum(
            float(record.metadata.get("parallel_base_time_s", 0.0))
            for record in records
        )
        coarse_rollout_time = sum(
            float(record.metadata.get("coarse_rollout_time_s", 0.0))
            for record in records
        )
        draft_scheduler_time = sum(float(record.metadata["scheduler_time_s"]) for record in records)
        parallel_backbone_forward_count = int(
            records[0].metadata.get("parallel_backbone_forward_count", 1)
        ) if records else 0
        parallel_backbone_sample_count = int(
            records[0].metadata.get("parallel_backbone_sample_count", latent.shape[0])
        ) if records else 0
        statistics.drafter_forwards += (
            len(records)
            if draft_strategy == "autoregressive"
            else parallel_backbone_forward_count
        )
        batch_size = int(latent.shape[0])
        statistics.drafter_backbone_samples += (
            batch_size * len(records)
            if draft_strategy == "autoregressive"
            else parallel_backbone_sample_count
        )
        statistics.drafter_head_predictions += (
            batch_size
            * int(
                records[0].metadata.get(
                    "parallel_head_prediction_count",
                    len(records)
                    * (
                        2
                        if records
                        and records[0].metadata.get("packed_state_rerun", False)
                        else 1
                    ),
                )
            )
            if records
            else 0
        )

        packed_latents = pack_draft_inputs(latent, records)
        packed_t = pack_timesteps(records, latent.shape[0], latent.device)
        verification_count = len(records)
        block_extra_timestep: int | None = None
        if verification_mode == "block" and records[-1].timestep > 0:
            # Algorithm 8 verifies one extra Target transition in the same
            # packed pass.  On a full block accept this gives the guaranteed
            # q-sample without adding another sequential Target forward.
            block_extra_timestep = records[-1].timestep - 1
            packed_latents = torch.cat(
                [packed_latents, records[-1].output_latent], dim=0
            )
            packed_t = torch.cat(
                [
                    packed_t,
                    torch.full(
                        (batch_size,),
                        block_extra_timestep,
                        device=latent.device,
                        dtype=torch.long,
                    ),
                ],
                dim=0,
            )
            verification_count += 1
        packed_y = pack_conditions(labels, verification_count)
        if profile_internal_timing:
            _sync(latent)
        start = perf_counter()
        packed_null_labels = None
        if null_labels is not None:
            packed_null_labels = pack_conditions(null_labels, verification_count)
        packed_transition, packed_prediction = target.predict_transition_statistics(
            packed_latents,
            packed_t,
            packed_y,
            guidance_scale=guidance_scale,
            null_labels=packed_null_labels,
            capture_hidden_layers=(
                target_hidden_layers if target_context_mode == "carry" else None
            ),
        )
        if profile_internal_timing:
            _sync(latent)
        verify_forward_time = perf_counter() - start
        statistics.target_forwards += 1
        packed_target_means = unpack_packed(
            packed_transition.mean, verification_count
        )
        target_means = packed_target_means[: len(records)]
        block_extra_transition = None
        if block_extra_timestep is not None:
            block_extra_transition = TransitionStatistics(
                mean=packed_target_means[-1],
                variance=unpack_packed(
                    packed_transition.variance, verification_count
                )[-1],
                log_variance=unpack_packed(
                    packed_transition.log_variance, verification_count
                )[-1],
            )

        start = perf_counter()
        verification_uniforms = None
        if precompute_verification_uniforms:
            work_dtype = (
                torch.float64 if latent.dtype == torch.float64 else torch.float32
            )
            packed_uniforms = torch.rand(
                len(records) * batch_size,
                device=latent.device,
                dtype=work_dtype,
                generator=generator,
            )
            verification_uniforms = list(
                packed_uniforms.split(batch_size, dim=0)
            )
        if verification_mode == "block":
            trace = verify_draft_block(
                records,
                target_means,
                generator=generator,
                uniforms=verification_uniforms,
                residual_bound_iterations=block_residual_bound_iterations,
                residual_bisection_iterations=block_residual_bisection_iterations,
            )
        else:
            # Keep the established sample/reflection fast path byte-for-byte
            # equivalent apart from this host-side mode branch.  Block mode
            # adds no kernels, synchronizations, or tensor allocations here.
            trace = verify_draft_prefix(
                records,
                target_means,
                generator=generator,
                uniforms=verification_uniforms,
                vectorized=vectorized_verification,
            )
        block_extra_advance = False
        if (
            verification_mode == "block"
            and trace.first_rejection_position is None
            and block_extra_transition is not None
            and block_extra_timestep is not None
        ):
            extra_t = torch.full(
                (batch_size,),
                block_extra_timestep,
                device=latent.device,
                dtype=torch.long,
            )
            trace.committed_states.append(
                target.schedule.sample_transition(
                    block_extra_transition, extra_t, generator=generator
                )
            )
            block_extra_advance = True
        if profile_internal_timing:
            _sync(latent)
        coupling_time = perf_counter() - start
        if round_observer is not None:
            round_observer(
                round_id,
                round_start_timestep,
                records,
                target_means,
                trace,
                verify_forward_time,
            )
        if trace.committed_states:
            latent = trace.committed_states[-1]
        advances = len(trace.committed_states)
        if target_context_mode == "carry":
            carried_context = select_carried_target_context(
                packed_prediction,
                trace,
                proposal_count=len(records),
                sample_batch_size=batch_size,
                require_hidden_features=target_hidden_layers is not None,
            )
        next_timestep -= advances
        position_stats = torch.stack(
            [
                torch.stack([accepted.float().mean() for accepted in trace.accepted]),
                torch.stack(
                    [value.float().mean() for value in trace.log_acceptance_probabilities]
                ),
            ]
        ).cpu().tolist() if trace.accepted else [[], []]
        statistics.rounds.append(
            RoundStatistics(
                round_id=round_id,
                current_timestep=round_start_timestep,
                proposed_length=len(records),
                accepted_length=trace.accepted_length,
                first_rejection_position=trace.first_rejection_position,
                target_time_s=target_time,
                draft_time_s=draft_time,
                parallel_base_time_s=parallel_base_time,
                coarse_rollout_time_s=coarse_rollout_time,
                verification_time_s=verify_forward_time,
                coupling_time_s=coupling_time,
                scheduler_time_s=scheduler_time + draft_scheduler_time,
                position_acceptance_fraction=position_stats[0],
                position_log_acceptance_mean=position_stats[1],
                extra={
                    "packed_state_rerun": bool(
                        records[0].metadata.get("packed_state_rerun", False)
                    ) if records else False,
                    "packed_state_rerun_time_s": float(
                        records[0].metadata.get("packed_state_rerun_time_s", 0.0)
                    ) if records else 0.0,
                    "packed_state_rerun_noise_mode": (
                        records[0].metadata.get("packed_state_rerun_noise_mode")
                        if records
                        else None
                    ),
                    "target_context_mode": target_context_mode,
                    "used_carried_target_context": use_carried_context,
                    "verification_mode": verification_mode,
                    "block_extra_advance": block_extra_advance,
                    "carried_source_position": (
                        carried_context.source_position
                        if target_context_mode == "carry" and carried_context is not None
                        else None
                    ),
                    # Existing rollout metadata, copied into lightweight host
                    # statistics so formal evaluators can audit the execution
                    # graph without hooks, extra CUDA work, or saved tensors.
                    "coarse_parallel_head_count": int(
                        records[0].metadata.get("coarse_parallel_head_count", 0)
                    ) if records else 0,
                    "coarse_backbone_forward_count": int(
                        records[0].metadata.get("coarse_backbone_forward_count", 0)
                    ) if records else 0,
                    "coarse_backbone_sample_count": int(
                        records[0].metadata.get("coarse_backbone_sample_count", 0)
                    ) if records else 0,
                    "coarse_output_head_count": int(
                        records[0].metadata.get("coarse_output_head_count", 0)
                    ) if records else 0,
                    "parallel_head_prediction_count": int(
                        records[0].metadata.get("parallel_head_prediction_count", 0)
                    ) if records else 0,
                    "parallel_backbone_forward_count": int(
                        records[0].metadata.get("parallel_backbone_forward_count", 0)
                    ) if records else 0,
                    "parallel_backbone_sample_count": int(
                        records[0].metadata.get("parallel_backbone_sample_count", 0)
                    ) if records else 0,
                    "packed_state_rerun_executed": bool(
                        records[0].metadata.get("packed_state_rerun_executed", False)
                    ) if records else False,
                    "packed_rerun_backbone_forward_count": int(
                        records[0].metadata.get(
                            "packed_rerun_backbone_forward_count", 0
                        )
                    ) if records else 0,
                    "packed_rerun_backbone_sample_count": int(
                        records[0].metadata.get(
                            "packed_rerun_backbone_sample_count", 0
                        )
                    ) if records else 0,
                    "packed_rerun_call_batch_sizes": list(
                        records[0].metadata.get("packed_rerun_call_batch_sizes", ())
                    ) if records else [],
                    "packed_rerun_output_head_count": int(
                        records[0].metadata.get("packed_rerun_output_head_count", 0)
                    ) if records else 0,
                    "omit_unused_terminal_coarse_prediction_requested": bool(
                        records[0].metadata.get(
                            "omit_unused_terminal_coarse_prediction_requested", False
                        )
                    ) if records else False,
                    "omit_unused_terminal_coarse_prediction_active": bool(
                        records[0].metadata.get(
                            "omit_unused_terminal_coarse_prediction_active", False
                        )
                    ) if records else False,
                },
            )
        )
        round_id += 1
    return SamplingResult(latent, statistics)
