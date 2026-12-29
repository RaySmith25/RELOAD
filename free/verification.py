from __future__ import annotations

from collections.abc import Sequence

import torch

from .coupling import (
    gaussian_log_density_ratio,
    generalized_gaussian_residual_sample,
    reflection_maximal_coupling,
)
from .types import DraftStepRecord, VerificationTrace


def pack_draft_inputs(
    initial_latent: torch.Tensor,
    records: Sequence[DraftStepRecord],
) -> torch.Tensor:
    """Pack the input state of every proposed transition along batch."""

    if not records:
        return initial_latent[:0]
    inputs = [initial_latent]
    inputs.extend(record.output_latent for record in records[:-1])
    return torch.cat(inputs, dim=0)


def pack_timesteps(
    records: Sequence[DraftStepRecord], batch_size: int, device: torch.device
) -> torch.Tensor:
    return torch.cat(
        [torch.full((batch_size,), record.timestep, device=device, dtype=torch.long) for record in records]
    )


def pack_conditions(labels: torch.Tensor, count: int) -> torch.Tensor:
    return torch.cat([labels] * count, dim=0)


def unpack_packed(tensor: torch.Tensor, count: int) -> list[torch.Tensor]:
    if count == 0:
        return []
    if tensor.shape[0] % count:
        raise ValueError("packed tensor batch is not divisible by record count")
    return list(tensor.chunk(count, dim=0))


def verify_draft_prefix(
    records: Sequence[DraftStepRecord],
    target_means: Sequence[torch.Tensor],
    *,
    generator: torch.Generator | None = None,
    uniforms: Sequence[torch.Tensor] | None = None,
    vectorized: bool = False,
) -> VerificationTrace:
    """Sequentially verify and commit only a valid prefix.

    On the first rejection, the reflected correction is committed and every
    later proposal is discarded, matching FREE Algorithm 1.
    """

    if len(records) != len(target_means):
        raise ValueError("records and target_means must have the same length")
    if vectorized and records:
        return _verify_draft_prefix_vectorized(
            records,
            target_means,
            generator=generator,
            uniforms=uniforms,
        )

    committed: list[torch.Tensor] = []
    log_probabilities: list[torch.Tensor] = []
    accepted_flags: list[torch.Tensor] = []
    first_rejection: int | None = None
    for index, (record, target_mean) in enumerate(zip(records, target_means, strict=True)):
        result = reflection_maximal_coupling(
            record.output_latent,
            record.transition_mean,
            target_mean,
            record.transition_variance,
            generator=generator,
            uniforms=None if uniforms is None else uniforms[index],
        )
        committed.append(result.sample)
        log_probabilities.append(result.log_acceptance_probability)
        accepted_flags.append(result.accepted)
        # Batched sampling must advance all examples together. The paper does
        # not define per-example ragged rollback, so any rejection ends prefix.
        if not bool(torch.all(result.accepted)):
            first_rejection = index
            break
    accepted_length = len(committed) if first_rejection is None else first_rejection
    return VerificationTrace(
        accepted_length=accepted_length,
        first_rejection_position=first_rejection,
        committed_states=committed,
        log_acceptance_probabilities=log_probabilities,
        accepted=accepted_flags,
    )


def _log_sub_exp(log_x: torch.Tensor, log_y: torch.Tensor) -> torch.Tensor:
    difference = torch.minimum(log_y - log_x, torch.zeros_like(log_x))
    value = log_x + torch.log1p(-torch.exp(difference))
    return torch.where(log_x > log_y, value, torch.full_like(value, -torch.inf))


def block_acceptance_probabilities(
    records: Sequence[DraftStepRecord],
    target_means: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Algorithm 6's recursive ``alpha`` and block coin probabilities.

    Both tensors have shape ``[draft_length, batch]``.  Calculations use the
    paper's log-space recursion (Eq. 12) and log-CDF differences to remain
    stable for high-dimensional diffusion latents.
    """

    if len(records) != len(target_means):
        raise ValueError("records and target_means must have the same length")
    if not records:
        empty = torch.empty((0, 0), dtype=torch.float64)
        return empty, empty
    batch_size = records[0].output_latent.shape[0]
    if any(record.output_latent.shape[0] != batch_size for record in records):
        raise ValueError("all draft records must have the same batch size")

    proposal_samples = torch.cat([record.output_latent for record in records], dim=0)
    proposal_means = torch.cat([record.transition_mean for record in records], dim=0)
    packed_target_means = torch.cat(list(target_means), dim=0)
    packed_variances = torch.cat(
        [record.transition_variance for record in records], dim=0
    )
    log_ratios, delta_norms = gaussian_log_density_ratio(
        proposal_samples,
        proposal_means,
        packed_target_means,
        packed_variances,
    )
    length = len(records)
    log_ratios = log_ratios.reshape(length, batch_size).to(torch.float64)
    delta_norms = delta_norms.reshape(length, batch_size).to(torch.float64)

    # Eq. (12) can be expressed without a Python scan.  If s_j is the
    # cumulative sum of density log-ratios, then
    # log(alpha_j) = s_j - max(0, s_1, ..., s_j).
    cumulative = torch.cumsum(log_ratios, dim=0)
    running_max = torch.cummax(
        torch.cat([torch.zeros_like(cumulative[:1]), cumulative], dim=0), dim=0
    ).values[1:]
    log_alpha = cumulative - running_max
    log_alpha = torch.minimum(log_alpha, torch.zeros_like(log_alpha))

    log_h = torch.empty_like(log_alpha)
    if length > 1:
        alpha_prefix = log_alpha[:-1]
        next_norm = delta_norms[1:]
        finite_positive = torch.isfinite(next_norm) & (next_norm > 1e-12)
        safe_norm = torch.where(finite_positive, next_norm, torch.ones_like(next_norm))
        first_argument = alpha_prefix / safe_norm + 0.5 * safe_norm
        second_argument = alpha_prefix / safe_norm - 0.5 * safe_norm
        log_v = _log_sub_exp(
            alpha_prefix + torch.special.log_ndtr(first_argument),
            torch.special.log_ndtr(second_argument),
        )
        alpha_value = torch.exp(alpha_prefix)
        log_one_minus_alpha = torch.log1p(-alpha_value)
        regular_log_h = log_v - torch.logaddexp(log_v, log_one_minus_alpha)
        # Analytic limits avoid 0/0 at identical distributions and inf/inf at
        # deterministic unequal transitions.
        zero_norm_log_h = torch.where(
            alpha_prefix == 0,
            torch.zeros_like(alpha_prefix),
            torch.full_like(alpha_prefix, -torch.inf),
        )
        infinite_norm_log_h = alpha_prefix
        prefix_log_h = torch.where(
            finite_positive, regular_log_h, zero_norm_log_h
        )
        prefix_log_h = torch.where(
            torch.isinf(next_norm), infinite_norm_log_h, prefix_log_h
        )
        log_h[:-1] = prefix_log_h
    log_h[-1] = log_alpha[-1]
    probabilities = torch.exp(log_h).clamp(0.0, 1.0)
    return log_alpha, probabilities


def verify_draft_block(
    records: Sequence[DraftStepRecord],
    target_means: Sequence[torch.Tensor],
    *,
    generator: torch.Generator | None = None,
    uniforms: Sequence[torch.Tensor] | None = None,
    residual_bound_iterations: int = 3,
    residual_bisection_iterations: int = 4,
) -> VerificationTrace:
    """Algorithm 6 block verification with Algorithms 5/7 residual sampling.

    This is a separate opt-in path.  The existing sample/reflection verifier
    is not called or modified.  Block verification currently requires batch
    size one because the sampler has no ragged per-example timestep state.
    """

    if len(records) != len(target_means):
        raise ValueError("records and target_means must have the same length")
    if not records:
        return VerificationTrace(0, None, [], [], [])
    batch_size = records[0].output_latent.shape[0]
    if batch_size != 1:
        raise ValueError(
            "block verification currently requires sampling batch_size=1"
        )
    if uniforms is not None and len(uniforms) != len(records):
        raise ValueError("uniforms and records must have the same length")

    log_alpha, probabilities = block_acceptance_probabilities(records, target_means)
    length = len(records)
    if uniforms is None:
        coin_uniforms = torch.rand(
            (length, batch_size),
            device=probabilities.device,
            dtype=probabilities.dtype,
            generator=generator,
        )
    else:
        coin_uniforms = torch.stack(
            [
                uniform.to(
                    device=probabilities.device, dtype=probabilities.dtype
                ).reshape(batch_size)
                for uniform in uniforms
            ],
            dim=0,
        )
    accepted_matrix = coin_uniforms < probabilities
    accepted_positions = torch.where(
        accepted_matrix[:, 0],
        torch.arange(length, device=probabilities.device),
        torch.full((length,), -1, device=probabilities.device),
    )
    # One synchronization selects the last accepted block coin.  All expensive
    # density/CDF work above remains vectorized on device.
    last_accepted = int(accepted_positions.amax().item())
    accepted_length = last_accepted + 1
    full_accept = accepted_length == length

    committed = [record.output_latent for record in records[:accepted_length]]
    first_rejection = None if full_accept else accepted_length
    if not full_accept:
        residual_index = accepted_length
        alpha_res = (
            torch.ones((batch_size,), device=probabilities.device, dtype=torch.float64)
            if residual_index == 0
            else torch.exp(log_alpha[residual_index - 1])
        )
        residual = generalized_gaussian_residual_sample(
            records[residual_index].transition_mean,
            target_means[residual_index],
            records[residual_index].transition_variance,
            alpha_res,
            generator=generator,
            bound_iterations=residual_bound_iterations,
            bisection_iterations=residual_bisection_iterations,
        )
        committed.append(residual)

    return VerificationTrace(
        accepted_length=accepted_length,
        first_rejection_position=first_rejection,
        committed_states=committed,
        log_acceptance_probabilities=list(torch.log(probabilities).unbind(dim=0)),
        accepted=list(accepted_matrix.unbind(dim=0)),
    )


def _verify_draft_prefix_vectorized(
    records: Sequence[DraftStepRecord],
    target_means: Sequence[torch.Tensor],
    *,
    generator: torch.Generator | None,
    uniforms: Sequence[torch.Tensor] | None,
) -> VerificationTrace:
    """Evaluate all strict couplings in one GPU launch group.

    Prefix semantics are unchanged: only samples through the first rejection
    are committed.  The optimization removes the per-position GPU-to-CPU
    boolean synchronization performed by the scalar loop.  Explicit uniforms
    make the accept/reject randomness common between scalar and vectorized
    runs.  Batched reductions may still differ at floating-point roundoff, but
    both paths implement the same strict coupling law.
    """

    proposal_samples = torch.cat([record.output_latent for record in records], dim=0)
    proposal_means = torch.cat([record.transition_mean for record in records], dim=0)
    packed_target_means = torch.cat(list(target_means), dim=0)
    packed_variances = torch.cat([record.transition_variance for record in records], dim=0)
    batch_size = records[0].output_latent.shape[0]
    if any(record.output_latent.shape[0] != batch_size for record in records):
        raise ValueError("all draft records must have the same batch size")

    packed_uniforms = None
    if uniforms is not None:
        packed_uniforms = torch.cat(
            [uniform.reshape(batch_size) for uniform in uniforms], dim=0
        )
    result = reflection_maximal_coupling(
        proposal_samples,
        proposal_means,
        packed_target_means,
        packed_variances,
        generator=generator,
        uniforms=packed_uniforms,
    )
    samples = list(result.sample.split(batch_size, dim=0))
    accepted_matrix = result.accepted.reshape(len(records), batch_size)
    accepted = list(accepted_matrix.unbind(dim=0))
    log_probabilities = list(
        result.log_acceptance_probability.split(batch_size, dim=0)
    )

    # One two-dimensional reduction replaces one kernel launch per horizon.
    position_accepted = accepted_matrix.all(dim=1)
    positions = torch.arange(
        len(records), device=position_accepted.device, dtype=torch.long
    )
    sentinel = torch.full_like(positions, len(records))
    first_rejection_value = int(
        torch.where(position_accepted, sentinel, positions).amin().item()
    )
    first_rejection = (
        None if first_rejection_value == len(records) else first_rejection_value
    )
    committed_count = (
        len(records) if first_rejection is None else first_rejection + 1
    )
    return VerificationTrace(
        accepted_length=(
            len(records) if first_rejection is None else first_rejection
        ),
        first_rejection_position=first_rejection,
        committed_states=samples[:committed_count],
        log_acceptance_probabilities=log_probabilities[:committed_count],
        accepted=accepted[:committed_count],
    )
