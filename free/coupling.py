from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CouplingResult:
    """Result of one strict reflection maximal coupling step."""

    sample: torch.Tensor
    accepted: torch.Tensor
    log_acceptance_probability: torch.Tensor


def _batch_view(value: torch.Tensor, ndim: int) -> torch.Tensor:
    return value.reshape(value.shape[0], *([1] * (ndim - 1)))


def _variance_per_batch(
    variance: torch.Tensor | float,
    reference: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    batch = reference.shape[0]
    value = torch.as_tensor(variance, device=reference.device, dtype=dtype)
    if value.ndim == 0:
        return value.expand(batch)
    if value.shape[0] == batch:
        return value.reshape(batch, -1)[:, 0]
    return value.expand(batch).reshape(batch)


def gaussian_log_density_ratio(
    proposal_sample: torch.Tensor,
    proposal_mean: torch.Tensor,
    target_mean: torch.Tensor,
    variance: torch.Tensor | float,
    *,
    zero_variance_tolerance: float = 1e-12,
    mean_tolerance: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``log(q(x) / p(x))`` and ``||(mp-mq)/sigma||``.

    Unlike :func:`gaussian_log_acceptance_probability`, the density ratio is
    intentionally not clipped at zero.  Algorithm 6 of Soen et al. needs the
    unclipped value for its recursive block weight.
    """

    if not proposal_sample.is_floating_point():
        raise TypeError("Gaussian coupling inputs must be floating-point tensors")
    if (
        proposal_sample.shape != proposal_mean.shape
        or proposal_mean.shape != target_mean.shape
    ):
        raise ValueError("sample, proposal_mean and target_mean must have identical shapes")
    work_dtype = (
        torch.float64 if proposal_sample.dtype == torch.float64 else torch.float32
    )
    x = proposal_sample.to(work_dtype)
    mp = proposal_mean.to(work_dtype)
    mq = target_mean.to(work_dtype)
    var = _variance_per_batch(variance, x, dtype=work_dtype)
    if torch.any(var < 0):
        raise ValueError("variance must be non-negative")

    difference = mp - mq
    difference_norm = difference.flatten(1).norm(dim=1)
    deterministic = var <= zero_variance_tolerance
    equal_means = difference_norm <= mean_tolerance
    safe_var = torch.where(deterministic, torch.ones_like(var), var)
    midpoint = 0.5 * (mp + mq)
    reduce_dims = tuple(range(1, x.ndim))
    log_ratio = ((mq - mp) * (x - midpoint)).sum(dim=reduce_dims) / safe_var
    log_ratio = torch.where(
        deterministic & equal_means, torch.zeros_like(log_ratio), log_ratio
    )
    log_ratio = torch.where(
        deterministic & ~equal_means,
        torch.full_like(log_ratio, -torch.inf),
        log_ratio,
    )
    normalized_norm = difference_norm / safe_var.sqrt()
    normalized_norm = torch.where(
        deterministic & equal_means,
        torch.zeros_like(normalized_norm),
        normalized_norm,
    )
    normalized_norm = torch.where(
        deterministic & ~equal_means,
        torch.full_like(normalized_norm, torch.inf),
        normalized_norm,
    )
    return log_ratio, normalized_norm


def _log_sub_exp(log_x: torch.Tensor, log_y: torch.Tensor) -> torch.Tensor:
    """Stable ``log(exp(log_x) - exp(log_y))`` for ``log_x >= log_y``."""

    difference = torch.minimum(log_y - log_x, torch.zeros_like(log_x))
    value = log_x + torch.log1p(-torch.exp(difference))
    return torch.where(log_x > log_y, value, torch.full_like(value, -torch.inf))


def generalized_gaussian_residual_sample(
    proposal_mean: torch.Tensor,
    target_mean: torch.Tensor,
    variance: torch.Tensor | float,
    alpha: torch.Tensor | float,
    *,
    generator: torch.Generator | None = None,
    uniforms: torch.Tensor | None = None,
    normal: torch.Tensor | None = None,
    bound_iterations: int = 3,
    bisection_iterations: int = 4,
    zero_variance_tolerance: float = 1e-12,
    mean_tolerance: float = 1e-12,
) -> torch.Tensor:
    """Sample the generalized Gaussian residual from Algorithms 5 and 7.

    The density is proportional to ``max(0, alpha * q - p)`` for isotropic
    Gaussians with common variance.  The default 3 bound expansions and 4
    bisection steps reproduce the fixed-cost implementation described in the
    paper's experimental details.  Larger values can be selected for tighter
    numerical inversion without changing the current reflection fast path.
    """

    if proposal_mean.shape != target_mean.shape:
        raise ValueError("proposal_mean and target_mean must have identical shapes")
    if bound_iterations < 0 or bisection_iterations <= 0:
        raise ValueError("residual search iterations must be non-negative/positive")
    if not proposal_mean.is_floating_point():
        raise TypeError("Gaussian residual inputs must be floating-point tensors")

    batch = proposal_mean.shape[0]
    device = proposal_mean.device
    spatial_dtype = (
        torch.float64 if proposal_mean.dtype == torch.float64 else torch.float32
    )
    scalar_dtype = torch.float64
    mp = proposal_mean.to(spatial_dtype)
    mq = target_mean.to(spatial_dtype)
    var = _variance_per_batch(variance, mp, dtype=spatial_dtype)
    if torch.any(var < 0):
        raise ValueError("variance must be non-negative")
    alpha_tensor = torch.as_tensor(alpha, device=device, dtype=scalar_dtype)
    if alpha_tensor.ndim == 0:
        alpha_tensor = alpha_tensor.expand(batch)
    else:
        alpha_tensor = alpha_tensor.reshape(batch)
    if bool(((alpha_tensor <= 0) | (alpha_tensor > 1)).any()):
        raise ValueError("alpha must lie in (0, 1]")

    deterministic = var <= zero_variance_tolerance
    difference = mp - mq
    difference_norm = difference.flatten(1).norm(dim=1)
    sigma = var.sqrt()
    safe_sigma = torch.where(deterministic, torch.ones_like(sigma), sigma)
    delta_norm_spatial = difference_norm / safe_sigma
    degenerate = delta_norm_spatial <= mean_tolerance
    active = ~deterministic & ~degenerate
    # A residual is never requested for identical non-degenerate Gaussians in
    # exact arithmetic.  Failing loudly avoids silently breaking strictness.
    if bool((~deterministic & degenerate).any()):
        raise ValueError("generalized residual is undefined for identical Gaussians")

    delta_norm = delta_norm_spatial.to(scalar_dtype).clamp_min(mean_tolerance)
    log_alpha = alpha_tensor.log()
    upper = log_alpha / delta_norm + 0.5 * delta_norm
    lower = upper - 1.0
    if uniforms is None:
        uniforms = torch.rand(
            batch, device=device, dtype=scalar_dtype, generator=generator
        )
    else:
        uniforms = uniforms.to(device=device, dtype=scalar_dtype).reshape(batch)
    tiny = torch.finfo(scalar_dtype).eps
    uniforms = uniforms.clamp(min=tiny, max=1.0 - tiny)

    def residual_cdf(value: torch.Tensor) -> torch.Tensor:
        log_first = log_alpha + torch.special.log_ndtr(value)
        log_second = torch.special.log_ndtr(value - delta_norm)
        log_numerator = _log_sub_exp(log_first, log_second)
        log_denominator = _log_sub_exp(
            log_alpha + torch.special.log_ndtr(upper),
            torch.special.log_ndtr(upper - delta_norm),
        )
        cdf = torch.exp(log_numerator - log_denominator)
        return torch.where(value >= upper, torch.ones_like(cdf), cdf).clamp(0.0, 1.0)

    # Algorithm 7 doubles the lower interval.  The paper's JAX experiments
    # cap this at three iterations to keep residual latency deterministic.
    for _ in range(bound_iterations):
        lower = torch.where(
            residual_cdf(lower) > uniforms,
            upper - 2.0 * (upper - lower),
            lower,
        )
    midpoint = 0.5 * (lower + upper)
    for _ in range(bisection_iterations):
        midpoint = 0.5 * (lower + upper)
        below = residual_cdf(midpoint) < uniforms
        lower = torch.where(below, midpoint, lower)
        upper = torch.where(below, upper, midpoint)
    u = (0.5 * (lower + upper)).to(spatial_dtype)

    if normal is None:
        normal = torch.randn(
            proposal_mean.shape,
            device=device,
            dtype=spatial_dtype,
            generator=generator,
        )
    else:
        normal = normal.to(device=device, dtype=spatial_dtype)
        if normal.shape != proposal_mean.shape:
            raise ValueError("normal must have the same shape as proposal_mean")
    safe_norm = delta_norm_spatial.clamp_min(mean_tolerance)
    direction = difference / _batch_view(safe_norm * safe_sigma, difference.ndim)
    reduce_dims = tuple(range(1, normal.ndim))
    projection = (normal * direction).sum(dim=reduce_dims)
    perpendicular = normal - _batch_view(projection, normal.ndim) * direction
    residual = mq + _batch_view(sigma, mq.ndim) * (
        _batch_view(u, mq.ndim) * direction + perpendicular
    )
    residual = torch.where(_batch_view(deterministic, mq.ndim), mq, residual)
    residual = torch.where(_batch_view(active | deterministic, mq.ndim), residual, mq)
    return residual.to(proposal_mean.dtype)


def gaussian_log_acceptance_probability(
    proposal_sample: torch.Tensor,
    proposal_mean: torch.Tensor,
    target_mean: torch.Tensor,
    variance: torch.Tensor | float,
) -> torch.Tensor:
    """Compute log(min(1, q(x)/p(x))) for equal isotropic covariances.

    Implements FREE Eq. (8) with lambda=1 in fp32/fp64:
        log(q(x)/p(x)) = (m - m_hat)^T (x - (m+m_hat)/2) / sigma^2.
    The returned tensor has shape ``[batch]``.
    """

    if not proposal_sample.is_floating_point():
        raise TypeError("Gaussian coupling inputs must be floating-point tensors")
    if proposal_sample.shape != proposal_mean.shape or proposal_mean.shape != target_mean.shape:
        raise ValueError("sample, proposal_mean and target_mean must have identical shapes")
    work_dtype = torch.float64 if proposal_sample.dtype == torch.float64 else torch.float32
    x = proposal_sample.to(work_dtype)
    mp = proposal_mean.to(work_dtype)
    mq = target_mean.to(work_dtype)
    var = torch.as_tensor(variance, device=x.device, dtype=work_dtype)
    if var.ndim == 0:
        var = var.expand(x.shape[0])
    elif var.shape[0] != x.shape[0]:
        var = var.expand(x.shape[0], *var.shape[1:])
    while var.ndim > 1:
        var = var.flatten(1)[:, 0]
    if torch.any(var <= 0):
        raise ValueError("Gaussian coupling requires strictly positive variance")
    midpoint = 0.5 * (mp + mq)
    reduce_dims = tuple(range(1, x.ndim))
    log_ratio = ((mq - mp) * (x - midpoint)).sum(dim=reduce_dims) / var
    return torch.minimum(log_ratio, torch.zeros_like(log_ratio))


def reflection_maximal_coupling(
    proposal_sample: torch.Tensor,
    proposal_mean: torch.Tensor,
    target_mean: torch.Tensor,
    variance: torch.Tensor | float,
    *,
    generator: torch.Generator | None = None,
    uniforms: torch.Tensor | None = None,
    zero_variance_tolerance: float = 1e-12,
    mean_tolerance: float = 1e-12,
    acceptance_scale: float | torch.Tensor = 1.0,
) -> CouplingResult:
    """Strict RMC for ``N(proposal_mean, variance I)`` and target Gaussian.

    This is FREE Algorithm 2 / De Bortoli et al. Algorithm 4. Calculations
    that affect acceptance are performed outside fp16. A zero-variance DDPM
    terminal transition is handled as a coupling of point masses: equal means
    accept; unequal means reject and return the target mean.
    """

    if not proposal_sample.is_floating_point():
        raise TypeError("Gaussian coupling inputs must be floating-point tensors")
    if proposal_sample.shape != proposal_mean.shape or proposal_mean.shape != target_mean.shape:
        raise ValueError("sample, proposal_mean and target_mean must have identical shapes")
    batch = proposal_sample.shape[0]
    device = proposal_sample.device
    work_dtype = torch.float64 if proposal_sample.dtype == torch.float64 else torch.float32
    var = torch.as_tensor(variance, device=device, dtype=work_dtype)
    if var.ndim == 0:
        var_batch = var.expand(batch)
    elif var.shape[0] == batch:
        var_batch = var.reshape(batch, -1)[:, 0]
    else:
        var_batch = var.expand(batch).reshape(batch)
    if torch.any(var_batch < 0):
        raise ValueError("variance must be non-negative")

    mp = proposal_mean.to(work_dtype)
    mq = target_mean.to(work_dtype)
    x = proposal_sample.to(work_dtype)
    delta = mp - mq
    delta_norm = delta.flatten(1).norm(dim=1)
    deterministic = var_batch <= zero_variance_tolerance
    equal_means = delta_norm <= mean_tolerance

    safe_var = torch.where(deterministic, torch.ones_like(var_batch), var_batch)
    midpoint = 0.5 * (mp + mq)
    reduce_dims = tuple(range(1, x.ndim))
    log_ratio = ((mq - mp) * (x - midpoint)).sum(dim=reduce_dims) / safe_var
    scale = torch.as_tensor(acceptance_scale, device=device, dtype=work_dtype)
    if scale.ndim == 0:
        scale = scale.expand(batch)
    else:
        scale = scale.reshape(batch)
    if bool(((scale < 0) | (scale > 1)).any()):
        raise ValueError("acceptance_scale must lie in [0, 1]")
    log_accept = scale * torch.minimum(log_ratio, torch.zeros_like(log_ratio))
    log_accept = torch.where(deterministic & equal_means, torch.zeros_like(log_accept), log_accept)
    log_accept = torch.where(
        deterministic & ~equal_means,
        torch.full_like(log_accept, -torch.inf),
        log_accept,
    )

    if uniforms is None:
        uniforms = torch.rand(batch, device=device, dtype=work_dtype, generator=generator)
    else:
        uniforms = uniforms.to(device=device, dtype=work_dtype).reshape(batch)
    tiny = torch.finfo(work_dtype).tiny
    accepted = torch.log(uniforms.clamp_min(tiny)) <= log_accept

    safe_norm = delta_norm.clamp_min(mean_tolerance)
    direction = delta / _batch_view(safe_norm, delta.ndim)
    centered = x - mp
    projection = (centered * direction).sum(dim=reduce_dims)
    reflected = mq + centered - 2.0 * _batch_view(projection, centered.ndim) * direction
    reflected = torch.where(_batch_view(deterministic, x.ndim), mq, reflected)
    output = torch.where(_batch_view(accepted, x.ndim), x, reflected)
    return CouplingResult(
        sample=output.to(proposal_sample.dtype),
        accepted=accepted,
        log_acceptance_probability=log_accept,
    )


def theoretical_acceptance_probability(
    proposal_mean: torch.Tensor,
    target_mean: torch.Tensor,
    variance: torch.Tensor | float,
) -> torch.Tensor:
    """Return ``2 Phi(-||mp-mq||/(2 sigma))`` (paper Eq. 40)."""

    delta = (proposal_mean - target_mean).to(torch.float64).flatten(1).norm(dim=1)
    var = torch.as_tensor(variance, device=delta.device, dtype=torch.float64)
    if var.ndim == 0:
        var = var.expand_as(delta)
    else:
        var = var.reshape(delta.shape[0], -1)[:, 0]
    sigma = var.sqrt()
    z = -delta / (2.0 * sigma)
    return 1.0 + torch.erf(z / (2.0**0.5))
