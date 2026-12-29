from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TransitionStatistics:
    mean: torch.Tensor
    variance: torch.Tensor
    log_variance: torch.Tensor


def linear_beta_schedule(
    num_train_timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=dtype)


class FixedPosteriorDDPMSchedule:
    """Stateless DDPM schedule with FREE's fixed posterior variance.

    The transition mean follows FREE supplementary Eq. (29), and
    ``variance[t] = beta_tilde_t``. No learned variance is consumed.
    """

    def __init__(self, betas: torch.Tensor):
        betas = torch.as_tensor(betas, dtype=torch.float64)
        if betas.ndim != 1 or torch.any(betas <= 0) or torch.any(betas >= 1):
            raise ValueError("betas must be a 1-D tensor with values in (0, 1)")
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        previous = torch.cat([torch.ones(1, dtype=betas.dtype), self.alphas_cumprod[:-1]])
        self.posterior_variance = betas * (1.0 - previous) / (1.0 - self.alphas_cumprod)

    @property
    def num_train_timesteps(self) -> int:
        return int(self.betas.numel())

    @staticmethod
    def _extract(values: torch.Tensor, timesteps: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        out = values.to(device=sample.device)[timesteps.long()].to(dtype=sample.dtype)
        return out.reshape(out.shape[0], *([1] * (sample.ndim - 1)))

    def q_sample(
        self,
        clean_sample: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        alpha_bar = self._extract(self.alphas_cumprod, timesteps, clean_sample)
        return alpha_bar.sqrt() * clean_sample + (1.0 - alpha_bar).sqrt() * noise

    def transition_statistics(
        self,
        sample: torch.Tensor,
        epsilon: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> TransitionStatistics:
        alpha = self._extract(self.alphas, timesteps, sample)
        beta = self._extract(self.betas, timesteps, sample)
        alpha_bar = self._extract(self.alphas_cumprod, timesteps, sample)
        variance = self._extract(self.posterior_variance, timesteps, sample)
        mean = (sample - beta / (1.0 - alpha_bar).sqrt() * epsilon) / alpha.sqrt()
        log_variance = torch.log(variance.clamp_min(torch.finfo(variance.dtype).tiny))
        return TransitionStatistics(mean=mean, variance=variance, log_variance=log_variance)

    def sample_transition(
        self,
        statistics: TransitionStatistics,
        timesteps: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn(
                statistics.mean.shape,
                device=statistics.mean.device,
                dtype=statistics.mean.dtype,
                generator=generator,
            )
        nonzero = (timesteps != 0).to(statistics.mean.dtype)
        nonzero = nonzero.reshape(nonzero.shape[0], *([1] * (statistics.mean.ndim - 1)))
        return statistics.mean + nonzero * statistics.variance.sqrt() * noise

    def affine_prefix_inputs(
        self,
        initial_sample: torch.Tensor,
        epsilon: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor,
        *,
        include_endpoint: bool = False,
    ) -> torch.Tensor:
        """Vectorize a fixed-epsilon DDPM rollout into all transition inputs.

        For fixed parallel epsilon predictions and noises, each DDPM update is
        affine: ``x[i+1] = a[i] * x[i] + u[i]``.  Prefix products and sums
        therefore recover every input ``x[0:L]`` without launching a Python
        scheduler loop.  By default, the returned shape is
        ``[B,L,C,H,W]`` and position zero is exactly ``initial_sample``.
        With ``include_endpoint=True``, the final state after transition
        ``L`` is retained and the returned shape is ``[B,L+1,C,H,W]``.
        """

        if epsilon.ndim != initial_sample.ndim + 1:
            raise ValueError("epsilon must have shape [B,L,...sample_shape]")
        if noise.shape != epsilon.shape:
            raise ValueError("noise must have the same shape as epsilon")
        batch, length = epsilon.shape[:2]
        if initial_sample.shape[0] != batch or epsilon.shape[2:] != initial_sample.shape[1:]:
            raise ValueError("initial_sample and epsilon shapes are incompatible")
        if length == 0:
            return initial_sample.unsqueeze(1) if include_endpoint else epsilon
        if timesteps.ndim == 1:
            timesteps = timesteps.unsqueeze(0).expand(batch, -1)
        if timesteps.shape != (batch, length):
            raise ValueError("timesteps must have shape [L] or [B,L]")
        if torch.any(timesteps < 0) or torch.any(timesteps >= self.num_train_timesteps):
            raise ValueError("prefix rollout timestep is out of range")

        coefficient_shape = (batch, length) + (1,) * (initial_sample.ndim - 1)
        indices = timesteps.long()

        def coefficients(values: torch.Tensor) -> torch.Tensor:
            selected = values.to(device=initial_sample.device)[indices]
            return selected.to(dtype=initial_sample.dtype).reshape(coefficient_shape)

        alpha = coefficients(self.alphas)
        beta = coefficients(self.betas)
        alpha_bar = coefficients(self.alphas_cumprod)
        variance = coefficients(self.posterior_variance)
        scale = alpha.rsqrt()
        epsilon_scale = -beta * scale / (1.0 - alpha_bar).sqrt()
        nonzero = (timesteps != 0).to(dtype=initial_sample.dtype).reshape(
            coefficient_shape
        )
        innovation = epsilon_scale * epsilon + nonzero * variance.sqrt() * noise

        prefix_scale = torch.cumprod(scale, dim=1)
        normalized_innovation = innovation / prefix_scale
        states_after = prefix_scale * (
            initial_sample.unsqueeze(1)
            + torch.cumsum(normalized_innovation, dim=1)
        )
        tail = states_after if include_endpoint else states_after[:, :-1]
        return torch.cat([initial_sample.unsqueeze(1), tail], dim=1)
