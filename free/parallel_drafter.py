from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch

from .drafter import FREEDrafter
from .types import AttentionKV, ModelPrediction


@dataclass(frozen=True)
class ParallelModelPrediction:
    """Parallel future predictions.

    Shapes:
        epsilon: ``[B, L, C, H, W]``
        feature: ``[B, L, N, D]``
    """

    epsilon: torch.Tensor
    feature: torch.Tensor
    backbone_batch_size: int


class ParallelFREEDrafter(FREEDrafter):
    """PDD-style FREE drafter with one heavy anchor pass and cheap time heads.

    The latent and the last verified target feature are embedded once at the
    first draft timestep.  Fusion and the DiT block therefore always run with
    batch size ``B``, independent of draft length ``L``.  A factorized family
    of absolute-timestep output heads then predicts all ``L`` epsilons:

    ``W_t = W_base + U_t V``.

    ``W_base`` is the original FREE epsilon projection.  The per-timestep
    residuals are zero-initialized, so a converted autoregressive checkpoint
    initially reproduces its first-step prediction exactly.  Only the cheap
    output projection scales with ``L``; the DiT block is never folded into
    the future/batch dimension.
    """

    _PARALLEL_STATE_KEYS = frozenset(
        {"head_down.weight", "head_up.weight", "head_bias.weight"}
    )

    def __init__(
        self,
        target: torch.nn.Module,
        *,
        num_train_timesteps: int = 1000,
        head_rank: int = 16,
        initialize_from_top_block: bool = True,
    ) -> None:
        if num_train_timesteps <= 0:
            raise ValueError("num_train_timesteps must be positive")
        if head_rank <= 0:
            raise ValueError("head_rank must be positive")
        super().__init__(target, initialize_from_top_block=initialize_from_top_block)
        hidden_size = int(self.fusion.out_features)
        output_size = int(self.projection.linear.out_features)
        self.num_train_timesteps = int(num_train_timesteps)
        self.head_rank = int(head_rank)
        self.head_down = torch.nn.Linear(hidden_size, head_rank, bias=False)
        self.head_up = torch.nn.Embedding(
            self.num_train_timesteps, output_size * head_rank
        )
        self.head_bias = torch.nn.Embedding(self.num_train_timesteps, output_size)
        torch.nn.init.normal_(self.head_down.weight, std=0.02)
        torch.nn.init.zeros_(self.head_up.weight)
        torch.nn.init.zeros_(self.head_bias.weight)
        self.assert_parallel_trainable_contract()

    def assert_parallel_trainable_contract(self) -> None:
        self.assert_trainable_contract()
        incorrectly_frozen = [
            name
            for module_name in ("head_down", "head_up", "head_bias")
            for name, parameter in getattr(self, module_name).named_parameters(
                prefix=module_name
            )
            if not parameter.requires_grad
        ]
        if incorrectly_frozen:
            raise RuntimeError(
                "parallel drafter heads must be trainable: "
                f"frozen={incorrectly_frozen}"
            )

    def load_autoregressive_state_dict(
        self, state_dict: Mapping[str, torch.Tensor]
    ) -> None:
        """Load a serial FREE checkpoint while retaining zero-init time heads."""
        incompatible = self.load_state_dict(state_dict, strict=False)
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        if missing != self._PARALLEL_STATE_KEYS or unexpected:
            raise RuntimeError(
                "autoregressive checkpoint is incompatible with the PDD-style drafter: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )

    def _validate_timesteps(
        self, timesteps: torch.Tensor, batch: int
    ) -> torch.Tensor:
        if timesteps.ndim == 1:
            timesteps = timesteps.unsqueeze(0).expand(batch, -1)
        if timesteps.ndim != 2 or timesteps.shape[0] != batch:
            raise ValueError("timesteps must have shape [L] or [B,L]")
        if timesteps.shape[1] == 0:
            raise ValueError("parallel draft length must be positive")
        timesteps = timesteps.long()
        if torch.any(timesteps < 0) or torch.any(timesteps >= self.num_train_timesteps):
            raise ValueError(
                f"timesteps must be in [0, {self.num_train_timesteps - 1}]"
            )
        if timesteps.shape[1] > 1 and not torch.all(
            timesteps[:, 1:] == timesteps[:, :-1] - 1
        ):
            raise ValueError("parallel DDPM timesteps must be consecutive and descending")
        return timesteps

    def forward(
        self,
        latent: torch.Tensor,
        previous_feature: torch.Tensor,
        timestep: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        label_embedding: torch.Tensor | None = None,
        target_hidden_features: Sequence[torch.Tensor] | None = None,
    ) -> ParallelModelPrediction | ModelPrediction:
        """Use the DDP-compatible parallel path for a 2-D timestep tensor."""
        if timestep.ndim == 2:
            if labels is None:
                raise ValueError("labels are required for parallel prediction")
            return self.forward_parallel(
                latent,
                previous_feature,
                timestep,
                labels,
                label_embedding=label_embedding,
                target_hidden_features=target_hidden_features,
            )
        if target_hidden_features is not None:
            raise ValueError("target hidden features are only valid for parallel prediction")
        return super().forward(
            latent,
            previous_feature,
            timestep,
            labels,
            label_embedding=label_embedding,
        )

    def forward_parallel(
        self,
        latent: torch.Tensor,
        previous_feature: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor,
        *,
        label_embedding: torch.Tensor | None = None,
        target_hidden_features: Sequence[torch.Tensor] | None = None,
        target_context_kv: Sequence[AttentionKV] | None = None,
    ) -> ParallelModelPrediction:
        if latent.ndim != 4:
            raise ValueError(f"latent must have shape [B,C,H,W], got {tuple(latent.shape)}")
        if previous_feature.ndim != 3:
            raise ValueError(
                "previous_feature must have shape [B,N,D], "
                f"got {tuple(previous_feature.shape)}"
            )
        batch = latent.shape[0]
        if previous_feature.shape[0] != batch or labels.shape != (batch,):
            raise ValueError("latent, previous_feature, and labels must share batch size")
        timesteps = self._validate_timesteps(timesteps, batch)
        length = timesteps.shape[1]

        embedded_sample = self.x_embedder(latent) + self.pos_embed
        if embedded_sample.shape != previous_feature.shape:
            raise ValueError(
                f"embedded latent {tuple(embedded_sample.shape)} and feature "
                f"{tuple(previous_feature.shape)} must match"
            )
        anchor_timestep = timesteps[:, 0]
        time_embedding = self.t_embedder(anchor_timestep)
        if label_embedding is None:
            label_embedding = self.y_embedder(labels, False)
        anchor_condition = time_embedding + label_embedding
        backbone_input = self._prepare_backbone_input(previous_feature, embedded_sample)
        if target_context_kv is None:
            shared_feature = self._run_backbone(
                backbone_input, anchor_condition, target_hidden_features
            )
        else:
            cached_runner = getattr(self, "_run_backbone_with_context_cache", None)
            if cached_runner is None:
                raise ValueError("this parallel drafter does not support cached Target context")
            shared_feature = cached_runner(
                backbone_input, anchor_condition, target_context_kv
            )

        # Adaptive normalization and the base FREE projection are evaluated
        # once. Only the low-rank, timestep-indexed residual heads scale with L.
        head_input = self.projection.condition_feature(shared_feature, anchor_condition)
        base_tokens = self.projection.linear(head_input)
        low_rank_feature = self.head_down(head_input)
        output_size = base_tokens.shape[-1]
        selected_up = self.head_up(timesteps).reshape(
            batch, length, output_size, self.head_rank
        )
        residual_tokens = torch.einsum(
            "bnr,blor->blno", low_rank_feature, selected_up
        )
        epsilon_tokens = (
            base_tokens.unsqueeze(1)
            + residual_tokens
            + self.head_bias(timesteps).unsqueeze(2)
        )
        flat_tokens = epsilon_tokens.reshape(batch * length, *epsilon_tokens.shape[2:])
        epsilon = self._unpatchify(flat_tokens).reshape(
            batch, length, self.in_channels, latent.shape[-2], latent.shape[-1]
        )
        feature = shared_feature.unsqueeze(1).expand(-1, length, -1, -1)
        return ParallelModelPrediction(
            epsilon=epsilon,
            feature=feature,
            backbone_batch_size=batch,
        )

    def _run_backbone(
        self,
        backbone_input: torch.Tensor,
        condition: torch.Tensor,
        target_hidden_features: Sequence[torch.Tensor] | None,
    ) -> torch.Tensor:
        if target_hidden_features is not None:
            raise ValueError("plain parallel drafter does not accept target hidden features")
        return self.block(backbone_input, condition)

    def _prepare_backbone_input(
        self, previous_feature: torch.Tensor, embedded_sample: torch.Tensor
    ) -> torch.Tensor:
        return self.fusion(torch.cat([previous_feature, embedded_sample], dim=-1))
