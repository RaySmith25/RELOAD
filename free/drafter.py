from __future__ import annotations

import copy

import torch

from .types import ModelPrediction


class NoiseProjection(torch.nn.Module):
    """DiT-style adaptive normalized projection to epsilon channels."""

    def __init__(self, target_final_layer: torch.nn.Module, hidden_size: int, patch_size: int, channels: int):
        super().__init__()
        self.norm_final = copy.deepcopy(target_final_layer.norm_final)
        self.adaLN_modulation = copy.deepcopy(target_final_layer.adaLN_modulation)
        self.linear = torch.nn.Linear(hidden_size, patch_size * patch_size * channels)
        target_linear = target_final_layer.linear
        rows = patch_size * patch_size * channels
        with torch.no_grad():
            self.linear.weight.copy_(target_linear.weight[:rows])
            self.linear.bias.copy_(target_linear.bias[:rows])

    def condition_feature(self, feature: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Apply the shared adaptive normalization before an output head."""
        shift, scale = self.adaLN_modulation(condition).chunk(2, dim=1)
        normalized = self.norm_final(feature)
        return normalized * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, feature: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.linear(self.condition_feature(feature, condition))


class FREEDrafter(torch.nn.Module):
    """The paper's single-block feature-autoregressive drafter.

    Confirmed components: shared frozen DiT embeddings, one FC fusion layer,
    one trainable DiT block, and an epsilon projection. The paper does not
    publish the FC operator; ``concat -> Linear`` is the conservative choice
    whose parameter count is consistent with the reported ~32M total.
    """

    def __init__(self, target: torch.nn.Module, *, initialize_from_top_block: bool = True):
        super().__init__()
        self.in_channels = int(target.in_channels)
        self.patch_size = int(target.patch_size)
        hidden_size = int(target.pos_embed.shape[-1])

        # These are shared references, not copies, and stay frozen.
        self.x_embedder = target.x_embedder
        self.t_embedder = target.t_embedder
        self.y_embedder = target.y_embedder
        self.register_buffer("pos_embed", target.pos_embed.detach().clone(), persistent=False)
        for module in (self.x_embedder, self.t_embedder, self.y_embedder):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

        self.fusion = torch.nn.Linear(2 * hidden_size, hidden_size)
        if initialize_from_top_block:
            self.block = copy.deepcopy(target.blocks[-1])
        else:
            self.block = type(target.blocks[-1])(
                hidden_size=hidden_size,
                num_heads=int(target.num_heads),
            )
        self.projection = NoiseProjection(
            target.final_layer, hidden_size, self.patch_size, self.in_channels
        )

        # ``target`` is normally frozen before the drafter is constructed.
        # ``deepcopy`` preserves ``requires_grad=False``, so explicitly restore
        # trainability for every drafter-owned component.  The three shared
        # embedding modules above intentionally remain frozen.
        for module in (self.fusion, self.block, self.projection):
            for parameter in module.parameters():
                parameter.requires_grad_(True)

        self.assert_trainable_contract()

    def assert_trainable_contract(self) -> None:
        """Fail if shared target embeddings or drafter-owned layers have the wrong flags."""
        frozen_shared = {
            name: parameter
            for module_name in ("x_embedder", "t_embedder", "y_embedder")
            for name, parameter in getattr(self, module_name).named_parameters(prefix=module_name)
        }
        trainable_owned = {
            name: parameter
            for module_name in ("fusion", "block", "projection")
            for name, parameter in getattr(self, module_name).named_parameters(prefix=module_name)
        }
        incorrectly_trainable = [name for name, parameter in frozen_shared.items() if parameter.requires_grad]
        incorrectly_frozen = [name for name, parameter in trainable_owned.items() if not parameter.requires_grad]
        if incorrectly_trainable or incorrectly_frozen:
            raise RuntimeError(
                "invalid FREE drafter trainable-parameter contract: "
                f"shared_trainable={incorrectly_trainable}, owned_frozen={incorrectly_frozen}"
            )

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, token_count, _ = tokens.shape
        side = int(token_count**0.5)
        if side * side != token_count:
            raise ValueError("FREE DiT drafter expects a square patch grid")
        p = self.patch_size
        x = tokens.reshape(batch, side, side, p, p, self.in_channels)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(batch, self.in_channels, side * p, side * p)

    def forward(
        self,
        latent: torch.Tensor,
        previous_feature: torch.Tensor,
        timestep: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        label_embedding: torch.Tensor | None = None,
    ) -> ModelPrediction:
        embedded_sample = self.x_embedder(latent) + self.pos_embed
        if embedded_sample.shape != previous_feature.shape:
            raise ValueError(
                f"embedded latent {tuple(embedded_sample.shape)} and feature "
                f"{tuple(previous_feature.shape)} must match"
            )
        time_embedding = self.t_embedder(timestep)
        if label_embedding is None:
            if labels is None:
                raise ValueError("labels or a teacher label_embedding must be provided")
            # Label dropout is performed once before the teacher's first
            # forward (FREE Appendix A). Never trigger DiT's internal random
            # dropout again inside the drafter.
            label_embedding = self.y_embedder(labels, False)
        condition = time_embedding + label_embedding
        fused = self.fusion(torch.cat([previous_feature, embedded_sample], dim=-1))
        next_feature = self.block(fused, condition)
        epsilon_tokens = self.projection(next_feature, condition)
        epsilon = self._unpatchify(epsilon_tokens)
        return ModelPrediction(epsilon=epsilon, feature=next_feature)
