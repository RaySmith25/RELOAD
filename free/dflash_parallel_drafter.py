from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as functional

from .parallel_drafter import ParallelFREEDrafter
from .types import AttentionKV


class RMSNorm(torch.nn.Module):
    """DFlash-style RMSNorm for the fused target context feature."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        variance = value.float().square().mean(dim=-1, keepdim=True)
        normalized = value.float() * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight.float()).to(dtype=value.dtype)


class DFlashInjectedDiTBlock(torch.nn.Module):
    """DiT block implementing DFlash's context-only K/V injection."""

    def __init__(self, block: torch.nn.Module, layer_index: int) -> None:
        super().__init__()
        self.layer_index = int(layer_index)
        for name in ("norm1", "attn", "norm2", "mlp", "adaLN_modulation"):
            if not hasattr(block, name):
                raise TypeError(f"draft DiT block does not expose {name}")
            setattr(self, name, getattr(block, name))

    @staticmethod
    def _modulate(
        value: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return value * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def build_context_kv(self, target_context: torch.Tensor) -> AttentionKV:
        """Project fused Target hidden through this draft layer's K/V only."""
        attention = self.attn
        weight = attention.qkv.weight.reshape(3, attention.attn_dim, -1)
        bias = attention.qkv.bias
        key_bias = None if bias is None else bias.reshape(3, attention.attn_dim)[1]
        value_bias = None if bias is None else bias.reshape(3, attention.attn_dim)[2]
        key = functional.linear(target_context, weight[1], key_bias)
        value = functional.linear(target_context, weight[2], value_bias)
        batch, count, _ = key.shape
        key = key.reshape(
            batch, count, attention.num_heads, attention.head_dim
        ).permute(0, 2, 1, 3)
        value = value.reshape(
            batch, count, attention.num_heads, attention.head_dim
        ).permute(0, 2, 1, 3)
        return AttentionKV(
            layer_index=self.layer_index,
            key=attention.k_norm(key),
            value=value,
        )

    def _attention(
        self, draft_tokens: torch.Tensor, context_kv: AttentionKV
    ) -> torch.Tensor:
        attention = self.attn
        batch, token_count, _ = draft_tokens.shape
        qkv = attention.qkv(draft_tokens).reshape(
            batch,
            token_count,
            3,
            attention.num_heads,
            attention.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, draft_key, draft_value = qkv.unbind(0)
        query = attention.q_norm(query)
        draft_key = attention.k_norm(draft_key)
        if context_kv.layer_index != self.layer_index:
            raise ValueError("DFlash context KV layer order mismatch")
        if context_kv.key.shape[:2] != (batch, attention.num_heads):
            raise ValueError("DFlash context KV batch/head mismatch")
        key = torch.cat([context_kv.key, draft_key], dim=2)
        value = torch.cat([context_kv.value, draft_value], dim=2)

        if bool(getattr(attention, "fused_attn", False)):
            output = functional.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=attention.attn_drop.p if self.training else 0.0,
            )
        else:
            weights = (query * attention.scale) @ key.transpose(-2, -1)
            weights = attention.attn_drop(weights.softmax(dim=-1))
            output = weights @ value
        output = output.transpose(1, 2).reshape(
            batch, token_count, attention.attn_dim
        )
        output = attention.norm(output)
        gate = getattr(attention, "gate", None)
        if gate is not None:
            output = output * gate(draft_tokens).sigmoid()
        return attention.proj_drop(attention.proj(output))

    def forward(
        self,
        draft_tokens: torch.Tensor,
        condition: torch.Tensor,
        context_kv: AttentionKV,
    ) -> torch.Tensor:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(condition).chunk(6, dim=1)
        attention_input = self._modulate(
            self.norm1(draft_tokens), shift_msa, scale_msa
        )
        draft_tokens = draft_tokens + gate_msa.unsqueeze(1) * self._attention(
            attention_input, context_kv
        )
        mlp_input = self._modulate(
            self.norm2(draft_tokens), shift_mlp, scale_mlp
        )
        return draft_tokens + gate_mlp.unsqueeze(1) * self.mlp(mlp_input)


class DFlashParallelFREEDrafter(ParallelFREEDrafter):
    """One-block diffusion drafter with DFlash target conditioning.

    Five uniformly spaced Target hidden states are concatenated and projected
    once into a shared context. The single draft block builds its own K/V cache
    from that context; Target context never produces draft queries and never
    passes through draft output projection or FFN.
    """

    def __init__(
        self,
        target: torch.nn.Module,
        *,
        target_hidden_layers: Sequence[int],
        draft_depth: int = 1,
        num_train_timesteps: int = 1000,
        head_rank: int = 16,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        layers = tuple(int(index) for index in target_hidden_layers)
        target_blocks = getattr(target, "blocks", None)
        if target_blocks is None:
            raise ValueError("target must expose transformer blocks")
        if len(layers) != 5:
            raise ValueError("DFlash requires exactly five target hidden layers")
        if len(set(layers)) != 5:
            raise ValueError("target_hidden_layers must be unique")
        if any(index < 0 or index >= len(target_blocks) for index in layers):
            raise ValueError("target_hidden_layers contains an out-of-range index")
        if draft_depth != 1:
            raise ValueError("the configured DFlash-feature drafter uses one block")
        super().__init__(
            target,
            num_train_timesteps=num_train_timesteps,
            head_rank=head_rank,
            initialize_from_top_block=False,
        )
        hidden_size = int(self.projection.linear.in_features)
        block_type = type(target_blocks[-1])
        new_blocks = [
            block_type(hidden_size=hidden_size, num_heads=int(target.num_heads))
            for _ in range(draft_depth)
        ]
        self.blocks = torch.nn.ModuleList(
            DFlashInjectedDiTBlock(block, index)
            for index, block in enumerate(new_blocks)
        )
        self.context_projection = torch.nn.Linear(
            len(layers) * hidden_size, hidden_size, bias=False
        )
        self.context_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.target_hidden_layers = layers
        del self.fusion
        del self.block

        # DFlash shares/fixes the embedding and output head with the Target.
        for parameter in self.projection.parameters():
            parameter.requires_grad_(False)
        self.assert_dflash_trainable_contract()

    @property
    def draft_depth(self) -> int:
        return len(self.blocks)

    def assert_dflash_trainable_contract(self) -> None:
        for module_name in (
            "x_embedder",
            "t_embedder",
            "y_embedder",
            "projection",
        ):
            if any(
                parameter.requires_grad
                for parameter in getattr(self, module_name).parameters()
            ):
                raise RuntimeError(f"DFlash shared module must be frozen: {module_name}")
        for module_name in (
            "blocks",
            "context_projection",
            "context_norm",
            "head_down",
            "head_up",
            "head_bias",
        ):
            if any(
                not parameter.requires_grad
                for parameter in getattr(self, module_name).parameters()
            ):
                raise RuntimeError(f"DFlash draft module must be trainable: {module_name}")

    def _prepare_backbone_input(
        self, previous_feature: torch.Tensor, embedded_sample: torch.Tensor
    ) -> torch.Tensor:
        # Retain the interface required by FREE, but match DFlash by injecting
        # Target information exclusively through per-layer K/V.
        del previous_feature
        return embedded_sample

    def _run_backbone(
        self,
        backbone_input: torch.Tensor,
        condition: torch.Tensor,
        target_hidden_features: Sequence[torch.Tensor] | None,
    ) -> torch.Tensor:
        if target_hidden_features is None:
            raise ValueError("DFlash drafter requires target hidden features")
        if len(target_hidden_features) != 5:
            raise ValueError("DFlash drafter requires five target hidden features")
        expected_shape = backbone_input.shape
        for feature in target_hidden_features:
            if feature.shape != expected_shape:
                raise ValueError(
                    "Target hidden feature shape must match draft tokens: "
                    f"expected={tuple(expected_shape)}, got={tuple(feature.shape)}"
                )
        context_cache = self.build_context_cache(target_hidden_features)
        return self._run_backbone_with_context_cache(
            backbone_input, condition, context_cache
        )

    def build_context_cache(
        self, target_hidden_features: Sequence[torch.Tensor]
    ) -> tuple[AttentionKV, ...]:
        """Build role-specific Target K/V once before horizon packing."""
        if len(target_hidden_features) != 5:
            raise ValueError("DFlash drafter requires five target hidden features")
        expected_shape = target_hidden_features[0].shape
        for feature in target_hidden_features:
            if feature.shape != expected_shape:
                raise ValueError("all Target hidden features must have the same shape")
        concatenated = torch.cat(tuple(target_hidden_features), dim=-1)
        target_context = self.context_norm(self.context_projection(concatenated))
        return tuple(block.build_context_kv(target_context) for block in self.blocks)

    @staticmethod
    def _expand_context_cache(
        context_cache: Sequence[AttentionKV], packed_batch: int
    ) -> tuple[AttentionKV, ...]:
        source_batch = int(context_cache[0].key.shape[0])
        if packed_batch == source_batch:
            return tuple(context_cache)
        if packed_batch % source_batch:
            raise ValueError("packed batch must be a multiple of context batch")
        repeats = packed_batch // source_batch
        expanded = []
        for cache in context_cache:
            key = cache.key.unsqueeze(1).expand(-1, repeats, *cache.key.shape[1:])
            value = cache.value.unsqueeze(1).expand(-1, repeats, *cache.value.shape[1:])
            expanded.append(
                AttentionKV(
                    cache.layer_index,
                    key.reshape(packed_batch, *cache.key.shape[1:]),
                    value.reshape(packed_batch, *cache.value.shape[1:]),
                )
            )
        return tuple(expanded)

    def _run_backbone_with_context_cache(
        self,
        backbone_input: torch.Tensor,
        condition: torch.Tensor,
        context_cache: Sequence[AttentionKV],
    ) -> torch.Tensor:
        if len(context_cache) != len(self.blocks):
            raise ValueError("DFlash context cache/block count mismatch")
        context_cache = self._expand_context_cache(
            context_cache, int(backbone_input.shape[0])
        )
        hidden = backbone_input
        for block, cache in zip(self.blocks, context_cache, strict=True):
            hidden = block(hidden, condition, cache)
        return hidden
