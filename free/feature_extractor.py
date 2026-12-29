from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

@dataclass(frozen=True)
class FeatureInfo:
    layer_index: int
    location: str
    normalized: bool
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LastBlockOutputExtractor:
    """Capture the output of DiT's final transformer block.

    The hook observes the full block output after both attention and MLP
    residual updates. It does not normalize or detach the feature.
    """

    def __init__(self, model: torch.nn.Module):
        blocks = getattr(model, "blocks", None)
        if blocks is None or len(blocks) == 0:
            raise ValueError("target model must expose a non-empty .blocks sequence")
        self.model = model
        self.layer_index = len(blocks) - 1

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, FeatureInfo]:
        captured: list[torch.Tensor] = []

        def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            captured.append(output)

        handle = self.model.blocks[self.layer_index].register_forward_hook(hook)
        try:
            output = self.model(*args, **kwargs)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"expected one top-block feature, captured {len(captured)}")
        feature = captured[0]
        info = FeatureInfo(
            layer_index=self.layer_index,
            location="final_transformer_block_output_after_full_residual",
            normalized=False,
            shape=tuple(feature.shape),
        )
        return output, feature, info

    def forward_with_layers(
        self,
        *args: Any,
        layer_indices: tuple[int, ...],
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, FeatureInfo, tuple[torch.Tensor, ...]]:
        """Capture top feature plus selected hidden states in one target pass.

        This follows DFlash: target hidden states, not the target model's native
        attention K/V tensors, are extracted from uniformly spaced layers.
        """
        blocks = self.model.blocks
        if not layer_indices:
            raise ValueError("layer_indices must be non-empty")
        if len(set(layer_indices)) != len(layer_indices):
            raise ValueError("layer_indices must be unique")
        for index in layer_indices:
            if index < 0 or index >= len(blocks):
                raise ValueError(f"target hidden layer index out of range: {index}")

        captured_feature: list[torch.Tensor] = []
        captured_layers: dict[int, torch.Tensor] = {}

        def feature_hook(
            _module: torch.nn.Module,
            _inputs: tuple[Any, ...],
            output: torch.Tensor,
        ) -> None:
            captured_feature.append(output)

        handles = [blocks[self.layer_index].register_forward_hook(feature_hook)]
        for index in layer_indices:
            def layer_hook(
                _module: torch.nn.Module,
                _inputs: tuple[Any, ...],
                output: torch.Tensor,
                *,
                layer_index: int = index,
            ) -> None:
                captured_layers[layer_index] = output

            handles.append(blocks[index].register_forward_hook(layer_hook))
        try:
            output = self.model(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()

        if len(captured_feature) != 1:
            raise RuntimeError(
                f"expected one top-block feature, captured {len(captured_feature)}"
            )
        if set(captured_layers) != set(layer_indices):
            raise RuntimeError(
                "target forward did not produce every requested hidden layer: "
                f"requested={layer_indices}, captured={tuple(sorted(captured_layers))}"
            )
        feature = captured_feature[0]
        info = FeatureInfo(
            layer_index=self.layer_index,
            location="final_transformer_block_output_after_full_residual",
            normalized=False,
            shape=tuple(feature.shape),
        )
        selected = tuple(captured_layers[index].detach() for index in layer_indices)
        return output, feature, info, selected
