from __future__ import annotations

import torch


class TinyBlock(torch.nn.Module):
    def __init__(self, hidden_size: int = 4, num_heads: int = 1):
        super().__init__()
        self.linear = torch.nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return x + self.linear(x) + condition.unsqueeze(1)


class TinyLabelEmbedder(torch.nn.Module):
    def __init__(self, classes: int, hidden: int):
        super().__init__()
        self.embedding_table = torch.nn.Embedding(classes + 1, hidden)

    def forward(self, labels: torch.Tensor, train: bool) -> torch.Tensor:
        del train
        return self.embedding_table(labels)


class TinyPatchEmbedder(torch.nn.Module):
    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.proj = torch.nn.Linear(channels, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.permute(0, 2, 3, 1).flatten(1, 2))


class TinyTimeEmbedder(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.linear = torch.nn.Linear(1, hidden)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        return self.linear(timestep.float().unsqueeze(1) / 1000)


class TinyFinalLayer(torch.nn.Module):
    def __init__(self, hidden: int, output_channels: int):
        super().__init__()
        self.norm_final = torch.nn.LayerNorm(hidden)
        self.adaLN_modulation = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(hidden, 2 * hidden))
        self.linear = torch.nn.Linear(hidden, output_channels)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(condition).chunk(2, dim=1)
        x = self.norm_final(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.linear(x)


class TinyDiT(torch.nn.Module):
    in_channels = 1
    patch_size = 1
    num_heads = 1

    def __init__(self):
        super().__init__()
        hidden = 4
        self.x_embedder = TinyPatchEmbedder(1, hidden)
        self.t_embedder = TinyTimeEmbedder(hidden)
        self.y_embedder = TinyLabelEmbedder(3, hidden)
        self.register_buffer("pos_embed", torch.zeros(1, 4, hidden))
        self.blocks = torch.nn.ModuleList([TinyBlock(hidden), TinyBlock(hidden)])
        self.final_layer = TinyFinalLayer(hidden, 2)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        tokens = self.x_embedder(x) + self.pos_embed
        condition = self.t_embedder(timestep) + self.y_embedder(labels, self.training)
        for block in self.blocks:
            tokens = block(tokens, condition)
        tokens = self.final_layer(tokens, condition)
        batch = x.shape[0]
        return tokens.reshape(batch, 2, 2, 2).permute(0, 3, 1, 2)

