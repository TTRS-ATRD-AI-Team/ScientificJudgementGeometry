from __future__ import annotations

import torch
from torch import nn


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


class ClassifierHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_labels = num_labels
        if num_labels > 0:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_dim, num_labels))
        else:
            self.net = nn.Identity()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.num_labels == 0:
            return hidden.new_zeros(hidden.shape[0], 0)
        return self.net(hidden)
