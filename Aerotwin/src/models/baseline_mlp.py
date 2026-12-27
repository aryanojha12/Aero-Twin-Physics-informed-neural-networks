"""Configurable six-input, single-output temperature MLP."""

import torch
from torch import nn

from src.config import CONFIG


class MLP(nn.Module):
    def __init__(self, hidden_sizes=CONFIG.mlp_hidden_sizes):
        super().__init__()
        if not hidden_sizes or any(size < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive layer widths")

        layers = []
        previous = 6
        for size in hidden_sizes:
            linear = nn.Linear(previous, size)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.extend((linear, nn.SiLU()))
            previous = size

        output = nn.Linear(previous, 1)
        nn.init.xavier_uniform_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.network = nn.Sequential(*layers)
        self.hidden_sizes = tuple(hidden_sizes)

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != 6:
            raise ValueError(f"Expected a 2D input tensor with six features, got shape {tuple(inputs.shape)}")
        return self.network(inputs).squeeze(-1)
