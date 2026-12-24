import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_size=6, hidden_sizes=(128, 128, 64), output_size=1):
        super().__init__()
        layers = []
        previous = input_size
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), nn.SiLU()])
            previous = size
        layers.append(nn.Linear(previous, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs).squeeze(-1)
