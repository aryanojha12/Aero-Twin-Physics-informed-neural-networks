"""Initial physics-informed neural network for the AeroTwin 2D heat equation."""

import torch
from torch import nn


class HeatPINN(nn.Module):
    def __init__(self, hidden_sizes=(128, 128, 64)):
        super().__init__()
        layers = []
        previous = 6
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), nn.SiLU()])
            previous = size
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs).squeeze(-1)

    def gradients(self, inputs):
        temperature = self.forward(inputs)
        first = torch.autograd.grad(
            temperature, inputs, grad_outputs=torch.ones_like(temperature),
            create_graph=True, retain_graph=True
        )[0]
        dT_dt = first[:, 2]
        dT_dx = first[:, 0]
        dT_dy = first[:, 1]
        d2T_dx2 = torch.autograd.grad(
            dT_dx, inputs, grad_outputs=torch.ones_like(dT_dx),
            create_graph=True
        )[0][:, 0]
        d2T_dy2 = torch.autograd.grad(
            dT_dy, inputs, grad_outputs=torch.ones_like(dT_dy),
            create_graph=True
        )[0][:, 1]
        return dT_dt, d2T_dx2, d2T_dy2
