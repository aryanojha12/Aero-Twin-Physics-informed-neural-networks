"""Train an initial PINN; this script reports whether its own run completed."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG
from src.models.pinn import HeatPINN

FEATURES = ["x", "y", "t", "k", "rho", "cp"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    set_seed(args.seed)
    data = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")
    data_loss_sample = data.sample(n=min(args.data_points, len(data)), random_state=args.seed)

    x_data = torch.tensor(
        data_loss_sample[FEATURES].to_numpy(np.float32),
        dtype=torch.float32,
        requires_grad=True,
    )
    y_data = torch.tensor(
        data_loss_sample["temperature"].to_numpy(np.float32),
        dtype=torch.float32,
    )

    initial = data_loss_sample[data_loss_sample["t"] == 0.0].copy()
    if initial.empty:
        initial = data[data["t"] == 0.0].sample(n=min(args.initial_points, 100), random_state=args.seed)
    initial = initial.head(args.initial_points)
    x_initial = torch.tensor(initial[FEATURES].to_numpy(np.float32), dtype=torch.float32, requires_grad=True)
    y_initial = torch.tensor(initial["temperature"].to_numpy(np.float32), dtype=torch.float32)

    boundary = data[
        (data["x"] == 0.0) | (data["x"] == CONFIG.length_x) |
        (data["y"] == 0.0) | (data["y"] == CONFIG.length_y)
    ].sample(n=min(args.boundary_points, 100), random_state=args.seed)
    x_boundary = torch.tensor(boundary[FEATURES].to_numpy(np.float32), dtype=torch.float32, requires_grad=True)
    y_boundary = torch.full((len(x_boundary),), CONFIG.boundary_temperature, dtype=torch.float32)

    rng = np.random.default_rng(args.seed)
    collocation = np.column_stack([
        rng.uniform(0.0, CONFIG.length_x, args.residual_points),
        rng.uniform(0.0, CONFIG.length_y, args.residual_points),
        rng.uniform(0.0, CONFIG.duration, args.residual_points),
        rng.uniform(*CONFIG.k_range, args.residual_points),
        rng.uniform(*CONFIG.rho_range, args.residual_points),
        rng.uniform(*CONFIG.cp_range, args.residual_points),
    ])
    x_physics = torch.tensor(collocation, dtype=torch.float32, requires_grad=True)

    model = HeatPINN()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    x_data = x_data.to(device)
    y_data = y_data.to(device)
    x_initial = x_initial.to(device)
    y_initial = y_initial.to(device)
    x_boundary = x_boundary.to(device)
    y_boundary = y_boundary.to(device)
    x_physics = x_physics.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    mse = nn.MSELoss()

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        data_prediction = model(x_data)
        data_loss = mse(data_prediction, y_data)
        initial_loss = mse(model(x_initial), y_initial)
        boundary_loss = mse(model(x_boundary), y_boundary)

        dT_dt, d2T_dx2, d2T_dy2 = model.gradients(x_physics)
        k = x_physics[:, 3]
        rho = x_physics[:, 4]
        cp = x_physics[:, 5]
        residual = dT_dt - (k / (rho * cp)) * (d2T_dx2 + d2T_dy2) - CONFIG.heat_generation / (rho * cp)
        physics_loss = torch.mean(residual ** 2)

        loss = (
            args.data_weight * data_loss +
            args.physics_weight * physics_loss +
            args.initial_weight * initial_loss +
            args.boundary_weight * boundary_loss
        )
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(
                f"Epoch {epoch + 1}: loss={loss.item():.6f}, "
                f"data={data_loss.item():.6f}, physics={physics_loss.item():.6f}"
            )

    checkpoint_path = PROJECT_ROOT / "outputs" / "models" / "initial_pinn.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_features": FEATURES,
        "output": "temperature",
        "weights": {
            "data": args.data_weight,
            "physics": args.physics_weight,
            "initial": args.initial_weight,
            "boundary": args.boundary_weight,
        },
        "trained": True,
        "epochs": args.epochs,
    }, checkpoint_path)
    print(f"Saved trained PINN checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-points", type=int, default=10000)
    parser.add_argument("--initial-points", type=int, default=100)
    parser.add_argument("--boundary-points", type=int, default=100)
    parser.add_argument("--residual-points", type=int, default=5000)
    parser.add_argument("--data-weight", type=float, default=1.0)
    parser.add_argument("--physics-weight", type=float, default=1.0)
    parser.add_argument("--initial-weight", type=float, default=1.0)
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    train(parser.parse_args())
