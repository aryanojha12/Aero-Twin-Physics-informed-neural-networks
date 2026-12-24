import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mlp import MLP


FEATURES = ["x", "y", "t", "k", "rho", "cp"]
TARGET = "temperature"


def load_frame(name):
    return pd.read_csv(PROJECT_ROOT / "data" / "processed" / f"{name}.csv")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    set_seed(args.seed)
    preprocessing = np.load(PROJECT_ROOT / "outputs" / "models" / "preprocessing.npz")
    mean = preprocessing["mean"]
    scale = preprocessing["scale"]

    train = load_frame("train")
    validation = load_frame("validation")

    x_train = ((train[FEATURES].to_numpy(np.float32) - mean.astype(np.float32)) / scale.astype(np.float32)).astype(np.float32)
    y_train = train[TARGET].to_numpy(np.float32)
    x_validation = ((validation[FEATURES].to_numpy(np.float32) - mean.astype(np.float32)) / scale.astype(np.float32)).astype(np.float32)
    y_validation = validation[TARGET].to_numpy(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    x_validation_tensor = torch.from_numpy(x_validation)
    y_validation_tensor = torch.from_numpy(y_validation)

    model = MLP(hidden_sizes=tuple(args.hidden_sizes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()

    history = []
    best_validation = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            prediction = model(batch_x)
            loss = criterion(prediction, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_x)
        train_loss /= len(train)

        model.eval()
        with torch.no_grad():
            validation_loss = criterion(
                model(x_validation_tensor.to(device)),
                y_validation_tensor.to(device),
            ).item()

        history.append({"epoch": epoch + 1, "train_mse": train_loss, "validation_mse": validation_loss})
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}: train MSE={train_loss:.6f}, validation MSE={validation_loss:.6f}")

    model.load_state_dict(best_state)
    checkpoint_path = PROJECT_ROOT / "outputs" / "models" / "baseline_mlp.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_features": FEATURES,
        "output": TARGET,
        "hidden_sizes": args.hidden_sizes,
        "normalization": "StandardScaler",
        "seed": args.seed,
    }, checkpoint_path)
    (PROJECT_ROOT / "outputs" / "reports" / "mlp_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[128, 128, 64])
    train(parser.parse_args())
