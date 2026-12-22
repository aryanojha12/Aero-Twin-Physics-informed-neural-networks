"""
AeroTwin: Multi-material Physics-Informed Neural Network (PINN)
===============================================================

First prototype assumptions:
- One uniform, isotropic material per simulation case.
- 2D transient heat conduction.
- Constant k, rho and cp within each simulation.
- Governing equation:
      rho * cp * dT/dt = k * (d2T/dx2 + d2T/dy2) + Q
- Boundary conditions are supplied explicitly in the CSV.

Expected CSV columns:
simulation_id,x,y,t,k,rho,cp,T0,Q,q_flux,h,T_inf,T,
is_initial,is_boundary,boundary_type,boundary_value,nx,ny

Units:
x,y: m; t: s; k: W/(m K); rho: kg/m^3; cp: J/(kg K);
T,T0,T_inf: K; Q: W/m^3; q_flux/boundary_value for flux: W/m^2;
h: W/(m^2 K).

Boundary convention:
- dirichlet: boundary_value is prescribed temperature [K].
- flux: boundary_value is prescribed OUTWARD heat flux [W/m^2].
- convection: outward flux = h * (T_surface - T_inf).
  For convection, boundary_value is not used.
- nx, ny are outward unit-normal components.

Install:
    pip install torch pandas numpy scikit-learn matplotlib

Run:
    python aerotwin_pinn_train.py --csv temperature_dataset.csv
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURES = [
    "x", "y", "t", "k", "rho", "cp",
    "T0", "Q", "q_flux", "h", "T_inf"
]

REQUIRED = FEATURES + [
    "simulation_id", "T", "is_initial", "is_boundary",
    "boundary_type", "boundary_value", "nx", "ny"
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="temperature_dataset.csv")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", default="aerotwin_outputs")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class AeroTwinPINN(nn.Module):
    def __init__(self, input_dim=11, width=64):
        super().__init__()
        layers = []
        dims = [input_dim, width, width, width, width, 1]
        for i in range(len(dims) - 2):
            layers.extend([nn.Linear(dims[i], dims[i + 1]), nn.Tanh()])
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")

    # Clean required numerical fields and validate flags.
    numeric_cols = FEATURES + [
        "T", "is_initial", "is_boundary", "boundary_value", "nx", "ny"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["boundary_type"] = df["boundary_type"].fillna("").astype(str).str.lower()
    df = df.dropna(subset=FEATURES + ["T", "simulation_id",
                                     "is_initial", "is_boundary"]).copy()

    if len(df) < 10:
        raise ValueError("Too few usable rows. Check the CSV and its missing values.")
    if df["simulation_id"].nunique() < 2:
        raise ValueError(
            "At least two independent simulation_id cases are needed "
            "for a grouped train/test split."
        )
    if (df[["k", "rho", "cp"]] <= 0).any().any():
        raise ValueError("k, rho and cp must be positive.")
    if not set(df["is_initial"].unique()).issubset({0, 1}):
        raise ValueError("is_initial must contain only 0 or 1.")
    if not set(df["is_boundary"].unique()).issubset({0, 1}):
        raise ValueError("is_boundary must contain only 0 or 1.")

    # Split by complete simulation, not by individual rows.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                 random_state=args.seed)
    train_idx, test_idx = next(
        splitter.split(df, groups=df["simulation_id"])
    )
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    print("Training cases:", train_df["simulation_id"].nunique())
    print("Testing cases:", test_df["simulation_id"].nunique())
    print("Training rows:", len(train_df), "Testing rows:", len(test_df))

    # Fit normalisation only on training data.
    x_mean = train_df[FEATURES].mean()
    x_std = train_df[FEATURES].std().replace(0, 1).fillna(1)
    t_mean = float(train_df["T"].mean())
    t_std = max(float(train_df["T"].std()), 1e-8)

    def make_x(frame, requires_grad=False):
        arr = ((frame[FEATURES] - x_mean) / x_std).to_numpy(np.float32)
        return torch.tensor(arr, dtype=torch.float32, device=device,
                            requires_grad=requires_grad)

    def col_tensor(frame, col):
        arr = frame[col].to_numpy(np.float32).reshape(-1, 1)
        return torch.tensor(arr, dtype=torch.float32, device=device)

    def norm_y(frame):
        return (col_tensor(frame, "T") - t_mean) / t_std

    model = AeroTwinPINN(input_dim=len(FEATURES), width=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Physical scales for dimensionless residuals.
    L_scale = max(
        float(train_df["x"].max() - train_df["x"].min()),
        float(train_df["y"].max() - train_df["y"].min()),
        1e-8
    )
    time_scale = max(float(train_df["t"].max() - train_df["t"].min()), 1e-8)
    T_scale = t_std
    rho_cp = train_df["rho"].to_numpy() * train_df["cp"].to_numpy()
    k_vals = train_df["k"].to_numpy()
    residual_scale = max(
        float(np.median(rho_cp * T_scale / time_scale
                        + k_vals * T_scale / (L_scale ** 2))),
        1e-8
    )
    flux_scale = max(
        float(np.median(k_vals) * T_scale / L_scale), 1e-8
    )

    # Keep the first prototype explicit and fail clearly if data are absent.
    interior_df = train_df[
        (train_df["is_initial"] == 0) &
        (train_df["is_boundary"] == 0)
    ].copy()
    initial_df = train_df[train_df["is_initial"] == 1].copy()
    boundary_df = train_df[train_df["is_boundary"] == 1].copy()

    if interior_df.empty:
        raise ValueError("No interior points: mark interior rows with is_initial=0 and is_boundary=0.")
    if initial_df.empty:
        raise ValueError("No initial-condition rows: provide points at t=0 with is_initial=1.")
    if boundary_df.empty:
        raise ValueError("No boundary rows: provide boundary points with is_boundary=1.")

    valid_types = {"dirichlet", "flux", "convection"}
    found_types = set(boundary_df["boundary_type"].dropna().unique())
    if not found_types.issubset(valid_types):
        raise ValueError(f"Unsupported boundary_type values: {found_types - valid_types}")

    def physics_loss(frame):
        X = make_x(frame, requires_grad=True)
        pred_norm = model(X)
        pred_T = pred_norm * t_std + t_mean

        grad_norm = torch.autograd.grad(
            pred_T.sum(), X, create_graph=True
        )[0]

        # Convert derivatives w.r.t. standardised coordinates to physical units.
        Tx = grad_norm[:, 0:1] / float(x_std["x"])
        Ty = grad_norm[:, 1:2] / float(x_std["y"])
        Tt = grad_norm[:, 2:3] / float(x_std["t"])

        Txx = torch.autograd.grad(
            Tx.sum(), X, create_graph=True
        )[0][:, 0:1] / float(x_std["x"])
        Tyy = torch.autograd.grad(
            Ty.sum(), X, create_graph=True
        )[0][:, 1:2] / float(x_std["y"])

        k = X[:, 3:4] * float(x_std["k"]) + float(x_mean["k"])
        rho = X[:, 4:5] * float(x_std["rho"]) + float(x_mean["rho"])
        cp = X[:, 5:6] * float(x_std["cp"]) + float(x_mean["cp"])
        Q = X[:, 7:8] * float(x_std["Q"]) + float(x_mean["Q"])

        residual = rho * cp * Tt - k * (Txx + Tyy) - Q
        return torch.mean((residual / residual_scale) ** 2)

    def initial_loss(frame):
        pred = model(make_x(frame)) * t_std + t_mean
        target = col_tensor(frame, "T0")
        return torch.mean(((pred - target) / T_scale) ** 2)

    def boundary_loss(frame):
        X = make_x(frame, requires_grad=True)
        pred = model(X) * t_std + t_mean

        grad = torch.autograd.grad(
            pred.sum(), X, create_graph=True
        )[0]
        Tx = grad[:, 0:1] / float(x_std["x"])
        Ty = grad[:, 1:2] / float(x_std["y"])

        k = X[:, 3:4] * float(x_std["k"]) + float(x_mean["k"])
        nx = col_tensor(frame, "nx")
        ny = col_tensor(frame, "ny")
        outward_flux = -k * (Tx * nx + Ty * ny)

        h = col_tensor(frame, "h")
        T_inf = col_tensor(frame, "T_inf")
        value = col_tensor(frame, "boundary_value")

        kinds = frame["boundary_type"].to_numpy()
        errors = []

        for i, kind in enumerate(kinds):
            if kind == "dirichlet":
                err = (pred[i:i+1] - value[i:i+1]) / T_scale
            elif kind == "flux":
                err = (outward_flux[i:i+1] - value[i:i+1]) / flux_scale
            elif kind == "convection":
                target_flux = h[i:i+1] * (pred[i:i+1] - T_inf[i:i+1])
                err = (outward_flux[i:i+1] - target_flux) / flux_scale
            else:
                continue
            errors.append(torch.mean(err ** 2))

        if not errors:
            raise ValueError("No supported boundary conditions found.")
        return torch.stack(errors).mean()

    def random_batch(frame, batch_size):
        n = min(batch_size, len(frame))
        return frame.sample(n=n, replace=False)

    history = []
    best_loss = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        data_batch = random_batch(train_df, args.batch_size)
        interior_batch = random_batch(interior_df, args.batch_size)
        initial_batch = random_batch(initial_df, args.batch_size)
        boundary_batch = random_batch(boundary_df, args.batch_size)

        Xd = make_x(data_batch)
        Yd = norm_y(data_batch)

        data_l = torch.mean((model(Xd) - Yd) ** 2)
        physics_l = physics_loss(interior_batch)
        initial_l = initial_loss(initial_batch)
        boundary_l = boundary_loss(boundary_batch)

        total_l = data_l + physics_l + initial_l + boundary_l
        total_l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        optimizer.step()

        loss_value = float(total_l.detach().cpu())
        if loss_value < best_loss:
            best_loss = loss_value
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 100 == 0:
            row = {
                "epoch": epoch,
                "total": loss_value,
                "data": float(data_l.detach().cpu()),
                "physics": float(physics_l.detach().cpu()),
                "initial": float(initial_l.detach().cpu()),
                "boundary": float(boundary_l.detach().cpu())
            }
            history.append(row)
            print(
                f"Epoch {epoch:5d} | total={row['total']:.6e} "
                f"| data={row['data']:.3e} | physics={row['physics']:.3e} "
                f"| initial={row['initial']:.3e} | boundary={row['boundary']:.3e}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Test only on held-out simulation cases.
    model.eval()
    with torch.no_grad():
        pred_norm = model(make_x(test_df)).cpu().numpy().ravel()
    predictions = pred_norm * t_std + t_mean
    actual = test_df["T"].to_numpy()

    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    r2 = r2_score(actual, predictions) if len(actual) > 1 else float("nan")

    print("\nHeld-out simulation results")
    print(f"MAE : {mae:.6g} K")
    print(f"RMSE: {rmse:.6g} K")
    print(f"R2  : {r2:.6g}")

    results = test_df.copy()
    results["predicted_T"] = predictions
    results.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "features": FEATURES,
        "feature_mean": x_mean.to_dict(),
        "feature_std": x_std.to_dict(),
        "temperature_mean": t_mean,
        "temperature_std": t_std,
        "metrics": {"MAE_K": mae, "RMSE_K": rmse, "R2": r2}
    }
    torch.save(checkpoint, out_dir / "aerotwin_pinn.pth")

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(checkpoint["metrics"], f, indent=2)

    if history:
        hist = pd.DataFrame(history)
        plt.figure(figsize=(9, 5))
        for col in ["total", "data", "physics", "initial", "boundary"]:
            plt.plot(hist["epoch"], hist[col], label=col)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("AeroTwin PINN training losses")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_dir / "loss_curves.png", dpi=160)
        plt.close()

    plt.figure(figsize=(6, 6))
    plt.scatter(actual, predictions, alpha=0.5)
    lo = min(float(actual.min()), float(predictions.min()))
    hi = max(float(actual.max()), float(predictions.max()))
    plt.plot([lo, hi], [lo, hi], "r--")
    plt.xlabel("Actual temperature (K)")
    plt.ylabel("Predicted temperature (K)")
    plt.title("Actual vs predicted temperature")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "actual_vs_predicted.png", dpi=160)
    plt.close()

    print(f"\nFiles saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
