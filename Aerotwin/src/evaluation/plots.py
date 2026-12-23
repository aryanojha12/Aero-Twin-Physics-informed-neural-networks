import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mlp import MLP

FEATURES = ["x", "y", "t", "k", "rho", "cp"]


def make_heatmap(ax, grid_x, grid_y, values, title, vmin, vmax):
    mesh = ax.pcolormesh(grid_x, grid_y, values.T, shading="nearest", cmap="turbo", vmin=vmin, vmax=vmax)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    return mesh


def generate_plots():
    test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    material = test[["k", "rho", "cp"]].drop_duplicates().iloc[0]
    frame = test[
        (test["k"] == material["k"]) &
        (test["rho"] == material["rho"]) &
        (test["cp"] == material["cp"])
    ].copy()

    preprocessing = np.load(PROJECT_ROOT / "outputs" / "models" / "preprocessing.npz")
    mean, scale = preprocessing["mean"], preprocessing["scale"]
    x_input = ((frame[FEATURES].to_numpy(np.float32) - mean.astype(np.float32)) / scale.astype(np.float32)).astype(np.float32)

    checkpoint = torch.load(
        PROJECT_ROOT / "outputs" / "models" / "baseline_mlp.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = MLP(hidden_sizes=tuple(checkpoint["hidden_sizes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        frame["prediction"] = model(torch.from_numpy(x_input)).numpy()

    x_values = np.sort(frame["x"].unique())
    y_values = np.sort(frame["y"].unique())
    nx, ny = len(x_values), len(y_values)
    times = np.sort(frame["t"].unique())
    reference = np.empty((len(times), nx, ny))
    prediction = np.empty((len(times), nx, ny))
    for ti, time in enumerate(times):
        snapshot = frame[frame["t"] == time]
        reference[ti] = snapshot.pivot(index="x", columns="y", values="temperature").to_numpy()
        prediction[ti] = snapshot.pivot(index="x", columns="y", values="prediction").to_numpy()

    temperature_min = min(reference.min(), prediction.min())
    temperature_max = max(reference.max(), prediction.max())
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for index, time_index in enumerate([0, len(times) // 2, len(times) - 1]):
        make_heatmap(
            axes[0, index], x_values, y_values, reference[time_index],
            f"Reference t={times[time_index]:.1f} s", temperature_min, temperature_max
        )
        make_heatmap(
            axes[1, index], x_values, y_values, prediction[time_index],
            f"Predicted t={times[time_index]:.1f} s", temperature_min, temperature_max
        )
    fig.colorbar(axes[0, 0].collections[0], ax=axes.ravel().tolist(), label="Temperature (K)")
    fig.tight_layout()
    output = PROJECT_ROOT / "outputs" / "plots"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "temperature_heatmaps.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(reference.ravel(), prediction.ravel(), s=2, alpha=0.25)
    limits = [temperature_min, temperature_max]
    ax.plot(limits, limits, "k--", label="Ideal")
    ax.set_xlabel("Reference temperature (K)")
    ax.set_ylabel("Predicted temperature (K)")
    ax.set_title("Reference versus predicted")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "reference_vs_predicted.png", dpi=150)
    plt.close(fig)

    absolute_error = np.abs(reference[-1] - prediction[-1])
    fig, ax = plt.subplots(figsize=(7, 6))
    mesh = ax.pcolormesh(x_values, y_values, absolute_error.T, shading="nearest", cmap="Reds")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Absolute error at t={times[-1]:.1f} s")
    fig.colorbar(mesh, ax=ax, label="Absolute error (K)")
    fig.tight_layout()
    fig.savefig(output / "absolute_error_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for x_target, y_target in [(0.05, 0.05), (0.02, 0.05), (0.05, 0.02)]:
        point = frame[
            (np.isclose(frame["x"], x_target)) &
            (np.isclose(frame["y"], y_target))
        ].sort_values("t")
        ax.plot(point["t"], point["temperature"], label=f"Ref ({x_target:.2f}, {y_target:.2f})")
        ax.plot(point["t"], point["prediction"], "--", label=f"Pred ({x_target:.2f}, {y_target:.2f})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title("Temperature change over time")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "temperature_over_time.png", dpi=150)
    plt.close(fig)
    print(f"Saved plots to {output}")


if __name__ == "__main__":
    generate_plots()
