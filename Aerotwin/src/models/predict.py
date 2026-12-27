"""Load an AeroTwin MLP checkpoint and predict temperature in Kelvin."""

import argparse
from pathlib import Path

import numpy as np
import torch
from joblib import load

from src.config import CONFIG, PROJECT_ROOT
from src.models.baseline_mlp import MLP
from src.preprocessing.prepare_data import FEATURES


class TemperaturePredictor:
    def __init__(self, checkpoint_path=None, device="auto"):
        self.checkpoint_path = Path(checkpoint_path or (
            PROJECT_ROOT / "outputs" / "models" / "aerotwin_mlp_best.pth"
        )).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"MLP checkpoint not found: {self.checkpoint_path}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = torch.device(device)

        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        if checkpoint.get("input_features") != FEATURES or checkpoint.get("output_feature") != "temperature":
            raise ValueError("Checkpoint feature definition is incompatible with AeroTwin temperature prediction")
        self.model = MLP(hidden_sizes=tuple(checkpoint["architecture"]["hidden_sizes"]))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        preprocessing = checkpoint["preprocessing"]
        self.input_scaler = load(self.checkpoint_path.parent / preprocessing["input_scaler"])
        self.target_scaler = load(self.checkpoint_path.parent / preprocessing["target_scaler"])

    def predict(self, x, y, t, k, rho, cp):
        values = np.asarray([x, y, t, k, rho, cp], dtype=np.float64)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Prediction inputs must be six finite values: x, y, t, k, rho, cp")
        if not 0.0 <= x <= CONFIG.length_x or not 0.0 <= y <= CONFIG.length_y:
            raise ValueError("x and y must lie inside the configured plate geometry")
        if not 0.0 <= t <= CONFIG.duration:
            raise ValueError("t must lie inside the configured simulation duration")
        if not CONFIG.k_range[0] <= k <= CONFIG.k_range[1]:
            raise ValueError("k is outside the configured material range")
        if not CONFIG.rho_range[0] <= rho <= CONFIG.rho_range[1]:
            raise ValueError("rho is outside the configured material range")
        if not CONFIG.cp_range[0] <= cp <= CONFIG.cp_range[1]:
            raise ValueError("cp is outside the configured material range")

        scaled_input = self.input_scaler.transform(values.reshape(1, -1)).astype(np.float32)
        with torch.no_grad():
            scaled_prediction = self.model(torch.from_numpy(scaled_input).to(self.device)).cpu().numpy()
        temperature = self.target_scaler.inverse_transform(scaled_prediction.reshape(-1, 1))[0, 0]
        if not np.isfinite(temperature):
            raise RuntimeError("Model prediction is not finite")
        return float(temperature)


def predict_temperature(x, y, t, k, rho, cp, checkpoint_path=None, device="auto"):
    predictor = TemperaturePredictor(checkpoint_path=checkpoint_path, device=device)
    return predictor.predict(x, y, t, k, rho, cp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in FEATURES:
        parser.add_argument(name, type=float)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    predictor = TemperaturePredictor(device=args.device)
    result = predictor.predict(args.x, args.y, args.t, args.k, args.rho, args.cp)
    print(f"Predicted temperature: {result:.6f} K")


if __name__ == "__main__":
    main()
