"""Evaluate the best MLP checkpoint on unseen material configurations."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import load


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import calculate_temperature_metrics
from src.models.baseline_mlp import MLP
from src.preprocessing.prepare_data import FEATURES, TARGET


def evaluate():
    checkpoint_path = PROJECT_ROOT / "outputs" / "models" / "aerotwin_mlp_best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Trained MLP checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(hidden_sizes=tuple(checkpoint["architecture"]["hidden_sizes"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scalers_dir = checkpoint_path.parent / "scalers"
    input_scaler = load(scalers_dir / "input_scaler.joblib")
    target_scaler = load(scalers_dir / "target_scaler.joblib")
    test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    prepared_test = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "prepared" / "test_prepared.csv",
        usecols=["material_id"],
    )
    if len(prepared_test) != len(test):
        raise ValueError("Prepared test identifiers do not align with the source test split")
    x_scaled = input_scaler.transform(test[FEATURES].to_numpy(dtype=np.float64)).astype(np.float32)

    scaled_predictions = []
    batch_size = 8192
    with torch.no_grad():
        for start in range(0, len(x_scaled), batch_size):
            batch = torch.from_numpy(x_scaled[start:start + batch_size]).to(device)
            scaled_predictions.append(model(batch).cpu().numpy())
    predictions_kelvin = target_scaler.inverse_transform(
        np.concatenate(scaled_predictions).reshape(-1, 1)
    ).reshape(-1)
    reference_kelvin = test[TARGET].to_numpy(dtype=np.float64)
    metrics = calculate_temperature_metrics(reference_kelvin, predictions_kelvin)

    reports_dir = PROJECT_ROOT / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "mlp_evaluation_metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions = test.copy()
    predictions.insert(0, "material_id", prepared_test["material_id"].to_numpy())
    predictions["predicted_temperature"] = predictions_kelvin
    prediction_path = reports_dir / "mlp_test_predictions.csv"
    predictions.to_csv(prediction_path, index=False)

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {report_path}")
    print(f"Saved predictions to {prediction_path}")
    return predictions, metrics


if __name__ == "__main__":
    evaluate()
