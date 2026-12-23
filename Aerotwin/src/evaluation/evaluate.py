import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.mlp import MLP

FEATURES = ["x", "y", "t", "k", "rho", "cp"]
TARGET = "temperature"


def evaluate():
    test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    preprocessing = np.load(PROJECT_ROOT / "outputs" / "models" / "preprocessing.npz")
    mean = preprocessing["mean"]
    scale = preprocessing["scale"]
    x_test = ((test[FEATURES].to_numpy(np.float32) - mean.astype(np.float32)) / scale.astype(np.float32)).astype(np.float32)
    y_test = test[TARGET].to_numpy(np.float32)

    checkpoint = torch.load(
        PROJECT_ROOT / "outputs" / "models" / "baseline_mlp.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = MLP(hidden_sizes=tuple(checkpoint["hidden_sizes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(x_test)).cpu().numpy()

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "MSE": float(mean_squared_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
        "test_rows": len(test),
    }
    report_path = PROJECT_ROOT / "outputs" / "reports" / "baseline_mlp_metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    test = test.copy()
    test["prediction"] = predictions
    test.to_csv(PROJECT_ROOT / "outputs" / "reports" / "baseline_mlp_test_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return test, metrics


if __name__ == "__main__":
    evaluate()
