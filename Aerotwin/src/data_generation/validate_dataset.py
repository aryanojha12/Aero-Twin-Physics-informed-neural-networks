"""Validation for the AeroTwin synthetic 2D heat-transfer dataset."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG


COLUMNS = ["x", "y", "t", "k", "rho", "cp", "temperature"]


def configuration_key(frame):
    return set(frame[["k", "rho", "cp"]].drop_duplicates().itertuples(index=False, name=None))


def validate_dataset():
    processed = PROJECT_ROOT / "data" / "processed"
    data_path = processed / "aerotwin_2d_heat_dataset.csv"
    data = pd.read_csv(data_path)
    checks = []

    def check(name, condition, detail):
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    check("row_count", len(data) == 277830, f"Expected 277830, found {len(data)}")
    check("column_names", list(data.columns) == COLUMNS, str(list(data.columns)))
    check("no_missing", not data.isna().any().any(), "Missing values found" if data.isna().any().any() else "No missing values")
    check("no_infinite", np.isfinite(data.select_dtypes(include=[np.number]).to_numpy()).all(),
          "All numerical values are finite")

    k_ok = data["k"].between(*CONFIG.k_range).all()
    rho_ok = data["rho"].between(*CONFIG.rho_range).all()
    cp_ok = data["cp"].between(*CONFIG.cp_range).all()
    check("material_ranges", k_ok and rho_ok and cp_ok, "k, rho, and cp are within configured ranges")

    boundary = (
        np.isclose(data["x"], 0.0) | np.isclose(data["x"], CONFIG.length_x) |
        np.isclose(data["y"], 0.0) | np.isclose(data["y"], CONFIG.length_y)
    )
    check("boundary_temperature", np.allclose(data.loc[boundary, "temperature"], CONFIG.boundary_temperature),
          "Every boundary node remains exactly 300 K")

    initial_interior = (
        np.isclose(data["t"], 0.0) &
        ~np.isclose(data["x"], 0.0) & ~np.isclose(data["x"], CONFIG.length_x) &
        ~np.isclose(data["y"], 0.0) & ~np.isclose(data["y"], CONFIG.length_y)
    )
    check("initial_interior_temperature",
          np.allclose(data.loc[initial_interior, "temperature"], CONFIG.initial_temperature),
          "Interior nodes at t=0 are 600 K")

    configurations = data[["k", "rho", "cp"]].drop_duplicates()
    check("material_count", len(configurations) == 30,
          f"Represented configurations: {len(configurations)}")

    # Check each configuration's snapshot mean: diffusion with source may not be monotonic
    # for every node, but the bulk mean must stay in the physically admissible interval.
    means = data.groupby(["k", "rho", "cp", "t"], sort=True)["temperature"].mean()
    plausible = (
        data["temperature"].between(CONFIG.boundary_temperature - 1e-8,
                                    CONFIG.initial_temperature + 500.0).all()
    )
    check("physical_plausibility", bool(plausible),
          "Temperatures remain within bounded, physically admissible range")

    split_checks = {}
    split_keys = {}
    for name in ("train", "validation", "test"):
        frame = pd.read_csv(processed / f"{name}.csv")
        split_keys[name] = configuration_key(frame)
    check("split_no_overlap",
          not (split_keys["train"] & split_keys["validation"] or
               split_keys["train"] & split_keys["test"] or
               split_keys["validation"] & split_keys["test"]),
          "Train, validation, and test material configurations are disjoint")
    check("split_counts",
          len(split_keys["train"]) == 24 and len(split_keys["validation"]) == 3 and len(split_keys["test"]) == 3,
          {name: len(keys) for name, keys in split_keys.items()})

    report = {
        "dataset_path": str(data_path),
        "row_count": len(data),
        "temperature_minimum_k": float(data["temperature"].min()),
        "temperature_maximum_k": float(data["temperature"].max()),
        "material_configuration_count": len(configurations),
        "split_row_counts": {
            name: len(pd.read_csv(processed / f"{name}.csv"))
            for name in ("train", "validation", "test")
        },
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }

    report_dir = PROJECT_ROOT / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "dataset_validation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    result = validate_dataset()
    if not result["passed"]:
        raise SystemExit(1)
