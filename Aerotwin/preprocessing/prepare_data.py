"""Validate source splits, fit train-only scalers, and persist prepared data."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG


FEATURES = ["x", "y", "t", "k", "rho", "cp"]
TARGET = "temperature"
COLUMNS = FEATURES + [TARGET]
SPLIT_CONFIGURATION_COUNTS = {"train": 24, "validation": 3, "test": 3}


def _configuration_keys(frame):
    return {
        tuple(np.round(values, decimals=12))
        for values in frame[["k", "rho", "cp"]].drop_duplicates().itertuples(index=False, name=None)
    }


def validate_source_data():
    processed = PROJECT_ROOT / "data" / "processed"
    metadata_path = PROJECT_ROOT / "data" / "metadata" / "dataset_metadata.json"
    dataset_path = processed / "aerotwin_2d_heat_dataset.csv"
    for path in (metadata_path, dataset_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required validated dataset input is missing: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_rows = int(metadata["expected_rows"])
    if metadata.get("actual_rows") != expected_rows or expected_rows != 277830:
        raise ValueError("Dataset metadata does not report the expected 277830 rows")
    dataset = pd.read_csv(dataset_path)
    if len(dataset) != expected_rows or list(dataset.columns) != COLUMNS:
        raise ValueError("Generated dataset row count or columns do not match metadata/specification")
    if dataset.isna().any().any() or not np.isfinite(dataset.to_numpy(dtype=np.float64)).all():
        raise ValueError("Generated dataset contains missing or non-finite values")

    all_keys = _configuration_keys(dataset)
    if len(all_keys) != int(metadata["material_count"]) or len(all_keys) != 30:
        raise ValueError("Generated dataset does not contain all 30 material configurations")

    frames = {}
    keys = {}
    for name, expected_count in SPLIT_CONFIGURATION_COUNTS.items():
        path = processed / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset split is missing: {path}")
        frame = pd.read_csv(path)
        if list(frame.columns) != COLUMNS:
            raise ValueError(f"{name}.csv columns must be exactly {COLUMNS}")
        if frame.isna().any().any() or not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{name}.csv contains missing or non-finite values")
        split_keys = _configuration_keys(frame)
        if len(split_keys) != expected_count:
            raise ValueError(f"{name}.csv has {len(split_keys)} configurations; expected {expected_count}")
        if len(frame) != expected_count * CONFIG.grid_nx * CONFIG.grid_ny * CONFIG.time_snapshots:
            raise ValueError(f"{name}.csv does not contain complete simulation grids")
        if not split_keys.issubset(all_keys):
            raise ValueError(f"{name}.csv contains configurations absent from the complete dataset")
        if not frame["k"].between(*CONFIG.k_range).all():
            raise ValueError(f"{name}.csv has conductivity values outside configured ranges")
        if not frame["rho"].between(*CONFIG.rho_range).all():
            raise ValueError(f"{name}.csv has density values outside configured ranges")
        if not frame["cp"].between(*CONFIG.cp_range).all():
            raise ValueError(f"{name}.csv has heat capacity values outside configured ranges")
        frames[name] = frame
        keys[name] = split_keys

    names = list(keys)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            if keys[left] & keys[right]:
                raise ValueError(f"Material configurations overlap between {left} and {right} splits")
    if set.union(*keys.values()) != all_keys:
        raise ValueError("Train, validation, and test splits do not represent all dataset configurations")

    return metadata, frames


def fit_preprocessors(train_frame):
    input_scaler = StandardScaler()
    target_scaler = StandardScaler()
    input_scaler.fit(train_frame[FEATURES].to_numpy(dtype=np.float64))
    target_scaler.fit(train_frame[[TARGET]].to_numpy(dtype=np.float64))
    return input_scaler, target_scaler


def prepare_data():
    metadata, frames = validate_source_data()
    input_scaler, target_scaler = fit_preprocessors(frames["train"])

    scalers_dir = PROJECT_ROOT / "outputs" / "models" / "scalers"
    prepared_dir = PROJECT_ROOT / "data" / "processed" / "prepared"
    scalers_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    input_scaler_path = scalers_dir / "input_scaler.joblib"
    target_scaler_path = scalers_dir / "target_scaler.joblib"
    dump(input_scaler, input_scaler_path)
    dump(target_scaler, target_scaler_path)

    configuration_order = list(_configuration_keys(frames["train"]) |
                               _configuration_keys(frames["validation"]) |
                               _configuration_keys(frames["test"]))
    configuration_order.sort()
    configuration_ids = {
        key: f"material_{index:03d}"
        for index, key in enumerate(configuration_order)
    }

    prepared_paths = {}
    for name, frame in frames.items():
        result = frame.copy()
        config_tuples = (
            tuple(np.round(values, decimals=12))
            for values in result[["k", "rho", "cp"]].itertuples(index=False, name=None)
        )
        result.insert(
            len(result.columns),
            "material_id",
            [configuration_ids[tuple(values)] for values in config_tuples],
        )
        scaled_features = input_scaler.transform(result[FEATURES].to_numpy(dtype=np.float64))
        for index, feature in enumerate(FEATURES):
            result[f"{feature}_scaled"] = scaled_features[:, index].astype(np.float32)
        result["temperature_scaled"] = target_scaler.transform(
            result[[TARGET]].to_numpy(dtype=np.float64)
        ).astype(np.float32)
        output_path = prepared_dir / f"{name}_prepared.csv"
        result.to_csv(output_path, index=False)
        prepared_paths[name] = str(output_path.relative_to(PROJECT_ROOT))

    preprocessing_metadata = {
        "method": "StandardScaler",
        "feature_columns": FEATURES,
        "target_column": TARGET,
        "target_scaled": True,
        "fit_source": "train.csv only",
        "input_scaler": str(input_scaler_path.relative_to(PROJECT_ROOT)),
        "target_scaler": str(target_scaler_path.relative_to(PROJECT_ROOT)),
        "prepared_splits": prepared_paths,
        "split_material_counts": SPLIT_CONFIGURATION_COUNTS,
        "split_row_counts": {name: len(frame) for name, frame in frames.items()},
        "material_ids": {
            material_id: {"k": key[0], "rho": key[1], "cp": key[2]}
            for key, material_id in configuration_ids.items()
        },
        "dataset_row_count": metadata["actual_rows"],
    }
    metadata_path = scalers_dir / "preprocessing_metadata.json"
    metadata_path.write_text(json.dumps(preprocessing_metadata, indent=2), encoding="utf-8")
    print(json.dumps({
        "scalers": [str(input_scaler_path), str(target_scaler_path)],
        "prepared_splits": prepared_paths,
        "fit_rows": len(frames["train"]),
        "material_counts": SPLIT_CONFIGURATION_COUNTS,
    }, indent=2))
    return frames, input_scaler, target_scaler


if __name__ == "__main__":
    prepare_data()
