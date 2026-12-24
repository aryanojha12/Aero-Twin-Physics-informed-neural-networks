"""Create configuration-level train/validation/test splits and fit input scaling."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

FEATURES = ["x", "y", "t", "k", "rho", "cp"]
TARGET = "temperature"


def create_splits(random_seed=42, train_fraction=0.60, validation_fraction=0.20):
    input_path = PROJECT_ROOT / "data" / "processed" / "aerotwin_2d_heat_dataset.csv"
    data = pd.read_csv(input_path)
    configurations = data[["k", "rho", "cp"]].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(random_seed)
    indices = rng.permutation(len(configurations))
    train_count = int(len(configurations) * train_fraction)
    validation_count = int(len(configurations) * validation_fraction)
    train_ids = indices[:train_count]
    validation_ids = indices[train_count:train_count + validation_count]
    test_ids = indices[train_count + validation_count:]

    def select(ids):
        selected = configurations.iloc[ids]
        return data.merge(selected, on=["k", "rho", "cp"], how="inner")

    train = select(train_ids)
    validation = select(validation_ids)
    test = select(test_ids)

    output_dir = PROJECT_ROOT / "data" / "processed"
    train.to_csv(output_dir / "train.csv", index=False)
    validation.to_csv(output_dir / "validation.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    scaler = StandardScaler()
    scaler.fit(train[FEATURES])
    np.savez(
        PROJECT_ROOT / "outputs" / "models" / "preprocessing.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
    )
    preprocessing_metadata = {
        "method": "StandardScaler",
        "feature_columns": FEATURES,
        "target_column": TARGET,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "split_seed": random_seed,
        "material_counts": {
            "train": len(train_ids),
            "validation": len(validation_ids),
            "test": len(test_ids),
        },
        "row_counts": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
    }
    (PROJECT_ROOT / "data" / "metadata" / "preprocessing_metadata.json").write_text(
        json.dumps(preprocessing_metadata, indent=2), encoding="utf-8"
    )
    print({name: len(frame) for name, frame in [("train", train), ("validation", validation), ("test", test)]})
    return train, validation, test


if __name__ == "__main__":
    create_splits()
