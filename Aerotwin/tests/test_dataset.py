import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def test_dataset_is_complete_and_has_exact_columns():
    path = PROJECT_ROOT / "data" / "processed" / "aerotwin_2d_heat_dataset.csv"
    data = pd.read_csv(path)
    assert len(data) == 277830
    assert list(data.columns) == ["x", "y", "t", "k", "rho", "cp", "temperature"]
    assert data.isna().sum().sum() == 0
    assert data["t"].nunique() == 21
    assert data["x"].nunique() == 21
    assert data["y"].nunique() == 21
    assert data[["k", "rho", "cp"]].drop_duplicates().shape[0] == 30


def test_metadata_matches_dataset():
    path = PROJECT_ROOT / "data" / "metadata" / "dataset_metadata.json"
    metadata = json.loads(path.read_text())
    assert metadata["actual_rows"] == 277830
    assert metadata["expected_rows"] == 277830


def test_split_configurations_do_not_overlap():
    processed = PROJECT_ROOT / "data" / "processed"
    keys = {}
    for name in ("train", "validation", "test"):
        frame = pd.read_csv(processed / f"{name}.csv")
        keys[name] = set(frame[["k", "rho", "cp"]].drop_duplicates().itertuples(index=False, name=None))
    assert len(keys["train"]) == 24
    assert len(keys["validation"]) == 3
    assert len(keys["test"]) == 3
    assert keys["train"].isdisjoint(keys["validation"])
    assert keys["train"].isdisjoint(keys["test"])
    assert keys["validation"].isdisjoint(keys["test"])
