"""
AeroTwin PINN - Dataset Analysis Utility

Purpose:
    Inspect a CSV dataset before preparing it for thermal prediction.
    Reports dataset dimensions, column types, missing values, duplicates,
    descriptive statistics, and correlations between numeric columns.

Usage:
    python dataset_analyzer.py path/to/your_dataset.csv

Requirement:
    pip install pandas
"""

from pathlib import Path
import sys

import pandas as pd


def analyze_dataset(file_path: str) -> None:
    """Load a CSV file and print a compact data-quality report."""
    path = Path(file_path)

    if not path.is_file():
        print(f"Error: dataset file not found: {path}")
        return

    try:
        data = pd.read_csv(path)
    except Exception as exc:
        print(f"Error: could not read CSV file: {exc}")
        return

    print("\n========== AEROTWIN DATASET ANALYSIS ==========")
    print(f"File: {path.name}")

    print("\n1. Dataset dimensions")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")

    print("\n2. Column names and data types")
    for column, dtype in data.dtypes.items():
        print(f"- {column}: {dtype}")

    print("\n3. Missing values")
    missing = data.isna().sum()
    print(missing.to_string())
    print(f"Total missing cells: {int(missing.sum())}")

    print("\n4. Duplicate rows")
    print(f"Duplicate rows: {int(data.duplicated().sum())}")

    print("\n5. Descriptive statistics")
    numeric_data = data.select_dtypes(include="number")
    if numeric_data.empty:
        print("No numeric columns found.")
    else:
        print(numeric_data.describe().to_string())

        print("\n6. Numeric feature correlations")
        print(numeric_data.corr().to_string())

    print("\n========== ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python dataset_analyzer.py path/to/dataset.csv")
        raise SystemExit(1)

    analyze_dataset(sys.argv[1])
