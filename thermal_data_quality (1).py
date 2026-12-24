"""
AeroTwin PINN - Thermal Dataset Quality Checker

Usage:
    pip install pandas
    python thermal_data_quality.py path/to/temperature_data.csv
    python thermal_data_quality.py path/to/data.csv --target Temperature

The script reports potential data-quality issues and never changes the input CSV.
"""

import argparse
from pathlib import Path

import pandas as pd


def check_dataset(file_path, target_column=None):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    data = pd.read_csv(path)

    print("\n========== AEROTWIN THERMAL DATA QUALITY REPORT ==========")
    print(f"File: {path.name}")
    print(f"Rows: {len(data)} | Columns: {len(data.columns)}")

    print("\n1. Duplicate column names")
    duplicates = data.columns[data.columns.duplicated()].tolist()
    print(duplicates if duplicates else "None")

    print("\n2. Missing values")
    missing = pd.DataFrame({
        "count": data.isna().sum(),
        "percent": (data.isna().mean() * 100).round(2),
    })
    print(missing.to_string())

    print("\n3. Constant columns")
    constant = [c for c in data.columns if data[c].nunique(dropna=False) <= 1]
    print(constant if constant else "None")

    numeric = data.select_dtypes(include="number")
    print("\n4. Numeric columns")
    print(numeric.columns.tolist() if not numeric.empty else "None")

    print("\n5. Potential outliers (IQR rule)")
    if numeric.empty:
        print("No numeric columns available.")
    else:
        for column in numeric.columns:
            values = numeric[column].dropna()
            if values.empty:
                print(f"{column}: no valid values")
                continue
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((values < low) | (values > high)).sum())
            print(f"{column}: {count}")

    print("\n6. Target-column summary")
    if target_column is None:
        print("No target supplied. Use --target Temperature (or your actual column name).")
    elif target_column not in data.columns:
        print(f"Column '{target_column}' was not found.")
    elif not pd.api.types.is_numeric_dtype(data[target_column]):
        print(f"Column '{target_column}' is not numeric.")
    else:
        values = data[target_column].dropna()
        if values.empty:
            print(f"Column '{target_column}' has no valid values.")
        else:
            print(values.describe().to_string())

    print("\nOutlier flags need investigation; they do not automatically mean errors.")
    print("The original dataset has not been modified.")
    print("\n========== CHECK COMPLETE ==========")


def main():
    parser = argparse.ArgumentParser(
        description="Check an AeroTwin thermal CSV dataset."
    )
    parser.add_argument("csv_file", help="Path to the input CSV file")
    parser.add_argument("--target", default=None, help="Optional numeric target column")
    args = parser.parse_args()
    check_dataset(args.csv_file, args.target)


if __name__ == "__main__":
    main()
