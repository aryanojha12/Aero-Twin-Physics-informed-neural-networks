"""
AeroTwin - Temperature / Material Dataset Relationship Auditor

Purpose:
    Inspect two separate CSV files and report whether they share possible
    identifiers that could support a defensible dataset join.

Important:
    This tool does NOT merge datasets or assume that similarly named columns
    have the same meaning. Review units, definitions, sampling conditions,
    and physical relevance before choosing a join key.

Install:
    pip install pandas

Usage:
    python dataset_relationship_audit.py temperature.csv materials.csv

    Optional explicit candidate keys:
    python dataset_relationship_audit.py temperature.csv materials.csv --keys material_id sample_id
"""

import argparse
from pathlib import Path

import pandas as pd


def audit_key(left, right, key):
    """Report key completeness, uniqueness, and overlap for both datasets."""
    left_values = left[key].dropna()
    right_values = right[key].dropna()

    left_unique = left_values.nunique()
    right_unique = right_values.nunique()
    shared_values = set(left_values.astype(str)) & set(right_values.astype(str))

    return {
        "key": key,
        "temperature_non_null": len(left_values),
        "material_non_null": len(right_values),
        "temperature_unique": left_unique,
        "material_unique": right_unique,
        "temperature_duplicate_rows": int(left_values.duplicated().sum()),
        "material_duplicate_rows": int(right_values.duplicated().sum()),
        "shared_distinct_values": len(shared_values),
        "temperature_overlap_pct": round(
            100 * left_values.astype(str).isin(shared_values).mean(), 2
        ) if len(left_values) else 0.0,
        "material_overlap_pct": round(
            100 * right_values.astype(str).isin(shared_values).mean(), 2
        ) if len(right_values) else 0.0,
    }


def audit_datasets(temperature_path, material_path, candidate_keys=None):
    """Inspect two CSV files and print evidence about possible join columns."""
    temperature_file = Path(temperature_path)
    material_file = Path(material_path)

    if not temperature_file.is_file():
        raise FileNotFoundError(f"Temperature CSV not found: {temperature_file}")
    if not material_file.is_file():
        raise FileNotFoundError(f"Material CSV not found: {material_file}")

    temperature = pd.read_csv(temperature_file)
    materials = pd.read_csv(material_file)

    print("\n========== AEROTWIN DATASET RELATIONSHIP AUDIT ==========")
    print(f"Temperature dataset: {temperature_file.name} {temperature.shape}")
    print(f"Material dataset:    {material_file.name} {materials.shape}")

    shared_columns = sorted(set(temperature.columns) & set(materials.columns))
    print("\n1. Shared column names")
    print(shared_columns if shared_columns else "No shared column names found.")

    if candidate_keys:
        keys = candidate_keys
    else:
        # Suggestions only: shared names are not proof of equivalent meaning.
        keys = shared_columns

    valid_keys = [
        key for key in keys
        if key in temperature.columns and key in materials.columns
    ]
    missing_keys = sorted(set(keys) - set(valid_keys))

    print("\n2. Candidate-key audit")
    if missing_keys:
        print("Requested keys absent from one or both files:", missing_keys)

    if not valid_keys:
        print("No valid candidate keys to compare.")
    else:
        report = pd.DataFrame([
            audit_key(temperature, materials, key) for key in valid_keys
        ])
        print(report.to_string(index=False))

    print("\n3. Interpretation checklist")
    print("- Confirm that candidate columns represent the same real-world identifier.")
    print("- Confirm compatible data types, units, and identifier formatting.")
    print("- Check whether a key is unique on the material side.")
    print("- Investigate duplicate identifiers before attempting a join.")
    print("- A high overlap percentage does not establish a physical relationship.")
    print("- Do not join by row order or invent material labels for temperature rows.")

    print("\nAudit complete. No input data was changed and no merge was performed.")
    print("=========================================================\n")


def main():
    parser = argparse.ArgumentParser(
        description="Audit possible relationships between AeroTwin CSV datasets."
    )
    parser.add_argument("temperature_csv", help="Path to temperature dataset CSV")
    parser.add_argument("material_csv", help="Path to material-property CSV")
    parser.add_argument(
        "--keys",
        nargs="+",
        default=None,
        help="Optional shared candidate key column names to audit",
    )
    args = parser.parse_args()

    audit_datasets(args.temperature_csv, args.material_csv, args.keys)


if __name__ == "__main__":
    main()
