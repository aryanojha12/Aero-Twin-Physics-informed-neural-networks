"""Generate the complete AeroTwin 2D transient heat-transfer dataset."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))

from src.config import CONFIG, PROJECT_ROOT
from src.data_generation.heat_solver import BackwardEulerHeatSolver


def generate_material_configs(config=CONFIG):
    rng = np.random.default_rng(config.random_seed)
    k = rng.uniform(*config.k_range, config.material_count)
    rho = rng.uniform(*config.rho_range, config.material_count)
    cp = rng.uniform(*config.cp_range, config.material_count)
    return pd.DataFrame({"k": k, "rho": rho, "cp": cp})


def generate_dataset(output_csv=None, output_metadata=None):
    processed = PROJECT_ROOT / "data" / "processed"
    metadata_dir = PROJECT_ROOT / "data" / "metadata"
    processed.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    output_csv = Path(output_csv) if output_csv else processed / "aerotwin_2d_heat_dataset.csv"
    output_metadata = Path(output_metadata) if output_metadata else metadata_dir / "simulation_metadata.json"

    materials = generate_material_configs()
    solver = BackwardEulerHeatSolver(CONFIG)

    raw = PROJECT_ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    materials.to_csv(raw / "material_configurations.csv", index=False)

    rows = []
    for material_index, material in materials.iterrows():
        snapshots = solver.solve(float(material["k"]), float(material["rho"]), float(material["cp"]))
        for time_index, time in enumerate(solver.times):
            for x_index, x in enumerate(solver.x):
                for y_index, y in enumerate(solver.y):
                    rows.append({
                        "x": x,
                        "y": y,
                        "t": time,
                        "k": float(material["k"]),
                        "rho": float(material["rho"]),
                        "cp": float(material["cp"]),
                        "temperature": float(snapshots[time_index, x_index, y_index]),
                        "material_id": material_index,
                    })

    data = pd.DataFrame(rows)
    data.drop(columns="material_id").to_csv(output_csv, index=False)

    metadata = {
        "plate_length_x_m": CONFIG.length_x,
        "plate_length_y_m": CONFIG.length_y,
        "initial_interior_temperature_k": CONFIG.initial_temperature,
        "fixed_boundary_temperature_k": CONFIG.boundary_temperature,
        "heat_generation_w_per_m3": CONFIG.heat_generation,
        "grid_nx": CONFIG.grid_nx,
        "grid_ny": CONFIG.grid_ny,
        "dx_m": solver.dx,
        "dy_m": solver.dy,
        "simulation_duration_s": CONFIG.duration,
        "dt_s": solver.dt,
        "time_snapshot_count": CONFIG.time_snapshots,
        "material_count": CONFIG.material_count,
        "random_seed": CONFIG.random_seed,
        "feature_columns": ["x", "y", "t", "k", "rho", "cp"],
        "target_column": "temperature",
        "expected_rows": CONFIG.material_count * CONFIG.grid_nx * CONFIG.grid_ny * CONFIG.time_snapshots,
        "actual_rows": len(data),
        "method": "2D Backward Euler finite differences with sparse implicit system",
    }
    output_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(data)} rows to {output_csv}")
    print(f"Saved metadata to {output_metadata}")
    return data, materials


if __name__ == "__main__":
    generate_dataset()
