import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG
from src.data_generation.generate_dataset import generate_material_configs
from src.data_generation.heat_solver import BackwardEulerHeatSolver


def test_initial_condition_and_boundaries():
    solver = BackwardEulerHeatSolver(CONFIG)
    material = generate_material_configs().iloc[0]
    snapshots = solver.solve(material.k, material.rho, material.cp)
    assert snapshots.shape == (21, 21, 21)
    assert np.allclose(snapshots[0, 1:-1, 1:-1], CONFIG.initial_temperature)
    assert np.all(snapshots[:, [0, -1], :] == CONFIG.boundary_temperature)
    assert np.all(snapshots[:, :, [0, -1]] == CONFIG.boundary_temperature)


def test_temperature_is_finite_and_physically_increasing():
    solver = BackwardEulerHeatSolver(CONFIG)
    material = generate_material_configs().iloc[-1]
    snapshots = solver.solve(material.k, material.rho, material.cp)
    assert np.isfinite(snapshots).all()
    assert snapshots.min() >= CONFIG.boundary_temperature - 1e-8
    assert snapshots.max() <= CONFIG.initial_temperature + 1.0
    assert 300.0 <= snapshots[-1].mean() <= 600.0
