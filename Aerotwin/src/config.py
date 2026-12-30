from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SimulationConfig:
    length_x: float = 0.1
    length_y: float = 0.1
    grid_nx: int = 21
    grid_ny: int = 21
    initial_temperature: float = 600.0
    boundary_temperature: float = 300.0
    heat_generation: float = 200000.0
    duration: float = 10.0
    time_snapshots: int = 21
    material_count: int = 30
    random_seed: int = 42
    k_range: tuple = (10.0, 50.0)
    rho_range: tuple = (2500.0, 8000.0)
    cp_range: tuple = (400.0, 900.0)
    mlp_hidden_sizes: tuple = (128, 128, 64)
    mlp_epochs: int = 200
    mlp_batch_size: int = 4096
    mlp_learning_rate: float = 0.001
    mlp_early_stopping_patience: int = 20
    mlp_random_seed: int = 42
    mlp_cpu_threads: int = 4


CONFIG = SimulationConfig()
