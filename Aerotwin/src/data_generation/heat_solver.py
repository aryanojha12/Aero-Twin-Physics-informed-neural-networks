"""Backward Euler finite-difference solver for the 2D transient heat equation."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


class BackwardEulerHeatSolver:
    def __init__(self, config):
        self.config = config
        self.dx = config.length_x / (config.grid_nx - 1)
        self.dy = config.length_y / (config.grid_ny - 1)
        self.dt = config.duration / (config.time_snapshots - 1)
        self.x = np.linspace(0.0, config.length_x, config.grid_nx)
        self.y = np.linspace(0.0, config.length_y, config.grid_ny)
        self.times = np.linspace(0.0, config.duration, config.time_snapshots)

    def solve(self, k, rho, cp):
        nx, ny = self.config.grid_nx, self.config.grid_ny
        alpha = k / (rho * cp)
        temperature = np.full((nx, ny), self.config.initial_temperature, dtype=np.float64)
        temperature[[0, -1], :] = self.config.boundary_temperature
        temperature[:, [0, -1]] = self.config.boundary_temperature

        snapshots = np.empty((self.config.time_snapshots, nx, ny), dtype=np.float64)
        snapshots[0] = temperature

        nx_i, ny_i = nx - 2, ny - 2
        size = nx_i * ny_i

        rows = []
        cols = []
        data = []
        boundary_factor_x = alpha / (self.dx * self.dx)
        boundary_factor_y = alpha / (self.dy * self.dy)
        source = self.config.heat_generation / (rho * cp)

        def index(i, j):
            return i * ny_i + j

        diagonal = 1.0 / self.dt + 2.0 * alpha / (self.dx * self.dx) + 2.0 * alpha / (self.dy * self.dy)
        off_x = -alpha / (self.dx * self.dx)
        off_y = -alpha / (self.dy * self.dy)

        for i in range(nx_i):
            for j in range(ny_i):
                p = index(i, j)
                rows.append(p)
                cols.append(p)
                data.append(diagonal)
                if i > 0:
                    rows.append(p); cols.append(index(i - 1, j)); data.append(off_x)
                if i < nx_i - 1:
                    rows.append(p); cols.append(index(i + 1, j)); data.append(off_x)
                if j > 0:
                    rows.append(p); cols.append(index(i, j - 1)); data.append(off_y)
                if j < ny_i - 1:
                    rows.append(p); cols.append(index(i, j + 1)); data.append(off_y)

        matrix = sparse.csr_matrix((data, (rows, cols)), shape=(size, size))
        lu = splu(matrix.tocsc())

        for step in range(1, self.config.time_snapshots):
            rhs = temperature[1:-1, 1:-1].copy().ravel() / self.dt + source
            rhs_2d = rhs.reshape((nx_i, ny_i))
            rhs_2d[:, 0] += boundary_factor_y * self.config.boundary_temperature
            rhs_2d[:, -1] += boundary_factor_y * self.config.boundary_temperature
            rhs_2d[0, :] += boundary_factor_x * self.config.boundary_temperature
            rhs_2d[-1, :] += boundary_factor_x * self.config.boundary_temperature

            interior = lu.solve(rhs_2d.ravel())
            temperature = np.full((nx, ny), self.config.boundary_temperature, dtype=np.float64)
            temperature[1:-1, 1:-1] = interior.reshape((nx_i, ny_i))
            snapshots[step] = temperature

        if not np.isfinite(snapshots).all():
            raise RuntimeError("Finite-difference solve produced NaN or infinite values")
        return snapshots
