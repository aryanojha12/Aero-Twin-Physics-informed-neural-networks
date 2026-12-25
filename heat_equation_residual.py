"""
AeroTwin PINN: preliminary 1D heat-equation residual utility.

Assumed equation:
    rho * cp * dT/dt - k * d2T/dx2 = 0

Assumptions: homogeneous 1D conduction, constant positive material
properties, no internal heat source, and regularly spaced coordinates.
Confirm these assumptions against the actual project physics before use.

Install: pip install numpy
"""

import numpy as np


def calculate_residual(temperature, x_coordinates, time_coordinates,
                       density, specific_heat, thermal_conductivity):
    """Return the heat-equation residual on interior space-time grid points.

    temperature must have shape (len(time_coordinates), len(x_coordinates)).
    Coordinates use metres and seconds; material properties use SI units.
    """
    temp = np.asarray(temperature, dtype=float)
    x = np.asarray(x_coordinates, dtype=float)
    time = np.asarray(time_coordinates, dtype=float)

    if temp.ndim != 2 or temp.shape != (time.size, x.size):
        raise ValueError("temperature shape must be (time points, space points)")
    if x.size < 3 or time.size < 3:
        raise ValueError("At least three points are required on each axis")
    if not np.all(np.isfinite(temp)) or not np.all(np.isfinite(x)):
        raise ValueError("Inputs must contain finite values")
    if not np.all(np.isfinite(time)):
        raise ValueError("Time coordinates must contain finite values")
    if min(density, specific_heat, thermal_conductivity) <= 0:
        raise ValueError("Material properties must be positive")

    dx_values = np.diff(x)
    dt_values = np.diff(time)
    if not np.allclose(dx_values, dx_values[0]) or dx_values[0] <= 0:
        raise ValueError("Space coordinates must be regularly spaced and increasing")
    if not np.allclose(dt_values, dt_values[0]) or dt_values[0] <= 0:
        raise ValueError("Time coordinates must be regularly spaced and increasing")

    dT_dt = np.gradient(temp, dt_values[0], axis=0, edge_order=2)
    dT_dx = np.gradient(temp, dx_values[0], axis=1, edge_order=2)
    d2T_dx2 = np.gradient(dT_dx, dx_values[0], axis=1, edge_order=2)

    residual = density * specific_heat * dT_dt - thermal_conductivity * d2T_dx2
    return residual[1:-1, 1:-1]


def main():
    # Synthetic smoke-test data only; not experimental project data.
    x = np.linspace(0.0, 0.1, 21)
    time = np.linspace(0.0, 5.0, 11)
    temperature = np.array([
        300.0 + 10.0 * np.exp(-((x - 0.05) ** 2) / (0.001 + 0.0001 * t))
        for t in time
    ])

    residual = calculate_residual(
        temperature, x, time,
        density=7800.0,
        specific_heat=500.0,
        thermal_conductivity=45.0,
    )
    print("AeroTwin heat-equation residual smoke test")
    print("Residual shape:", residual.shape)
    print("Mean absolute residual:", float(np.mean(np.abs(residual))))
    print("Synthetic example only; this is not a model-accuracy result.")


if __name__ == "__main__":
    main()
