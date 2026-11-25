"""Verify normalization, passive cells and the density filter's adjoint."""

import numpy as np

from forcegrow import config
from forcegrow.fem.grid import Grid
from forcegrow.opt.filter import DensityFilter


def test_filter_preserves_constant_field_at_boundaries() -> None:
    """A constant stays constant, even when the cone is clipped by the grid."""
    config.init("cpu", "f64")
    grid = Grid(6, 4, 3)
    density_filter = DensityFilter(grid)
    grid.rho.fill(0.37)
    density_filter.apply()

    error = np.max(np.abs(grid.rho_phys.to_numpy() - 0.37))
    print(f"constant field maximum error: {error:.3e}")
    assert error < 1e-12


def test_density_filter_transpose_with_passive_cells() -> None:
    """Check the affine filter's linear part and both gradients on a masked grid."""
    config.init("cpu", "f64")
    grid = Grid(6, 4, 3)
    density_filter = DensityFilter(grid)
    rng = np.random.default_rng(2026)
    mask = np.zeros(grid.element_shape, dtype=np.int32)
    mask[1, :, 0] = 1
    mask[4, 1:, 1] = 2
    grid.mask.from_numpy(mask)

    density_filter.apply()
    baseline = grid.rho_phys.to_numpy()
    x = rng.uniform(0.15, 0.85, grid.element_shape)
    grid.rho.from_numpy(x)
    density_filter.apply()
    physical = grid.rho_phys.to_numpy()

    assert np.all(physical[mask == 1] == 1)
    assert np.all(physical[mask == 2] == 0)
    fx = physical - baseline

    y_cost = rng.uniform(0.1, 1.0, grid.element_shape)
    y_volume = rng.uniform(0.1, 1.0, grid.element_shape)
    grid.dc.from_numpy(y_cost)
    grid.dv.from_numpy(y_volume)
    density_filter.backpropagate()

    for label, y, transpose_y in (
        ("dc", y_cost, grid.dc.to_numpy()),
        ("dv", y_volume, grid.dv.to_numpy()),
    ):
        assert np.all(transpose_y[mask != 0] == 0)
        left = np.vdot(fx, y)
        right = np.vdot(x, transpose_y)
        error = abs(left - right) / abs(left)
        print(f"{label} adjoint relative error: {error:.3e}")
        assert error < 1e-10
