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


def test_heaviside_projection_chain_rule_matches_finite_difference() -> None:
    """Verify exact sensitivity chain-rule through cone filter + smooth Heaviside projection."""
    config.init("cpu", "f64")
    grid = Grid(5, 4, 3)
    rng = np.random.default_rng(42)
    mask = np.zeros(grid.element_shape, dtype=np.int32)
    mask[0, :, 0] = 1
    mask[4, 2:, 2] = 2
    grid.mask.from_numpy(mask)

    filt = DensityFilter(grid, rmin=1.6, beta=6.0, eta=0.5)
    rho0 = rng.uniform(0.2, 0.8, grid.element_shape)
    weights = rng.uniform(0.3, 1.5, grid.element_shape)

    grid.rho.from_numpy(rho0)
    filt.apply()
    phys0 = grid.rho_phys.to_numpy()
    assert np.all(phys0[mask == 1] == 1.0)
    assert np.all(phys0[mask == 2] == 0.0)

    grid.dc.from_numpy(weights)
    grid.dv.from_numpy(np.ones_like(weights))
    filt.backpropagate()
    analytic_dc = grid.dc.to_numpy()
    analytic_dv = grid.dv.to_numpy()

    eps = 1e-6
    for idx in ((1, 1, 1), (2, 2, 1), (3, 0, 2), (2, 3, 0)):
        plus = rho0.copy()
        plus[idx] += eps
        grid.rho.from_numpy(plus)
        filt.apply()
        p_plus = grid.rho_phys.to_numpy()

        minus = rho0.copy()
        minus[idx] -= eps
        grid.rho.from_numpy(minus)
        filt.apply()
        p_minus = grid.rho_phys.to_numpy()

        fd_dc = np.sum(weights * (p_plus - p_minus)) / (2 * eps)
        fd_dv = np.sum((p_plus - p_minus)[mask == 0]) / (2 * eps)
        assert abs(analytic_dc[idx] - fd_dc) / max(1e-12, abs(fd_dc)) < 1e-7
        assert abs(analytic_dv[idx] - fd_dv) / max(1e-12, abs(fd_dv)) < 1e-7
