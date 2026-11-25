"""Finite-difference verification of the full SIMP and filter derivative."""

import numpy as np
from scipy.sparse.linalg import spsolve

from forcegrow import config
from forcegrow.fem.grid import DESIGN, SOLID, VOID, Grid
from forcegrow.fem.pcg import PCGState
from forcegrow.opt.filter import DensityFilter
from forcegrow.opt.simp import compliance_and_sensitivities
from tests.test_operator import assembled_stiffness


def test_simp_design_sensitivities_match_finite_differences() -> None:
    """Compare ten design derivatives to central differences of f dot u."""
    config.init("cpu", "f64")
    grid = Grid(6, 3, 3)
    density_filter = DensityFilter(grid)
    rng = np.random.default_rng(2026)
    rho = rng.uniform(0.3, 0.75, grid.element_shape)
    mask = np.zeros(grid.element_shape, dtype=np.int32)
    mask[0] = SOLID
    mask[3, 1, 1] = VOID
    rho[mask == SOLID] = 1
    rho[mask == VOID] = 0

    free = np.ones((*grid.node_shape, 3), dtype=bool)
    free[0] = False
    load = np.zeros(free.shape)
    load[-1, 0, :, 1] = -1.0
    grid.free.from_numpy(free.astype(np.float64))
    grid.f.from_numpy(load)
    grid.mask.from_numpy(mask)
    grid.rho.from_numpy(rho)
    density_filter.apply()

    solver = PCGState(grid, tol=1e-12, check_every=5)
    converged, _ = solver.solve()
    assert converged
    compliance = compliance_and_sensitivities(grid)
    work = np.vdot(load, grid.u.to_numpy())
    work_error = abs(compliance - work) / abs(work)
    assert work_error < 1e-10
    assert np.all(grid.dc.to_numpy()[mask != DESIGN] == 0)
    np.testing.assert_array_equal(grid.dv.to_numpy(), mask == DESIGN)
    density_filter.backpropagate()
    derivatives = grid.dc.to_numpy().ravel()

    free_dofs = free.ravel()
    load_f = load.ravel()[free_dofs]

    def reference_cost(candidate: np.ndarray) -> float:
        grid.rho.from_numpy(candidate)
        density_filter.apply()
        K = assembled_stiffness(grid, grid.rho_phys.to_numpy())
        displacement = spsolve(K[free_dofs, :][:, free_dofs], load_f)
        return float(load_f @ displacement)

    errors = []
    step = 1e-6
    selected = rng.choice(np.flatnonzero(mask.ravel() == DESIGN), 10, replace=False)
    for index in selected:
        plus = rho.copy()
        minus = rho.copy()
        plus.flat[index] += step
        minus.flat[index] -= step
        numeric = (reference_cost(plus) - reference_cost(minus)) / (2 * step)
        errors.append(abs(derivatives[index] - numeric) / abs(numeric))

    print(f"compliance vs f dot u relative error: {work_error:.3e}")
    print(f"maximum finite-difference relative error across 10 cells: {max(errors):.3e}")
    assert max(errors) < 1e-4
