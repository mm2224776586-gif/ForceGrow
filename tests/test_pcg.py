"""Acceptance tests for the resumable Jacobi-PCG solver."""

import numpy as np
from scipy.sparse.linalg import spsolve

from forcegrow import config
from forcegrow.fem.grid import Grid
from forcegrow.fem.pcg import PCGState
from tests.test_operator import assembled_stiffness


def test_pcg_matches_sparse_solution_across_batches() -> None:
    """Compare the resumed CPU solution to a direct solution with fixed DOFs."""
    config.init("cpu", "f64")
    grid = Grid(6, 3, 3)
    rng = np.random.default_rng(2026)
    rho = rng.uniform(0.25, 0.85, size=grid.element_shape)
    free = np.ones((*grid.node_shape, 3), dtype=bool)
    free[0] = False
    free[-1, -1, -1, 0] = False

    load = np.zeros(free.shape)
    load[-1, 0, :, 1] = -1
    load[0, 1, 1, 0] = 42  # This fixed DOF must not enter the solve or residual norm.
    grid.f.from_numpy(load)
    grid.rho_phys.from_numpy(rho)
    grid.free.from_numpy(free.astype(np.float64))
    grid.u.from_numpy(rng.normal(scale=0.01, size=free.shape))
    K = assembled_stiffness(grid, rho)
    free_dofs = free.ravel()
    K_ff = K[free_dofs, :][:, free_dofs]
    load_f = load.ravel()[free_dofs]
    reference = spsolve(K_ff, load_f)

    state = PCGState(grid, tol=1e-10)
    state.start()
    assert np.all(grid.u.to_numpy()[~free] == 0)
    assert state.iterate(7) == (False, 7)
    while not state.converged and state.iterations < state.max_iter:
        state.iterate(7)

    result = grid.u.to_numpy()
    actual = result[free]
    solution_error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    residual = np.linalg.norm(K_ff @ actual - load_f) / np.linalg.norm(load_f)
    print(f"CPU f64 PCG: {state.iterations} iterations, error {solution_error:.3e}, residual {residual:.3e}")
    assert state.converged
    assert solution_error < 1e-6
    assert residual <= state.tol
    assert np.all(result[~free] == 0)
    assert state.solve() == (True, 0)


def test_pcg_zero_load_and_iteration_limit() -> None:
    """Handle a zero RHS from a warm start and a capped nonconverged solve."""
    config.init("cpu", "f64")
    grid = Grid(3, 2, 2)
    free = np.ones((*grid.node_shape, 3))
    free[0] = 0
    grid.free.from_numpy(free)
    grid.rho_phys.fill(0.3)
    grid.u.fill(1)
    state = PCGState(grid, tol=1e-10, max_iter=1)
    assert state.solve() == (True, 0)
    assert state.relative_residual == 0
    assert np.all(grid.u.to_numpy() == 0)

    grid.f[3, 0, 0] = [0, -1, 0]
    assert state.solve() == (False, 1)
    assert state.relative_residual > state.tol
    assert state.iterate(10) == (False, 1)
