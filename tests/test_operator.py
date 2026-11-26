"""Compare Taichi's matrix-free operator with an assembled SciPy reference."""

import numpy as np
import pytest
import taichi as ti
from scipy import sparse

from forcegrow import config
from forcegrow.fem.grid import Grid
from forcegrow.fem.hex8 import hex8_k0
from forcegrow.fem.operator import build_diag, element_energy, matvec
from forcegrow.fem.residual import ResidualOperator


def element_dofs(grid: Grid) -> np.ndarray:
    """Map each element's 24 local DOFs to the flattened node field."""
    offsets = np.array([(n % 2, n // 2 % 2, n // 4) for n in range(8)])
    cells = np.indices(grid.element_shape).reshape(3, -1).T
    nodes = cells[:, None, :] + offsets[None, :, :]
    node_ids = np.ravel_multi_index(tuple(np.moveaxis(nodes, -1, 0)), grid.node_shape)
    return (3 * node_ids[..., None] + np.arange(3)).reshape(-1, 24)


def assembled_stiffness(grid: Grid, rho_phys: np.ndarray) -> sparse.csr_matrix:
    """Assemble the reference stiffness independently of the Taichi kernels."""
    dofs = element_dofs(grid)
    count = int(np.prod(grid.node_shape)) * 3
    young = config.EMIN + rho_phys.ravel().astype(np.float64) ** config.PENAL * (
        config.E0 - config.EMIN
    )
    entries = young[:, None, None] * hex8_k0()[None, :, :]
    rows = np.broadcast_to(dofs[:, :, None], entries.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], entries.shape).ravel()
    return sparse.coo_matrix((entries.ravel(), (rows, cols)), shape=(count, count)).tocsr()


@pytest.mark.parametrize("arch,precision,limit", [("cpu", "f64", 1e-12), ("cuda", "f32", 1e-5)])
def test_operator_matches_sparse_reference(arch: str, precision: str, limit: float) -> None:
    """Compare masked stiffness products, Jacobi diagonals and cell energies."""
    config.init(arch, precision)
    grid = Grid(10, 5, 4)
    dtype = np.float64 if precision == "f64" else np.float32
    rng = np.random.default_rng(2026)
    rho = rng.uniform(0.05, 0.95, size=grid.element_shape).astype(dtype)
    free = rng.random((*grid.node_shape, 3)) > 0.2
    x = rng.normal(size=free.shape).astype(dtype) * free
    grid.rho_phys.from_numpy(rho)
    grid.free.from_numpy(free.astype(dtype))
    grid.u.from_numpy(x)

    K = assembled_stiffness(grid, rho)
    is_free = free.ravel()
    expected = np.zeros(is_free.size)
    expected[is_free] = K[is_free, :][:, is_free] @ x.ravel()[is_free]
    expected_diag = np.where(is_free, K.diagonal(), 1.0)
    local_x = x.ravel()[element_dofs(grid)].astype(np.float64)
    expected_energy = np.einsum("ei,ij,ej->e", local_x, hex8_k0(), local_x)

    matvec(grid, grid.u, grid.Ap)
    build_diag(grid)
    element_energy(grid)
    actual = grid.Ap.to_numpy().ravel()
    diagonal = grid.diag.to_numpy().ravel()
    cell_energy = grid.ce.to_numpy().ravel()
    assert np.all(actual[~is_free] == 0)
    assert np.all(diagonal[~is_free] == 1)
    comparisons = (
        ("Kx", actual, expected),
        ("diag", diagonal, expected_diag),
        ("ce", cell_energy, expected_energy),
    )
    for name, result, reference in comparisons:
        error = np.linalg.norm(result - reference) / np.linalg.norm(reference)
        print(f"{arch}/{precision} {name} relative error: {error:.3e}")
        assert error < limit


def test_true_residual_with_small_strains_on_cuda() -> None:
    """Resolve small elastic forces superimposed on a large rigid displacement."""
    config.init("cuda", "f32")
    grid = Grid(8, 4, 3)
    grid.rho_phys.fill(1)
    x, y, z = np.indices(grid.node_shape, dtype=np.float64)
    rigid = np.stack((100 - y, 50 + x, 0 * z), axis=-1)
    u = rigid + np.random.default_rng(73).normal(0, 1e-5, rigid.shape)
    high = u.astype(np.float32)
    grid.u.from_numpy(high)
    correction = ti.Vector.field(3, ti.f32, shape=grid.node_shape)
    correction.from_numpy((u - high).astype(np.float32))
    ResidualOperator(grid).apply(correction, config.EMIN, config.PENAL)
    reference = assembled_stiffness(grid, grid.rho_phys.to_numpy()) @ u.ravel()
    error = np.linalg.norm(grid.Ap.to_numpy().ravel() - reference) / np.linalg.norm(reference)
    assert error < 1e-5
