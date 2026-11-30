"""Mechanical, geometric and solver regressions for the interactive showcase."""

import numpy as np
from scipy.sparse.linalg import spsolve

from cases import bridge, torsion_tower
from forcegrow import config
from forcegrow.fem.grid import Grid, SOLID, VOID
from forcegrow.fem.pcg import PCGState
from forcegrow.geom.case import rasterize
from forcegrow.geom.mesh_post import Mesh, _respect_clearance, is_watertight, refined_density, signed_volume
from forcegrow.geom.sdf import box
from forcegrow.viz.principal_stress import principal_stress_directions, streamlines_to_tubes
from tests.test_operator import assembled_stiffness


def test_passive_clearance_and_lattice() -> None:
    """Require clear road cells, crown headroom and angular openings at the waist."""
    mask, _, _ = rasterize(bridge.build_showcase())
    assert np.all(mask[:, 17:30, 4:16] == VOID)
    assert np.all(mask[:, 57:, :] == VOID)
    assert not np.any(mask[:, 17:, :] == SOLID)
    assert np.all(mask[:, 15:17, :] == SOLID)
    studio_mask, _, _ = rasterize(bridge.build_showcase(0.60))
    assert np.all(studio_mask[:, 8:10, :] == SOLID)
    weights = bridge.initial_arch_density(bridge.build_showcase(0.60))
    assert weights[36, 30, 1] > weights[36, 20, 6]
    tower = torsion_tower.build()
    mask, _, _ = rasterize(tower)
    shell = mask[:, 35, :]
    assert np.any(shell == SOLID)
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    x = np.floor(22 + 10.78 * np.cos(theta)).astype(int)
    z = np.floor(22 + 10.78 * np.sin(theta)).astype(int)
    assert np.mean(shell[x, z] == VOID) > 0.10


def test_passive_refinement_and_principal_radius() -> None:
    """Check passive constraints, stress degeneracy and square-root tube scaling."""
    rho = np.full((3, 3, 3), 0.5, dtype=np.float32)
    mask = np.zeros_like(rho, dtype=int)
    mask[0], mask[-1] = SOLID, VOID
    fine = refined_density(rho, mask, 2)
    assert np.all(fine[:2] == 1) and np.all(fine[-2:] == 0)
    sigma = np.zeros((*rho.shape, 6))
    sigma[..., :3] = 3
    _, _, _, direction = principal_stress_directions(sigma, rho)
    assert not np.any(direction)
    line = np.array([[0.5, 1.5, 1.5], [1.5, 1.5, 1.5], [2.5, 1.5, 1.5]])
    mag = np.ones_like(rho)
    mag[-1] = 4
    mesh = streamlines_to_tubes([line], magnitude=mag, reference=4)
    assert np.isclose(np.linalg.norm(mesh.vertices[16] - line[-1]),
                      2 * np.linalg.norm(mesh.vertices[0] - line[0]))
    assert is_watertight(mesh) and signed_volume(mesh) > 0


def test_gmg_odd_grid_matches_direct_reference() -> None:
    """Verify a heterogeneous odd grid with asymmetric component constraints."""
    config.init("cpu", "f64")
    grid = Grid(7, 5, 3)
    rho = np.random.default_rng(4).uniform(0.3, 1, grid.element_shape)
    grid.rho_phys.from_numpy(rho)
    free = np.ones((*grid.node_shape, 3))
    free[0] = 0
    free[3, 1, 2, 1] = 0
    grid.free.from_numpy(free)
    grid.f[7, 3, 2] = (0, -1, 0)
    dofs = free.ravel().astype(bool)
    kff = assembled_stiffness(grid, rho)[dofs][:, dofs]
    ref = spsolve(kff, grid.f.to_numpy().ravel()[dofs])
    solver = PCGState(grid, tol=1e-9, preconditioner="gmg")
    assert solver.solve()[0]
    actual = grid.u.to_numpy().ravel()
    assert np.all(actual[~dofs] == 0)
    assert np.linalg.norm(actual[dofs] - ref) < 1e-7 * np.linalg.norm(ref)


def test_calibrated_mesh_uses_physical_volume() -> None:
    """Include the gray material and verify the final smoothed, welded mesh."""
    from scripts.run_case import export_density_mesh

    config.init("cpu", "f64")
    grid = Grid(9, 8, 6)
    x, y, z = np.indices(grid.element_shape)
    density = np.exp(-((x - 4) ** 2 + (y - 3) ** 2 + (z - 3) ** 2) / 8)
    mask = np.zeros_like(x)
    mask[:2], mask[-1] = SOLID, VOID
    density[mask == SOLID], density[mask == VOID] = 1, 0
    grid.rho_phys.from_numpy(density)
    metrics = {}
    mesh = export_density_mesh(grid.rho_phys, [], 3, mask=mask, metrics=metrics)
    assert 0 < metrics["iso"] < 1
    assert is_watertight(mesh)
    assert abs(signed_volume(mesh) / density.sum() - 1) < 0.005

def test_road_clearance_keeps_whole_triangle_outside() -> None:
    """Three exterior vertices may still have a face that cuts into the road."""
    vertices = np.array([[4, 16.99, 15.5], [4.5, 16.99, 15.5], [4, 17.05, 16]])
    mesh = Mesh(vertices, np.array([[0, 1, 2]]))
    road = box((0, 17, 4), (120, 30, 16))
    assert road(vertices.mean(axis=0)) < 0
    constrained = _respect_clearance(mesh, [road])
    assert np.max(constrained.vertices[:, 1]) == 17


def test_studio_bridge_offset_retains_deck_and_wind_load() -> None:
    """The right-side button redistributes a quarter of the deck load inside the span."""
    from forcegrow.ui.studio import PRESETS, StudioSession

    config.init("cpu", "f32")
    session = StudioSession(PRESETS[0])
    original = session.grid.f.to_numpy()
    assert session.quick_load_preset("right")
    field = session.grid.f.to_numpy()
    np.testing.assert_array_equal(field[..., 2], original[..., 2])
    np.testing.assert_allclose(field.sum(axis=(0, 1, 2), dtype=float),
                               original.sum(axis=(0, 1, 2), dtype=float), atol=1e-6)
    local = field[..., 1] - 0.75 * original[..., 1]
    np.testing.assert_allclose(local.sum(), -0.25, atol=1e-6)
    x = np.where(local < -1e-6)[0]
    assert session.case.res[0] * 0.50 < x.min() <= x.max() < session.case.res[0] * 0.71
    assert session.load.multi_arrow_count == 60
    assert session.quick_load_preset("distributed")
    np.testing.assert_array_equal(session.grid.f.to_numpy(), original)
