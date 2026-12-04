"""Unit tests for seamless 3D density-to-architectural-engineering structure reconstruction."""

import numpy as np

from cases import bridge, cantilever
from forcegrow.geom.case import rasterize
from forcegrow.viz.cad_frame import reconstruct_cad_frame


def test_cad_frame_responds_to_real_density_changes() -> None:
    """Verify reconstruction extracts continuous smooth members from real `rho_phys`."""
    case = bridge.build_showcase(0.60)
    mask, free, force = rasterize(case)

    # 1. Uniform unresolved grey field -> only passive deck slab is reconstructed
    rho_uniform = np.where(mask == 1, 1.0, np.where(mask == 2, 0.0, 0.12)).astype(np.float32)
    mesh_u, _, _, _ = reconstruct_cad_frame(rho_uniform, mask, case, free_nodal=free, force_nodal=force)
    assert len(mesh_u.faces) == 12  # Clean 6-quad prism deck

    # 2. Seeded arch + hangers -> extracts continuous smooth arches & straight cables
    weights = bridge.initial_arch_density(case)
    rho_arch = np.where(mask == 1, 1.0, np.where(mask == 2, 0.0, weights)).astype(np.float32)
    mesh_a, norms_a, cols_a, _ = reconstruct_cad_frame(rho_arch, mask, case, free_nodal=free, force_nodal=force)
    assert len(mesh_a.faces) > len(mesh_u.faces) + 200
    assert norms_a.shape == mesh_a.vertices.shape
    assert cols_a.shape == mesh_a.vertices.shape

    # 3. Asymmetric density (left arch cleared) -> reconstructed vertices shift right!
    rho_asym = rho_arch.copy()
    nx = case.res[0]
    rho_asym[: nx // 2, 12:, :] *= 0.05
    mesh_r, _, _, _ = reconstruct_cad_frame(rho_asym, mask, case, free_nodal=free, force_nodal=force)
    upper_a = mesh_a.vertices[mesh_a.vertices[:, 1] > 12.0]
    upper_r = mesh_r.vertices[mesh_r.vertices[:, 1] > 12.0]
    assert float(upper_r[:, 0].mean()) > float(upper_a[:, 0].mean()) + 5.0


def test_cad_frame_works_on_non_bridge_cases() -> None:
    """Verify reconstructor generalizes cleanly to 3D cantilever trusses."""
    case = cantilever.build(scale=0.6)
    mask, free, force = rasterize(case)
    nx, ny, _ = case.res
    ix, iy, _ = np.indices(case.res, dtype=np.float32) + 0.5
    top_chord = iy >= ny - 2.5
    bot_chord = iy <= 2.5
    diag = np.abs(iy - ny * (1.0 - ix / nx)) <= 2.2
    rho = np.where(top_chord | bot_chord | diag, 0.92, 0.02).astype(np.float32)

    mesh, _, _, _ = reconstruct_cad_frame(rho, mask, case, free_nodal=free, force_nodal=force)
    assert len(mesh.faces) >= 80
