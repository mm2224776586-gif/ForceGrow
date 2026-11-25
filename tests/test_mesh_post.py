"""Acceptance tests for welding, smoothing, and boundary preservation."""

import numpy as np

from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes, TriangleSoup
from forcegrow.geom.mesh_post import (
    Mesh, fixed_vertex_mask, is_watertight, keep_largest_component, signed_volume,
    taubin_smooth, vertex_normals, weld,
)
from forcegrow.geom.sdf import box, sphere


_CENTER = np.array([32.2, 31.9, 32.1])


def _noisy_sphere() -> Mesh:
    # Use the same sampled sphere as the GPU extraction acceptance.
    config.init()
    points = np.indices((65, 65, 65)).reshape(3, -1).T
    values = sphere(tuple(_CENTER), 19.374)(points).reshape(65, 65, 65)
    mesh = weld(MarchingCubes((64, 64, 64)).from_sdf(values))
    noise = np.random.default_rng(2026).uniform(-0.018, 0.018, len(mesh.vertices))
    positions = _CENTER + (mesh.vertices - _CENTER) * (1 + noise[:, None])
    return Mesh(positions, mesh.faces)

def test_smoothing_volume_and_locked_vertices() -> None:
    """Compare 20 rounds of Taubin and ordinary uniform Laplacian smoothing."""
    mesh = _noisy_sphere()
    original = signed_volume(mesh)
    taubin = taubin_smooth(mesh)
    laplacian = taubin_smooth(mesh, mu=0)
    taubin_error = abs(signed_volume(taubin) / original - 1)
    laplacian_loss = 1 - signed_volume(laplacian) / original
    assert original > 0 and is_watertight(taubin)
    print(f"Taubin volume change {taubin_error:.6%}; Laplacian volume loss {laplacian_loss:.6%}")
    assert taubin_error < 0.01
    assert laplacian_loss > 0.03

    solid = box((0, 0, 0), (16, 65, 65))
    locked = fixed_vertex_mask(mesh.vertices, [solid])
    assert np.any(locked) and not np.all(locked)
    result = taubin_smooth(mesh, locked=locked)
    np.testing.assert_array_equal(result.vertices[locked], mesh.vertices[locked])
    assert np.any(result.vertices[~locked] != mesh.vertices[~locked])
    normal = vertex_normals(taubin)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-12)
    assert np.all(np.einsum("ij,ij->i", normal, taubin.vertices - _CENTER) > 0)


def test_weld_and_keep_largest_component() -> None:
    """Drop repeated-index faces and retain a closed tetrahedron over a stray face."""
    vertices = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                         (3, 0, 0), (4, 0, 0), (3, 1, 0)], dtype=np.float32)
    faces = np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3),
                      (4, 5, 6), (0, 0, 1)])
    soup = TriangleSoup(vertices[faces], np.zeros((len(faces), 3)), 7 + 3 * faces)
    mesh = weld(soup)
    assert mesh.faces.shape == (5, 3)
    assert not is_watertight(mesh)
    largest = keep_largest_component(mesh)
    assert largest.vertices.shape == (4, 3)
    assert largest.faces.shape == (4, 3)
    assert is_watertight(largest)
    assert signed_volume(largest) == 1 / 6


def test_weld_joins_distinct_edges_meeting_at_an_isovalue_node() -> None:
    """Close a sampled sphere whose surface passes through exact grid nodes."""
    config.init()
    points = np.indices((9, 9, 9)).reshape(3, -1).T
    values = sphere((4, 4, 4), 3)(points).reshape(9, 9, 9)
    surface = MarchingCubes((8, 8, 8)).from_sdf(values)
    mesh = weld(surface)
    assert is_watertight(mesh)
    assert signed_volume(mesh) > 0
