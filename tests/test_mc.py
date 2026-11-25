"""Check GPU Marching Cubes against a reference and inspect welded topology."""

import numpy as np
import pytest
import taichi as ti
from skimage.measure import marching_cubes, mesh_surface_area

from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes, TriangleSoup
from forcegrow.geom.sdf import sphere


def _weld(surface: TriangleSoup) -> tuple[np.ndarray, np.ndarray]:
    _, first, inverse = np.unique(
        surface.edge_ids, return_index=True, return_inverse=True, axis=None,
    )
    vertices = surface.vertices.reshape(-1, 3)[first]
    faces = inverse.reshape(-1, 3)
    np.testing.assert_array_equal(vertices[faces], surface.vertices)
    return vertices, faces


def _volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = vertices.astype(np.float64)[faces].transpose(1, 0, 2)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def _watertight_euler(vertices: np.ndarray, faces: np.ndarray) -> int:
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    welded, incidence = np.unique(edges, axis=0, return_counts=True)
    assert np.all(incidence == 2)
    return len(vertices) - len(welded) + len(faces)


def test_gpu_sphere_matches_scikit_image() -> None:
    """Check surface measures, outward normals, watertightness and Euler number."""
    config.init()
    shape = (64, 64, 64)
    center = np.array([32.2, 31.9, 32.1])
    coords = np.indices((65, 65, 65)).reshape(3, -1).T
    values = sphere(tuple(center), 19.374)(coords).reshape((65, 65, 65)).astype(np.float32)
    surface = MarchingCubes(shape).from_sdf(values)
    vertices, faces = _weld(surface)
    assert _watertight_euler(vertices, faces) == 2
    volume = _volume(vertices, faces)
    assert volume > 0
    radial = surface.vertices.mean(axis=1) - center
    assert np.all(np.einsum("ij,ij->i", radial, surface.normals) > 0)
    np.testing.assert_allclose(np.linalg.norm(surface.normals, axis=1), 1, atol=1e-6)

    ref_vertices, ref_faces, _, _ = marching_cubes(values, level=0, allow_degenerate=False)
    ref_volume = abs(_volume(ref_vertices, ref_faces))
    ref_area = mesh_surface_area(ref_vertices, ref_faces)
    volume_error = abs(volume - ref_volume) / ref_volume
    area_error = abs(mesh_surface_area(vertices, faces) - ref_area) / ref_area
    print(
        f"Sphere: {len(vertices)} vertices, {len(faces)} faces, signed volume {volume:.6f}; "
        f"volume error {volume_error:.3e}; area error {area_error:.3e}"
    )
    assert volume_error < 0.01
    assert area_error < 0.01


def test_density_padding_and_capacity() -> None:
    """Close a fully dense box at its boundary, handle empty and detect overflow."""
    config.init()
    shape = (4, 3, 2)
    density = ti.field(dtype=ti.f32, shape=shape)
    density.fill(1)
    extractor = MarchingCubes(shape)
    vertices, faces = _weld(extractor.from_density(density))
    assert _watertight_euler(vertices, faces) == 2
    assert _volume(vertices, faces) > 0
    np.testing.assert_array_equal(vertices.min(axis=0), [-0.5, -0.5, -0.5])
    np.testing.assert_array_equal(vertices.max(axis=0), [4.5, 3.5, 2.5])

    small_buffer = MarchingCubes(shape, capacity=1)
    with pytest.raises(OverflowError, match="capacity is 1"):
        small_buffer.from_density(density)
    density.fill(0)
    empty = small_buffer.from_density(density)
    assert empty.vertices.shape == (0, 3, 3)
