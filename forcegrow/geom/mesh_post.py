"""Weld, measure and smooth triangle meshes on the CPU."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from forcegrow.geom.marching_cubes import TriangleSoup
from forcegrow.geom.sdf import SDF


@dataclass(frozen=True)
class Mesh:
    """Indexed triangle mesh, with positions in grid units."""

    vertices: np.ndarray  # (vertex, xyz)
    faces: np.ndarray  # (triangle, corner)


def _compact(vertices: np.ndarray, faces: np.ndarray) -> Mesh:
    used, indices = np.unique(faces.ravel(), return_inverse=True)
    return Mesh(vertices[used], indices.reshape(-1, 3))


def weld(surface: TriangleSoup) -> Mesh:
    """Merge equal edge IDs and coincident grid corners, then remove degenerate faces."""
    _, first, indices = np.unique(
        surface.edge_ids.ravel(), return_index=True, return_inverse=True,
    )
    vertices = surface.vertices.reshape(-1, 3)[first]
    faces = indices.reshape(-1, 3)
    # At an exact isovalue, distinct intersected edges can meet at one node.
    _, coincident, remap = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    if len(coincident) != len(vertices):
        vertices = vertices[coincident]
        faces = remap[faces]
    a, b, c = vertices[faces].transpose(1, 0, 2)
    valid = np.any(np.cross(b - a, c - a) != 0, axis=1)
    return _compact(vertices, faces[valid])


def _edges(faces: np.ndarray) -> np.ndarray:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.sort(edges, axis=1)


def _adjacency(mesh: Mesh) -> csr_matrix:
    edges = np.unique(_edges(mesh.faces), axis=0)
    a, b = edges.T
    source = np.concatenate((a, b))
    target = np.concatenate((b, a))
    size = len(mesh.vertices)
    return csr_matrix((np.ones(len(source)), (source, target)), shape=(size, size))


def keep_largest_component(mesh: Mesh) -> Mesh:
    """Keep the connected vertex component with the most triangles."""
    if not len(mesh.faces):
        return _compact(mesh.vertices, mesh.faces)
    _, labels = connected_components(_adjacency(mesh), directed=False)
    face_labels = labels[mesh.faces[:, 0]]
    largest = np.bincount(face_labels).argmax()
    return _compact(mesh.vertices, mesh.faces[face_labels == largest])


def fixed_vertex_mask(
    vertices: np.ndarray, solid_regions: Sequence[SDF], *, h: float = 1.0,
) -> np.ndarray:
    """Identify vertices less than 0.75 cell widths from the solid boundary."""
    if not solid_regions:
        return np.zeros(len(vertices), dtype=bool)
    distance = np.minimum.reduce([region(vertices) for region in solid_regions])
    return np.abs(distance) < 0.75 * h


def taubin_smooth(
    mesh: Mesh,
    *,
    iterations: int = 20,
    lam: float = 0.5,
    mu: float = -0.53,
    locked: np.ndarray | None = None,
) -> Mesh:
    """Apply alternating uniform Laplacian steps; mu=0 gives ordinary smoothing."""
    if iterations < 0:
        raise ValueError("Smoothing iterations must be nonnegative.")
    vertices = mesh.vertices.astype(np.float64, copy=True)
    adjacency = _adjacency(mesh)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    weight = np.divide(1, degree, out=np.zeros_like(degree), where=degree > 0)
    if locked is not None:
        weight[locked] = 0
    weight, degree = weight[:, None], degree[:, None]
    steps = (lam, mu) if mu else (lam,)
    for _ in range(iterations):
        for factor in steps:
            displacement = (adjacency @ vertices - degree * vertices) * weight
            vertices += factor * displacement
    return Mesh(vertices, mesh.faces)


def signed_volume(mesh: Mesh) -> float:
    """Return the oriented enclosed volume of a closed triangle surface."""
    a, b, c = mesh.vertices.astype(np.float64, copy=False)[mesh.faces].transpose(1, 0, 2)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def export_surface(surface: TriangleSoup, solid: Sequence[SDF]) -> Mesh:
    """Weld, select the main component, and smooth with fixed solid boundaries."""
    mesh = keep_largest_component(weld(surface))
    if not len(mesh.faces):
        raise ValueError("No triangles at the 0.5 isosurface.")
    return taubin_smooth(mesh, locked=fixed_vertex_mask(mesh.vertices, solid))


def vertex_normals(mesh: Mesh) -> np.ndarray:
    """Compute normalized area-weighted vertex normals."""
    vertices = mesh.vertices.astype(np.float64, copy=False)
    a, b, c = vertices[mesh.faces].transpose(1, 0, 2)
    normals = np.zeros_like(vertices)
    np.add.at(normals, mesh.faces.ravel(), np.repeat(np.cross(b - a, c - a), 3, axis=0))
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, length, out=normals, where=length > 0)


def is_watertight(mesh: Mesh) -> bool:
    """Check that every undirected edge belongs to exactly two triangles."""
    if not len(mesh.faces):
        return False
    _, counts = np.unique(_edges(mesh.faces), axis=0, return_counts=True)
    return bool(np.all(counts == 2))
