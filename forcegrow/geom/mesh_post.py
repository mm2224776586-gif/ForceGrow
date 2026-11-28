"""Weld, measure and smooth triangle meshes on the CPU."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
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


def refined_density(density: np.ndarray, mask: np.ndarray, factor: int) -> np.ndarray:
    """Smooth in cell units, then restore the exact passive subcell values."""
    from forcegrow.fem.grid import SOLID, VOID

    if density.shape != mask.shape or factor < 2:
        raise ValueError("Expected a matching passive mask and at least 2x refinement.")
    fine = zoom(density, factor, order=1, mode="nearest", grid_mode=True)
    fine = gaussian_filter(fine, sigma=0.50 * factor, mode="nearest")
    parent = zoom(mask, factor, order=0, mode="nearest", grid_mode=True)
    fine[parent == SOLID] = 1
    fine[parent == VOID] = 0
    return fine


def _feature_locks(mesh: Mesh, solid: Sequence[SDF]) -> np.ndarray:
    """Pin creases within one cell of an installation surface as well as the face."""
    locked = fixed_vertex_mask(mesh.vertices, solid)
    if not solid:
        return locked
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    edges = _edges(mesh.faces)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    pairs = np.flatnonzero(np.all(edges[order[1:]] == edges[order[:-1]], axis=1))
    first, second = order[pairs], order[pairs + 1]
    cosine = np.sum(normals[first % len(normals)] * normals[second % len(normals)], axis=1)
    crease = np.unique(edges[first[cosine < np.cos(np.deg2rad(40))]])
    if crease.size:
        locked[crease] |= fixed_vertex_mask(mesh.vertices[crease], solid, h=1.6)
    return locked


def _respect_clearance(mesh: Mesh, void: Sequence[SDF]) -> Mesh:
    """Return vertices inside an analytic clearance to its boundary in grid units."""
    vertices = mesh.vertices.copy()
    for region in void:
        bounds = getattr(region, "bounds", None)
        if bounds is not None:
            lo, hi = bounds
            # A triangle can cut across a box corner with all its vertices outside.
            # Put each overlapping triangle on one common exterior half-space.
            tri = vertices[mesh.faces]
            low = tri.min(axis=1)
            high = tri.max(axis=1)
            overlaps = np.all((low < hi) & (high > lo), axis=1)
            faces = mesh.faces[overlaps]
            shift = np.column_stack((high[overlaps] - lo, hi - low[overlaps]))
            planes = np.argmin(shift, axis=1)
            for axis in range(3):
                lower = np.unique(faces[planes == axis])
                upper = np.unique(faces[planes == axis + 3])
                vertices[lower, axis] = np.minimum(vertices[lower, axis], lo[axis])
                vertices[upper, axis] = np.maximum(vertices[upper, axis], hi[axis])
            continue
        distance = region(vertices)
        inside = distance < 0
        if not np.any(inside):
            continue
        points = vertices[inside]
        step = 1e-4 * np.eye(3)
        gradient = np.column_stack([(region(points + d) - region(points - d)) / 2e-4 for d in step])
        length = np.einsum("ij,ij->i", gradient, gradient)
        if np.any(length < 1e-10):
            raise ValueError("Undefined normal inside a prescribed clearance.")
        vertices[inside] -= ((distance[inside] - 1e-7) / length)[:, None] * gradient
    return Mesh(vertices, mesh.faces)


def calibrated_surface(
    extract: Callable[[float], TriangleSoup], target: float, solid: Sequence[SDF], factor: int,
    void: Sequence[SDF] = (),
) -> tuple[Mesh, float]:
    """Bisect on the volume of the final mesh, including all disconnected material."""
    if target <= 0:
        raise ValueError("A positive finite-element volume is required.")
    lo, hi = 0.0, 1.0
    for _ in range(22):
        iso = (lo + hi) / 2
        mesh = weld(extract(iso))
        if not len(mesh.faces):
            hi = iso
            continue
        mesh = Mesh(mesh.vertices / factor, mesh.faces)
        locked = _feature_locks(mesh, solid)
        mesh = taubin_smooth(mesh, iterations=8, locked=locked)
        if void:
            mesh = _respect_clearance(mesh, void)
        volume = signed_volume(mesh)
        if abs(volume / target - 1) < 0.005 and is_watertight(mesh):
            return mesh, iso
        if volume > target:
            lo = iso
        else:
            hi = iso
    raise ValueError(f"No watertight isosurface within 0.5% of {target:g} at {factor}x.")
