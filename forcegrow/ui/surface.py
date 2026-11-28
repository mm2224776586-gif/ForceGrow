"""Indexed GGUI surface buffers shared by the density and stress views."""

from collections.abc import Sequence

from dataclasses import replace

import numpy as np
import taichi as ti

from forcegrow.geom.marching_cubes import TriangleSoup
from forcegrow.geom.mesh_post import (
    Mesh,
    fixed_vertex_mask,
    keep_largest_component,
    taubin_smooth,
    vertex_normals,
    weld,
)
from forcegrow.geom.sdf import SDF
from forcegrow.viz.colormap import stress_colors


def _interpolate_nodal_displacement(vertices: np.ndarray, u_nodal: np.ndarray) -> np.ndarray:
    """Trilinearly interpolate nodal displacement field (nx+1, ny+1, nz+1, 3) onto vertices."""
    shape = np.asarray(u_nodal.shape[:3], dtype=np.intp)
    limit = np.maximum(shape - 1, 0).astype(np.float32)
    pos = np.clip(vertices.astype(np.float32), 0.0, limit)
    base = np.minimum(np.floor(pos).astype(np.intp), shape - 1)
    nxt = np.minimum(base + 1, shape - 1)
    frac = pos - base
    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]
    disp = np.zeros((len(vertices), 3), dtype=np.float32)
    for dx, wx in ((0, 1.0 - fx), (1, fx)):
        ix = nxt[:, 0] if dx else base[:, 0]
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            iy = nxt[:, 1] if dy else base[:, 1]
            wxy = wx * wy
            for dz, wz in ((0, 1.0 - fz), (1, fz)):
                iz = nxt[:, 2] if dz else base[:, 2]
                disp += (wxy * wz)[:, None] * u_nodal[ix, iy, iz]
    return disp


class SurfaceDisplay:
    """Upload welded vertices, area-weighted normals and colors on mesh changes."""

    def __init__(self) -> None:
        self.vertices = self.normals = self.colors = self.indices = None
        self.vertex_capacity = self.index_capacity = self.count = self.vertex_count = 0

    def update(
        self,
        surface: TriangleSoup,
        solid_regions: Sequence[SDF],
        stress: tuple[np.ndarray, float] | None = None,
        *,
        density: np.ndarray | None = None,
        smooth_iters: int = 0,
        drop_crumbs: bool = False,
        displacement: tuple[np.ndarray, float] | None = None,
        slice_z: float | None = None,
        cmap: str = "viridis",
        active_color: tuple[float, float, float] = (.14, .78, .75),
        passive_color: tuple[float, float, float] = (.46, .50, .54),
    ) -> None:
        """Prepare a smooth indexed mesh and keep passive geometry visually distinct."""
        mesh = weld(surface)
        if drop_crumbs and len(mesh.faces):
            mesh = keep_largest_component(mesh)
        if not len(mesh.faces):
            self.count = self.vertex_count = 0
            return
        locked = fixed_vertex_mask(mesh.vertices, solid_regions)
        if smooth_iters > 0:
            mesh = taubin_smooth(mesh, iterations=smooth_iters, locked=locked)
        if slice_z is not None and len(mesh.faces):
            tri_z = mesh.vertices[mesh.faces, 2].mean(axis=1)
            kept = tri_z <= slice_z
            if np.any(kept):
                mesh = replace(mesh, faces=mesh.faces[kept])
        if stress is not None:
            colors = stress_colors(
                mesh.vertices, *stress, smooth=True, density=density, cmap=cmap,
            )
        else:
            colors = np.broadcast_to(active_color, mesh.vertices.shape).astype(np.float32).copy()
        colors[locked] = passive_color

        render_mesh = mesh
        if displacement is not None:
            u_nodal, scale = displacement
            if scale > 0:
                warped = mesh.vertices + scale * _interpolate_nodal_displacement(mesh.vertices, u_nodal)
                render_mesh = Mesh(warped, mesh.faces)

        self.upload(render_mesh, colors)

    def upload(self, mesh: Mesh, colors: np.ndarray) -> None:
        """Upload an indexed mesh with per-vertex color, reusing GPU buffers."""
        self.count, self.vertex_count = mesh.faces.size, len(mesh.vertices)
        if not self.count:
            return
        if self.vertex_count > self.vertex_capacity:
            self.vertex_capacity = 1 << (self.vertex_count - 1).bit_length()
            self.vertices, self.normals, self.colors = (
                ti.Vector.field(3, ti.f32, shape=self.vertex_capacity) for _ in range(3)
            )
        if self.count > self.index_capacity:
            self.index_capacity = 1 << (self.count - 1).bit_length()
            self.indices = ti.field(ti.i32, shape=self.index_capacity)
        for field, values in (
            (self.vertices, mesh.vertices.astype(np.float32, copy=False)),
            (self.normals, vertex_normals(mesh).astype(np.float32, copy=False)),
            (self.colors, colors),
        ):
            buffer = np.zeros((self.vertex_capacity, 3), dtype=np.float32)
            buffer[:self.vertex_count] = values
            field.from_numpy(buffer)
        indices = np.zeros(self.index_capacity, dtype=np.int32)
        indices[:self.count] = mesh.faces.ravel()
        self.indices.from_numpy(indices)

    def draw(self, scene: ti.ui.Scene) -> None:
        """Submit the active index and vertex ranges to GGUI."""
        if self.count:
            scene.mesh(self.vertices, indices=self.indices, normals=self.normals,
                       per_vertex_color=self.colors, vertex_count=self.vertex_count,
                       index_count=self.count)
