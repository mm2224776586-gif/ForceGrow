"""Indexed GGUI surface buffers shared by the density and stress views."""

from collections.abc import Sequence

import numpy as np
import taichi as ti

from forcegrow.geom.marching_cubes import TriangleSoup
from forcegrow.geom.mesh_post import fixed_vertex_mask, vertex_normals, weld
from forcegrow.geom.sdf import SDF
from forcegrow.viz.colormap import stress_colors


class SurfaceDisplay:
    """Upload welded vertices, area-weighted normals and colors on mesh changes."""

    def __init__(self) -> None:
        self.vertices = self.normals = self.colors = self.indices = None
        self.vertex_capacity = self.index_capacity = self.count = self.vertex_count = 0

    def update(
        self, surface: TriangleSoup, solid_regions: Sequence[SDF],
        stress: tuple[np.ndarray, float] | None = None,
    ) -> None:
        """Prepare a smooth indexed mesh and keep passive geometry gray."""
        mesh = weld(surface)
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
        colors = (stress_colors(mesh.vertices, *stress) if stress is not None
                  else np.broadcast_to((.14, .78, .75), mesh.vertices.shape).astype(np.float32))
        colors[fixed_vertex_mask(mesh.vertices, solid_regions)] = (.46, .50, .54)
        for field, values in ((self.vertices, mesh.vertices), (self.normals, vertex_normals(mesh)),
                              (self.colors, colors)):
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
