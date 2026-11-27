"""Build the exposed unit-cube faces of a thresholded density field."""

from math import prod

import taichi as ti


@ti.data_oriented
class VoxelSurface:
    """Reusable device buffers for the voxel inspection mode."""

    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.vertices = ti.Vector.field(3, ti.f32, shape=36 * prod(shape))
        self.normals = ti.Vector.field(3, ti.f32, shape=self.vertices.shape)
        self._count = ti.field(ti.i32, shape=())

    @ti.kernel
    def update(self, density: ti.template()) -> ti.i32:
        """Pack outward-facing triangles only on material/air boundaries."""
        self._count[None] = 0
        for cell in ti.grouped(density):
            if density[cell] > 0.5:
                for axis in ti.static(range(3)):
                    for sign in ti.static((-1, 1)):
                        normal = ti.Vector.unit(3, axis, ti.i32) * sign
                        neighbor = cell + normal
                        visible = (neighbor < 0).any() or (neighbor >= ti.Vector(density.shape)).any()
                        if not visible:
                            visible = density[neighbor] <= 0.5
                        if visible:
                            first = ti.atomic_add(self._count[None], 6)
                            for k in ti.static(range(6)):
                                u, v = ti.static(((0,0),(1,0),(1,1),(0,0),(1,1),(0,1))[k])
                                p = cell + ti.Vector.zero(ti.i32, 3)
                                p[axis] += ti.static(int(sign > 0))
                                p[(axis + 1) % 3] += u if ti.static(sign > 0) else v
                                p[(axis + 2) % 3] += v if ti.static(sign > 0) else u
                                self.vertices[first+k] = ti.cast(p, ti.f32)
                                self.normals[first+k] = ti.cast(normal, ti.f32)
        return self._count[None]
