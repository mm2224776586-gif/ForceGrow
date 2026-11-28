"""GPU extraction of a triangle surface from a regular scalar field."""

from dataclasses import dataclass
from math import prod

import numpy as np
import taichi as ti

from forcegrow.geom.mc_tables import EDGE_TABLE, TRIANGLE_TABLE

_CORNERS = (
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
)
# Each edge starts at its lower grid coordinate, independent of cube winding.
_EDGE_ROOTS = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0),
    (0, 0, 1), (1, 0, 1), (0, 1, 1), (0, 0, 1),
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
)
_EDGE_AXES = (0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2)
_AXIS_STEPS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@dataclass(frozen=True)
class TriangleSoup:
    """Outward triangle vertices and normals, with one grid edge ID per vertex."""

    vertices: np.ndarray  # (triangle, corner, xyz)
    normals: np.ndarray  # (triangle, xyz)
    edge_ids: np.ndarray  # (triangle, corner)


@ti.data_oriented
class MarchingCubes:
    """Extract zero sets using the classic Marching Cubes lookup tables."""

    def __init__(self, cell_shape: tuple[int, int, int], capacity: int | None = None) -> None:
        if min(cell_shape) <= 0:
            raise ValueError("Marching Cubes requires positive grid dimensions.")
        self.cell_shape = cell_shape
        self.node_shape = tuple(size + 1 for size in cell_shape)
        self._padded_shape = tuple(size + 3 for size in cell_shape)
        self.capacity = 5 * prod(size + 2 for size in cell_shape) if capacity is None else capacity
        if self.capacity < 1:
            raise ValueError("Triangle capacity must be positive.")

        self._phi = ti.field(ti.f32, shape=self._padded_shape)
        self._edge_table = ti.field(ti.i32, shape=256)
        self._tri_table = ti.field(ti.i32, shape=(256, 16))
        self._count = ti.field(ti.i32, shape=())
        self._vertices = ti.Vector.field(3, ti.f32, shape=(self.capacity, 3))
        self._normals = ti.Vector.field(3, ti.f32, shape=self.capacity)
        self._edge_ids = ti.field(ti.i32, shape=(self.capacity, 3))
        self._edge_table.from_numpy(np.asarray(EDGE_TABLE, dtype=np.int32))
        self._tri_table.from_numpy(np.asarray(TRIANGLE_TABLE, dtype=np.int32))

    @ti.func
    def _inside(self, coord, shape: ti.template()):
        inside = True
        for axis in ti.static(range(3)):
            inside = inside and 0 <= coord[axis] < shape[axis]
        return inside

    @ti.kernel
    def _sample_density(self, density: ti.template(), iso: ti.f32):
        for padded in ti.grouped(self._phi):
            node = padded - 1
            value = iso
            if self._inside(node, ti.static(self.node_shape)):
                total = 0.0
                samples = 0
                for offset in ti.static(_CORNERS):
                    cell = node - ti.Vector(offset)
                    if self._inside(cell, ti.static(self.cell_shape)):
                        total += density[cell]
                        samples += 1
                value -= total / samples
            self._phi[padded] = value

    @ti.kernel
    def _upload_sdf(self, field: ti.types.ndarray(dtype=ti.f32, ndim=3)):
        for padded in ti.grouped(self._phi):
            node = padded - 1
            value = 0.5
            if self._inside(node, ti.static(self.node_shape)):
                value = field[node[0], node[1], node[2]]
            self._phi[padded] = value

    @ti.kernel
    def _extract_surface(self):
        self._count[None] = 0
        for i, j, k in ti.ndrange(
            self._padded_shape[0] - 1, self._padded_shape[1] - 1, self._padded_shape[2] - 1,
        ):
            cube = ti.Vector([i, j, k])
            case = 0
            for corner in ti.static(range(8)):
                if self._phi[cube + ti.Vector(_CORNERS[corner])] < 0:
                    case |= 1 << corner

            crossed = self._edge_table[case]
            if crossed != 0:
                positions = ti.Matrix.zero(ti.f32, 12, 3)
                labels = ti.Vector.zero(ti.i32, 12)
                for edge in ti.static(range(12)):
                    if crossed & (1 << edge) != 0:
                        axis = ti.static(_EDGE_AXES[edge])
                        start = cube + ti.Vector(_EDGE_ROOTS[edge])
                        delta = ti.Vector(_AXIS_STEPS[axis])
                        low, high = self._phi[start], self._phi[start + delta]
                        fraction = low / (low - high)
                        point = ti.cast(start - 1, ti.f32) + ti.cast(delta, ti.f32) * fraction
                        for component in ti.static(range(3)):
                            positions[edge, component] = point[component]
                        linear = (start[0] * self._padded_shape[1] + start[1]) * self._padded_shape[2] + start[2]
                        labels[edge] = 3 * linear + axis

                for face in range(5):
                    e0 = self._tri_table[case, 3 * face]
                    if e0 < 0:
                        break
                    # The table points inward for negative-inside fields.
                    e1 = self._tri_table[case, 3 * face + 2]
                    e2 = self._tri_table[case, 3 * face + 1]
                    a = ti.Vector([positions[e0, c] for c in ti.static(range(3))])
                    b = ti.Vector([positions[e1, c] for c in ti.static(range(3))])
                    c = ti.Vector([positions[e2, d] for d in ti.static(range(3))])
                    normal = (b - a).cross(c - a)
                    length = normal.norm()
                    if length > 0:
                        triangle = ti.atomic_add(self._count[None], 1)
                        if triangle < self.capacity:
                            self._vertices[triangle, 0] = a
                            self._vertices[triangle, 1] = b
                            self._vertices[triangle, 2] = c
                            self._normals[triangle] = normal / length
                            self._edge_ids[triangle, 0] = labels[e0]
                            self._edge_ids[triangle, 1] = labels[e1]
                            self._edge_ids[triangle, 2] = labels[e2]

    @ti.kernel
    def _copy_output(
        self, vertices: ti.types.ndarray(dtype=ti.f32, ndim=3),
        normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
        edge_ids: ti.types.ndarray(dtype=ti.i32, ndim=2),
    ):
        for triangle in range(vertices.shape[0]):
            for corner in ti.static(range(3)):
                edge_ids[triangle, corner] = self._edge_ids[triangle, corner]
                normals[triangle, corner] = self._normals[triangle][corner]
                for axis in ti.static(range(3)):
                    vertices[triangle, corner, axis] = self._vertices[triangle, corner][axis]

    def _extract(self) -> TriangleSoup:
        self._extract_surface()
        count = self._count[None]
        if count > self.capacity:
            raise OverflowError(f"Marching Cubes produced {count} triangles; capacity is {self.capacity}.")
        vertices = np.empty((count, 3, 3), dtype=np.float32)
        normals = np.empty((count, 3), dtype=np.float32)
        edge_ids = np.empty((count, 3), dtype=np.int32)
        if count:
            self._copy_output(vertices, normals, edge_ids)
        return TriangleSoup(vertices, normals, edge_ids)

    def from_density(self, density: ti.Field, iso: float = 0.5) -> TriangleSoup:
        """Extract an isosurface from a GPU cell density field."""
        if density.shape != self.cell_shape:
            raise ValueError(f"Expected density of shape {self.cell_shape}.")
        self._sample_density(density, iso)
        return self._extract()

    @ti.kernel
    def _pack_display(self, vertices: ti.template(), normals: ti.template(), count: ti.i32):
        for i in range(3 * count):
            vertices[i] = self._vertices[i // 3, i % 3]
            normals[i] = self._normals[i // 3]

    def display_geometry(self, density: ti.Field, buffers: tuple | None) -> tuple:
        """Reuse flat GPU display buffers, growing them only when the surface needs it."""
        self._sample_density(density, 0.5)
        self._extract_surface()
        count = self._count[None]
        if count > self.capacity:
            raise OverflowError("The extraction buffer cannot hold this surface.")
        if buffers is None or 3 * count > buffers[0].shape[0]:
            size = 1 << max(0, (3 * count - 1).bit_length())
            vertices = ti.Vector.field(3, ti.f32, shape=size)
            normals = ti.Vector.field(3, ti.f32, shape=size)
        else:
            vertices, normals, _ = buffers
        self._pack_display(vertices, normals, count)
        return vertices, normals, count * 3

    def from_sdf(self, values: np.ndarray) -> TriangleSoup:
        """Extract the zero surface from signed samples at the unpadded nodes."""
        field = np.ascontiguousarray(values, dtype=np.float32)
        if field.shape != self.node_shape or not np.all(np.isfinite(field)):
            raise ValueError(f"Expected finite nodal samples of shape {self.node_shape}.")
        self._upload_sdf(field)
        return self._extract()
