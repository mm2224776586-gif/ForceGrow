"""Dense Taichi fields and array indices for a regular Hex8 grid."""

import numpy as np
import taichi as ti

from forcegrow import config
from forcegrow.fem.hex8 import hex8_k0

DESIGN = 0
SOLID = 1
VOID = 2

# Local node n = i + 2j + 4k, used for gathering and scattering.
OFFSET = tuple((i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1))


class Grid:
    """Allocate the element and node fields after configuring Taichi."""

    def __init__(self, nx: int, ny: int, nz: int) -> None:
        if min(nx, ny, nz) <= 0:
            raise ValueError("Grid dimensions must be positive.")
        self.element_shape = (nx, ny, nz)
        self.node_shape = (nx + 1, ny + 1, nz + 1)

        real = config.real
        self.rho = ti.field(dtype=real, shape=self.element_shape)
        self.rho_phys = ti.field(dtype=real, shape=self.element_shape)
        self.mask = ti.field(dtype=ti.i32, shape=self.element_shape)
        self.dc = ti.field(dtype=real, shape=self.element_shape)
        self.dv = ti.field(dtype=real, shape=self.element_shape)
        self.ce = ti.field(dtype=real, shape=self.element_shape)

        self.u = ti.Vector.field(3, dtype=real, shape=self.node_shape)
        self.f = ti.Vector.field(3, dtype=real, shape=self.node_shape)
        self.r = ti.Vector.field(3, dtype=real, shape=self.node_shape)
        self.z = ti.Vector.field(3, dtype=real, shape=self.node_shape)
        self.p = ti.Vector.field(3, dtype=real, shape=self.node_shape)
        self.Ap = ti.Vector.field(3, dtype=real, shape=self.node_shape)
        self.free = ti.Vector.field(3, dtype=real, shape=self.node_shape)
        self.diag = ti.Vector.field(3, dtype=real, shape=self.node_shape)

        self.k0 = ti.field(dtype=real, shape=(24, 24))
        storage_dtype = np.float32 if real == ti.f32 else np.float64
        self.k0.from_numpy(hex8_k0().astype(storage_dtype, copy=False))
        self.free.fill(1.0)

    def element_index(self, i: int, j: int, k: int) -> int:
        """Flatten an element coordinate in the order of the element fields."""
        _, ny, nz = self.element_shape
        return (i * ny + j) * nz + k

    def node_index(self, i: int, j: int, k: int) -> int:
        """Flatten a node coordinate in the order of the node fields."""
        _, ny, nz = self.node_shape
        return (i * ny + j) * nz + k

    def dof_index(self, i: int, j: int, k: int, component: int) -> int:
        """Flatten a node coordinate and its displacement component."""
        return 3 * self.node_index(i, j, k) + component
