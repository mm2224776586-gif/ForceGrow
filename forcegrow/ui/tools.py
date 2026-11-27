"""GPU node selection and display for the interactive support brush."""

from math import prod

import numpy as np
import taichi as ti

from forcegrow.fem.grid import Grid, OFFSET, SOLID


@ti.data_oriented
class SupportBrush:
    """Edit fixed degrees of freedom and cache the active support particles."""

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.positions = ti.Vector.field(3, ti.f32, shape=prod(grid.node_shape))
        self._count = ti.field(ti.i32, shape=())
        self.count = self.refresh()
        self.stable = True  # The initial bridge has two fixed abutments.

    @ti.kernel
    def refresh(self) -> ti.i32:
        """Compact fixed nodes into the render buffer and return the active count."""
        self._count[None] = 0
        for node in ti.grouped(self.grid.free):
            if (self.grid.free[node] == 0).any():
                i = ti.atomic_add(self._count[None], 1)
                self.positions[i] = ti.cast(node, ti.f32)
        return self._count[None]

    @ti.kernel
    def _stamp(self, center: ti.types.vector(3, ti.f32), erase: ti.i32) -> ti.i32:
        changed = 0
        for offset in ti.grouped(ti.ndrange(5, 5, 5)):
            node = ti.floor(center, ti.i32) - 2 + offset
            if ((node >= 0).all() and (node < ti.Vector(self.grid.node_shape)).all()
                    and (ti.cast(node, ti.f32) - center).norm_sqr() <= 4):
                eligible = erase != 0
                if not eligible:
                    for n in ti.static(range(8)):
                        cell = node - ti.Vector(OFFSET[n])
                        if (cell >= 0).all() and (cell < ti.Vector(self.grid.element_shape)).all():
                            if self.grid.rho_phys[cell] > 0.5 or self.grid.mask[cell] == SOLID:
                                eligible = True
                if eligible and (self.grid.free[node] != erase).any():
                    self.grid.free[node] = ti.Vector([erase, erase, erase])
                    changed += 1
        return changed

    def stamp(self, center: tuple[float, float, float], erase: bool) -> int:
        """Fix solid-adjacent nodes or release supports within two cells of a hit."""
        changed = self._stamp(center, int(erase))
        if changed:
            self.count = self.refresh()
            # Any line through this grid has at most max(node_shape) lattice nodes.
            if self.count > max(self.grid.node_shape):
                self.stable = True
            else:
                nodes = np.argwhere(np.all(self.grid.free.to_numpy() == 0, axis=-1))
                self.stable = len(nodes) >= 3 and np.linalg.matrix_rank(nodes - nodes[0]) >= 2
        return changed
