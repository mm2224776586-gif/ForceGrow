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


class DraggableLoad:
    """Store the bridge load footprint and its resultant arrow in world coordinates."""

    directions = {"-Y": (0, -1, 0), "+Y": (0, 1, 0), "-X": (-1, 0, 0),
                  "+X": (1, 0, 0), "-Z": (0, 0, -1), "+Z": (0, 0, 1)}

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.original_force = grid.f.to_numpy()
        nonzero = np.any(self.original_force != 0, axis=-1)
        self.initial_nodes = np.argwhere(nonzero)
        self.deck_nodes = np.argwhere(self.original_force[..., 1] != 0)
        self.arrow = ti.Vector.field(3, ti.f32, shape=10)
        self.multi_arrows = ti.Vector.field(3, ti.f32, shape=60)
        self.multi_arrow_count = 10
        self.mask = grid.mask.to_numpy()
        self.reset()

    def reset(self) -> None:
        """Restore the original distributed bridge load."""
        self.grid.f.from_numpy(self.original_force)
        self.nodes = self.initial_nodes
        self.center = self.nodes.mean(axis=0) if len(self.nodes) else np.zeros(3)
        self.normal = np.array([0, 1, 0])
        total = self.original_force.sum(axis=(0, 1, 2), dtype=np.float64)
        dominant = int(np.argmax(np.abs(total)))
        sign = "-" if total[dominant] <= 0 else "+"
        self.direction = f"{sign}{'XYZ'[dominant]}"
        mag = abs(total[dominant])
        self.magnitude = float(np.float32(mag if mag > 0 else 1.0))
        self.distributed = True
        self.background_share = 0.0
        self._update_arrow()

    def move(
        self, center: tuple[float, float, float], normal: tuple[int, int, int],
        *, background_share: float | None = None,
    ) -> bool:
        """Move the local footprint, optionally retaining part of the bridge's deck load."""
        center = np.asarray(center, dtype=float)
        # DDA returns f32 intersection distances. Preserve footprint symmetry
        # when a grid-aligned hit rounds a few millionths away from a node.
        nearest = np.rint(center)
        center = np.where(np.abs(center - nearest) <= 1e-5, nearest, center)
        offsets = np.indices((5, 5, 5)).reshape(3, -1).T - 2
        nodes = np.floor(center).astype(int) + offsets
        nodes = nodes[(np.sum((nodes - center)**2, axis=1) <= 4) &
                      ((nodes >= 0) & (nodes < self.grid.node_shape)).all(axis=1)]
        cells = nodes[:, None, :] - np.asarray(OFFSET)
        valid = ((cells >= 0) & (cells < self.grid.element_shape)).all(axis=2)
        xyz = tuple(np.clip(cells, 0, np.asarray(self.grid.element_shape) - 1).transpose(2, 0, 1))
        solid = (self.grid.rho_phys.to_numpy()[xyz] > 0.5) | (self.mask[xyz] == SOLID)
        nodes = nodes[np.any(valid & solid, axis=1)]
        if not len(nodes):
            return False
        share = self.background_share if background_share is None else background_share
        if not 0 <= share < 1:
            raise ValueError("The retained deck load fraction must be in [0, 1).")
        changed = self.distributed or share != self.background_share or not np.array_equal(nodes, self.nodes)
        self.background_share = share
        self.center, self.normal = center, np.asarray(normal)
        self.distributed = False
        self.nodes = nodes
        self._update_arrow()
        if changed:
            self._apply_force()
        return changed

    def configure(self, magnitude: float, direction: str) -> bool:
        """Set the total force without changing its selected nodes."""
        if direction not in self.directions or not np.isfinite(magnitude) or magnitude <= 0:
            raise ValueError("Expected a positive force magnitude and a signed coordinate axis.")
        if (self.magnitude, self.direction) == (magnitude, direction):
            return False
        self.magnitude, self.direction = magnitude, direction
        self._apply_force()
        self._update_arrow()
        return True

    def _apply_force(self) -> None:
        field = np.zeros_like(self.original_force)
        if self.background_share:
            field[:] = self.original_force
            field[..., 1] *= self.background_share
        local_magnitude = (1 - self.background_share) * self.magnitude
        vector = np.asarray(self.directions[self.direction]) * local_magnitude
        field[tuple(self.nodes.T)] += vector / len(self.nodes)
        self.grid.f.from_numpy(field)

    @staticmethod
    def _single_arrow(anchor: np.ndarray, axis: np.ndarray, normal: np.ndarray, length: float) -> np.ndarray:
        offset = 0.55 * normal if np.any(normal) else np.zeros(3)
        base = anchor + offset
        tail = base - length * axis if axis @ normal < 0 else base
        tip = tail + length * axis
        side = np.roll(axis, 1)
        other = np.cross(axis, side)
        wings = tip - 0.30 * length * axis + 0.15 * length * np.array([side, -side, other, -other])
        lines = np.empty((10, 3), np.float32)
        lines[:2] = tail, tip
        lines[2::2], lines[3::2] = tip, wings
        return lines

    def _update_arrow(self) -> None:
        axis = np.asarray(self.directions[self.direction], dtype=float)
        span_scale = max(self.grid.element_shape) / 64.0
        length = (4.2 + 2.4 * min(self.magnitude, 3.0)) * max(0.75, span_scale)
        main = self._single_arrow(self.center, axis, self.normal, length)
        self.arrow.from_numpy(main)

        multi = np.zeros((60, 3), np.float32)
        deck_nodes = self.deck_nodes if self.background_share or self.direction == "-Y" else self.initial_nodes
        if (self.distributed or self.background_share) and len(deck_nodes) >= 10:
            xs = deck_nodes[:, 0]
            xmin, xmax = float(xs.min()), float(xs.max())
            if xmax - xmin > 4.0:
                _, y, z = deck_nodes.mean(axis=0)
                anchors = [
                    np.array([x, y, z], dtype=float)
                    for x in np.linspace(xmin + 0.08 * (xmax - xmin), xmax - 0.08 * (xmax - xmin), 5)
                ]
                sub_axis = np.asarray(self.directions["-Y"]) if self.background_share else axis
                sub_len = length * (0.55 if self.background_share else 0.78)
                for idx, pt in enumerate(anchors):
                    multi[idx * 10 : (idx + 1) * 10] = self._single_arrow(pt, sub_axis, np.array([0, 1, 0]), sub_len)
                self.multi_arrow_count = 50
                if self.background_share:
                    multi[50:] = main
                    self.multi_arrow_count += 10
                self.multi_arrows.from_numpy(multi)
                return
        multi[:10] = main
        self.multi_arrow_count = 10
        self.multi_arrows.from_numpy(multi)
