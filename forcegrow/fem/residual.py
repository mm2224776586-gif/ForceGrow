"""Evaluate Hex8 nodal forces for a true-residual check with paired f32 terms."""

import numpy as np
import taichi as ti

from forcegrow.fem.grid import Grid, OFFSET
from forcegrow.fem.hex8 import hex8_k0
from forcegrow.fem.operator import _young_modulus


@ti.func
def _split(value):
    # Clear 12 mantissa bits explicitly. CUDA can contract an arithmetic
    # Dekker split and return the original value, losing the low part.
    head = ti.bit_cast(ti.bit_cast(value, ti.i32) & -4096, ti.f32)
    return head, value - head


@ti.func
def _two_sum(a, b):
    total = a + b
    part_b = total - a
    error = (a - (total - part_b)) + (b - part_b)
    return total, error


@ti.data_oriented
class ResidualOperator:
    """Recompute K(u_hi + u_lo) without losing small bridge equilibrium forces."""

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self.coeff = ti.Vector.field(2, ti.f32, shape=(24, 24))
        stiffness = hex8_k0()
        rounded = stiffness.astype(np.float32)
        head = (rounded.view(np.int32) & -4096).view(np.float32)
        self.coeff.from_numpy(np.stack((head, stiffness - head), axis=-1).astype(np.float32))
        self.forces = ti.Vector.field(2, ti.f32, shape=(*grid.element_shape, 24))

    @ti.kernel
    def _element_forces(self, correction: ti.template(), emin: ti.f32, penal: ti.f32):
        for i, j, k, row in self.forces:
            cell = ti.Vector([i, j, k])
            total, error = 0.0, 0.0
            for n in range(1, 8):
                corner = cell + ti.Vector([n % 2, n // 2 % 2, n // 4])
                for c in ti.static(range(3)):
                    delta, remainder = _two_sum(self.grid.u[corner][c], -self.grid.u[cell][c])
                    leading, trailing = _split(delta)
                    trailing += remainder + (correction[corner][c] - correction[cell][c])
                    a, b = self.coeff[row, 3 * n + c]
                    total, lost = _two_sum(total, a * leading)
                    error += lost + (a * trailing + b * (leading + trailing))
            force, low = _two_sum(total, error)
            young = _young_modulus(self.grid.rho_phys[cell], emin, penal)
            eh, el = _split(young)
            fh, fl = _split(force)
            self.forces[i, j, k, row] = ti.Vector([eh * fh, eh * (fl + low) + el * force])

    @ti.kernel
    def _assemble(self):
        for node in ti.grouped(self.grid.Ap):
            total = ti.Vector.zero(ti.f32, 3)
            error = ti.Vector.zero(ti.f32, 3)
            for n in ti.static(range(8)):
                cell = node - ti.Vector(OFFSET[n])
                if (cell >= 0).all() and (cell < ti.Vector(self.grid.element_shape)).all():
                    for c in ti.static(range(3)):
                        high, low = self.forces[cell[0], cell[1], cell[2], 3 * n + c]
                        total[c], lost = _two_sum(total[c], high)
                        error[c] += lost + low
            self.grid.Ap[node] = (total + error) * self.grid.free[node]

    def apply(self, correction: ti.Field, emin: float, penal: float) -> None:
        """Write the independently recomputed nodal forces into grid.Ap."""
        self._element_forces(correction, emin, penal)
        self._assemble()
