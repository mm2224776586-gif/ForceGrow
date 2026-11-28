"""Symmetric geometric V-cycle on nested Hex8 displacement grids."""

import taichi as ti

from forcegrow.fem.grid import Grid, OFFSET
from forcegrow.fem.operator import build_diag, matvec


@ti.kernel
def _coarsen(fine: ti.template(), coarse: ti.template(), penal: ti.f64):
    for I in ti.grouped(coarse.rho_phys):
        total = ti.cast(0, fine.k0.dtype)
        for off in ti.static(OFFSET):
            child = 2 * I + ti.Vector(off)
            if (child < ti.Vector(fine.element_shape)).all():
                total += fine.rho_phys[child] ** ti.cast(penal, fine.k0.dtype)
        coarse.rho_phys[I] = (total / 8) ** (1 / ti.cast(penal, fine.k0.dtype))
    for I in ti.grouped(coarse.free):
        node = ti.min(2 * I, ti.Vector(fine.element_shape))
        coarse.free[I] = fine.free[node]


@ti.kernel
def _smooth(g: ti.template(), rhs: ti.template(), x: ti.template(), ax: ti.template()):
    for I in ti.grouped(x):
        x[I] += 0.4 * (rhs[I] - ax[I]) / g.diag[I]


@ti.kernel
def _start_smoother(g: ti.template(), rhs: ti.template(), x: ti.template()):
    for I in ti.grouped(x):
        x[I] = 0.4 * rhs[I] / g.diag[I]


@ti.kernel
def _restrict(f: ti.template(), c: ti.template(), rhs: ti.template(), ax: ti.template()):
    for I in ti.grouped(c.r):
        summed = ti.Vector.zero(f.k0.dtype, 3)
        for a, b, d in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
            J = 2 * I + ti.Vector([a, b, d])
            if (J >= 0).all() and (J < ti.Vector(f.node_shape)).all():
                w = (2 - abs(a)) * (2 - abs(b)) * (2 - abs(d)) / 8
                summed += w * (rhs[J] - ax[J]) * f.free[J]
        # P transpose followed by the inverse coarse stiffness scale (h=2).
        c.r[I] = 0.5 * summed * c.free[I]


@ti.kernel
def _prolong(f: ti.template(), c: ti.template(), x: ti.template()):
    for I in ti.grouped(x):
        v = ti.Vector.zero(f.k0.dtype, 3)
        for off in ti.static(OFFSET):
            J = I // 2 + ti.Vector(off)
            delta = abs(I - 2 * J)
            if (delta <= 1).all() and (J < ti.Vector(c.node_shape)).all():
                w = (2 - delta[0]) * (2 - delta[1]) * (2 - delta[2]) / 8
                v += w * c.z[J]
        x[I] += v * f.free[I]


@ti.kernel
def _dot(g: ti.template()) -> ti.f64:
    value = ti.cast(0, ti.f64)
    for I in ti.grouped(g.r):
        value += ti.cast(g.r[I], ti.f64).dot(ti.cast(g.z[I], ti.f64))
    return value


class GeometricMultigrid:
    """One symmetric V-cycle with projected trilinear transfer and Jacobi smoothing."""

    def __init__(self, grid: Grid, levels: int = 3) -> None:
        self.grids = [grid]
        for _ in range(levels - 1):
            shape = self.grids[-1].element_shape
            if min(shape) < 2:
                break
            self.grids.append(Grid(*((n + 1) // 2 for n in shape)))
        self.emin = self.penal = 0.0

    def update(self, emin: float, penal: float) -> None:
        """Rediscretize coarse material and update supports for this system."""
        self.emin, self.penal = emin, penal
        for fine, coarse in zip(self.grids, self.grids[1:]):
            _coarsen(fine, coarse, penal)
            build_diag(coarse, emin=emin, penal=penal)

    def _cycle(self, level: int) -> None:
        g = self.grids[level]
        _start_smoother(g, g.r, g.z)
        if level + 1 < len(self.grids):
            coarse = self.grids[level + 1]
            matvec(g, g.z, g.Ap, emin=self.emin, penal=self.penal)
            _restrict(g, coarse, g.r, g.Ap)
            self._cycle(level + 1)
            _prolong(g, coarse, g.z)
            sweeps = 1
        else:
            sweeps = 7
        for _ in range(sweeps):
            matvec(g, g.z, g.Ap, emin=self.emin, penal=self.penal)
            _smooth(g, g.r, g.z, g.Ap)

    def apply(self) -> float:
        """Write the preconditioned residual into fine.z and return r transpose z."""
        self._cycle(0)
        return float(_dot(self.grids[0]))
