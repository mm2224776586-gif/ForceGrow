"""Boundary-normalized density filtering and its transpose."""

from itertools import product
from math import ceil, isfinite, sqrt

import taichi as ti

from forcegrow.fem.grid import DESIGN, SOLID, VOID, Grid


@ti.data_oriented
class DensityFilter:
    """Build a cone stencil for a grid and apply it to densities and gradients."""

    def __init__(self, grid: Grid, rmin: float = 1.5, *, beta: float = 0.0, eta: float = 0.5) -> None:
        if not isfinite(rmin) or rmin <= 0:
            raise ValueError("rmin must be positive and finite.")
        if not isfinite(beta) or beta < 0 or not (0.0 < eta < 1.0):
            raise ValueError("beta must be nonnegative and eta must lie in (0, 1).")
        self.grid = grid
        self.beta = float(beta)
        self.eta = float(eta)
        radius = ceil(rmin) - 1
        stencil = []
        for dx, dy, dz in product(range(-radius, radius + 1), repeat=3):
            weight = rmin - sqrt(dx * dx + dy * dy + dz * dz)
            if weight > 0:
                stencil.append((dx, dy, dz, weight))
        self._stencil = tuple(stencil)

        dtype = grid.rho.dtype
        self._weight_sum = ti.field(dtype=dtype, shape=grid.element_shape)
        self._tilde = ti.field(dtype=dtype, shape=grid.element_shape)
        self._gradients = ti.Vector.field(2, dtype=dtype, shape=grid.element_shape)
        self._build_weight_sum()

    @ti.func
    def _in_grid(self, cell):
        inside = True
        for axis in ti.static(range(3)):
            inside = inside and 0 <= cell[axis] < self.grid.element_shape[axis]
        return inside

    @ti.kernel
    def _build_weight_sum(self):
        for cell in ti.grouped(self._weight_sum):
            total = ti.cast(0.0, self._weight_sum.dtype)
            for dx, dy, dz, weight in ti.static(self._stencil):
                neighbor = cell + ti.Vector([dx, dy, dz])
                if self._in_grid(neighbor):
                    total += weight
            self._weight_sum[cell] = total

    @ti.func
    def _density(self, source: ti.template(), cell):
        value = source[cell]
        if self.grid.mask[cell] == SOLID:
            value = 1.0
        elif self.grid.mask[cell] == VOID:
            value = 0.0
        return value

    @ti.kernel
    def _filter_density(self, source: ti.template(), destination: ti.template()):
        for cell in ti.grouped(destination):
            kind = self.grid.mask[cell]
            if kind == DESIGN:
                total = ti.cast(0.0, destination.dtype)
                for dx, dy, dz, weight in ti.static(self._stencil):
                    neighbor = cell + ti.Vector([dx, dy, dz])
                    if self._in_grid(neighbor):
                        total += weight * self._density(source, neighbor)
                destination[cell] = total / self._weight_sum[cell]
            else:
                destination[cell] = ti.cast(kind == SOLID, destination.dtype)

    @ti.kernel
    def _transpose(self):
        for cell in ti.grouped(self._gradients):
            total = ti.Vector.zero(self._weight_sum.dtype, 2)
            if self.grid.mask[cell] == DESIGN:
                for dx, dy, dz, weight in ti.static(self._stencil):
                    neighbor = cell + ti.Vector([dx, dy, dz])
                    if self._in_grid(neighbor):
                        if self.grid.mask[neighbor] == DESIGN:
                            scale = weight / self._weight_sum[neighbor]
                            total[0] += scale * self.grid.dc[neighbor]
                            total[1] += scale * self.grid.dv[neighbor]
            self._gradients[cell] = total

    @ti.kernel
    def _store_gradients(self):
        for cell in ti.grouped(self._gradients):
            self.grid.dc[cell], self.grid.dv[cell] = self._gradients[cell]

    @ti.kernel
    def _project_heaviside(
        self, tilde: ti.template(), destination: ti.template(), beta: ti.f64, eta: ti.f64,
    ):
        b = ti.cast(beta, destination.dtype)
        e = ti.cast(eta, destination.dtype)
        denom = ti.tanh(b * e) + ti.tanh(b * (1.0 - e))
        offset = ti.tanh(b * e)
        for cell in ti.grouped(destination):
            kind = self.grid.mask[cell]
            if kind == DESIGN:
                destination[cell] = (offset + ti.tanh(b * (tilde[cell] - e))) / denom
            else:
                destination[cell] = ti.cast(kind == SOLID, destination.dtype)

    @ti.kernel
    def _scale_heaviside_gradients(self, beta: ti.f64, eta: ti.f64):
        b = ti.cast(beta, self._tilde.dtype)
        e = ti.cast(eta, self._tilde.dtype)
        denom = ti.tanh(b * e) + ti.tanh(b * (1.0 - e))
        for cell in ti.grouped(self._tilde):
            if self.grid.mask[cell] == DESIGN:
                th = ti.tanh(b * (self._tilde[cell] - e))
                dproj = b * (1.0 - th * th) / denom
                self.grid.dc[cell] *= dproj
                self.grid.dv[cell] *= dproj
            else:
                self.grid.dc[cell] = 0.0
                self.grid.dv[cell] = 0.0

    def apply(self) -> None:
        """Filter grid.rho into grid.rho_phys and enforce both passive regions."""
        self.apply_to(self.grid.rho, self.grid.rho_phys)

    def apply_to(self, source: ti.Field, destination: ti.Field) -> None:
        """Apply cone filter and optional smooth Heaviside threshold projection."""
        if self.beta > 0.0:
            self._filter_density(source, self._tilde)
            self._project_heaviside(self._tilde, destination, self.beta, self.eta)
        else:
            self._filter_density(source, destination)

    def backpropagate(self) -> None:
        """Map physical sensitivities in grid.dc and grid.dv to design space."""
        if self.beta > 0.0:
            self._filter_density(self.grid.rho, self._tilde)
            self._scale_heaviside_gradients(self.beta, self.eta)
        self._transpose()
        self._store_gradients()
