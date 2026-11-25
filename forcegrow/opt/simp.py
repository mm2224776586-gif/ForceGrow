"""SIMP compliance and sensitivities on the physical density field."""

from math import isfinite

import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import DESIGN, SOLID, Grid
from forcegrow.fem.operator import _young_modulus, element_energy
from forcegrow.opt.filter import DensityFilter


@ti.kernel
def _evaluate(grid: ti.template(), emin: ti.f64, penal: ti.f64) -> ti.f64:
    floor = ti.cast(emin, grid.ce.dtype)
    power = ti.cast(penal, grid.ce.dtype)
    compliance = ti.cast(0.0, grid.ce.dtype)
    for cell in ti.grouped(grid.ce):
        density = grid.rho_phys[cell]
        energy = grid.ce[cell]
        compliance += _young_modulus(density, floor, power) * energy
        if grid.mask[cell] == DESIGN:
            grid.dc[cell] = -power * density ** (power - 1.0) * (config.E0 - floor) * energy
            grid.dv[cell] = 1.0
        else:
            grid.dc[cell] = 0.0
            grid.dv[cell] = 0.0
    return compliance


def compliance_and_sensitivities(
    grid: Grid, *, emin: float = config.EMIN, penal: float = config.PENAL
) -> float:
    """Evaluate compliance from the equilibrium u and fill physical dc and dv."""
    element_energy(grid)
    return float(_evaluate(grid, emin, penal))


@ti.data_oriented
class OCUpdater:
    """Update design densities by bisection on the volume multiplier."""

    def __init__(self, density_filter: DensityFilter) -> None:
        self.density_filter = density_filter
        self.grid = density_filter.grid
        dtype = self.grid.rho.dtype
        shape = self.grid.element_shape
        self._candidate = ti.field(dtype=dtype, shape=shape)
        self._physical = ti.field(dtype=dtype, shape=shape)

    @ti.kernel
    def _propose(self, multiplier: ti.f64, move: ti.f64):
        scale = ti.cast(multiplier, self._candidate.dtype)
        limit = ti.cast(move, self._candidate.dtype)
        for cell in ti.grouped(self._candidate):
            kind = self.grid.mask[cell]
            if kind == DESIGN:
                previous = self.grid.rho[cell]
                numerator = ti.max(0.0, -self.grid.dc[cell])
                denominator = ti.max(1e-12, self.grid.dv[cell] * scale)
                density = previous * ti.sqrt(numerator / denominator)
                lower = ti.max(0.0, previous - limit)
                upper = ti.min(1.0, previous + limit)
                self._candidate[cell] = ti.min(upper, ti.max(lower, density))
            else:
                self._candidate[cell] = ti.cast(kind == SOLID, self._candidate.dtype)

    @ti.kernel
    def _design_volume(self) -> ti.f64:
        volume = ti.cast(0.0, self._physical.dtype)
        for cell in ti.grouped(self._physical):
            if self.grid.mask[cell] == DESIGN:
                volume += self._physical[cell]
        return volume

    @ti.kernel
    def _accept(self) -> ti.f64:
        change = ti.cast(0.0, self._candidate.dtype)
        for cell in ti.grouped(self._candidate):
            if self.grid.mask[cell] == DESIGN:
                ti.atomic_max(change, ti.abs(self._candidate[cell] - self.grid.rho[cell]))
            self.grid.rho[cell] = self._candidate[cell]
            self.grid.rho_phys[cell] = self._physical[cell]
        return change

    def _trial(self, multiplier: float, move: float) -> float:
        self._propose(multiplier, move)
        self.density_filter.apply_to(self._candidate, self._physical)
        return float(self._design_volume())

    def update(self, target_volume: float, *, move: float = 0.2) -> tuple[float, float]:
        """Commit one step and return (max density change, physical design volume).

        The input gradients must already be in design space. Fixed cells are
        excluded from the volume sum. An infeasible target leaves the grid intact.
        """
        if not isfinite(target_volume) or target_volume < 0:
            raise ValueError("The volume target must be finite and nonnegative.")
        if not 0 <= move <= 1:
            raise ValueError("The OC move limit must be between 0 and 1.")

        lower, upper = 0.0, 1e9
        if self._trial(upper, move) > target_volume:
            raise ValueError("The volume target is infeasible within the OC move and multiplier bounds.")
        volume = self._trial(lower, move)
        if volume <= target_volume:
            return float(self._accept()), volume

        while (upper - lower) / (upper + lower) > 1e-3:
            midpoint = (lower + upper) * 0.5
            if self._trial(midpoint, move) > target_volume:
                lower = midpoint
            else:
                upper = midpoint

        # The upper side of the bracket is the feasible trial.
        volume = self._trial(upper, move)
        return float(self._accept()), volume
