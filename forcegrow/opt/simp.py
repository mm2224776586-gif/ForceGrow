"""SIMP compliance and sensitivities on the physical density field."""

import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import DESIGN, Grid
from forcegrow.fem.operator import _young_modulus, element_energy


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
