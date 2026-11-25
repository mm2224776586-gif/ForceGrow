"""Matrix-free stiffness operations on a regular Hex8 grid."""

import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import Grid, OFFSET


@ti.func
def _element_displacements(
    x: ti.template(), correction: ti.template(), compensated: ti.template(),
    cell, dtype: ti.template(),
):
    displacement = ti.Vector.zero(dtype, 24)
    # A uniform translation has zero stiffness. Subtract it before the
    # element product so bending strains do not cancel large absolute values.
    origin = x[cell]
    for node in ti.static(range(1, 8)):
        corner = cell + ti.Vector(OFFSET[node])
        value = x[corner] - origin
        if ti.static(compensated):
            value += correction[corner] - correction[cell]
        for component in ti.static(range(3)):
            displacement[3 * node + component] = value[component]
    return displacement


@ti.func
def _element_product(k0: ti.template(), displacement):
    response = ti.Vector.zero(k0.dtype, 24)
    for a in ti.static(range(3, 24)):
        for b in range(3, 24):
            response[a] += k0[a, b] * displacement[b]
        # Reconstruct the anchor force to preserve translational equilibrium.
        response[a % 3] -= response[a]
    return response


@ti.func
def _young_modulus(rho_phys, emin, penal):
    return emin + rho_phys**penal * (config.E0 - emin)


@ti.kernel
def _matvec(
    grid: ti.template(), x: ti.template(), y: ti.template(),
    correction: ti.template(), compensated: ti.template(), emin: ti.f64, penal: ti.f64,
):
    for node in ti.grouped(y):
        y[node] = ti.Vector.zero(grid.k0.dtype, 3)
    for cell in ti.grouped(grid.rho_phys):
        young = _young_modulus(
            grid.rho_phys[cell], ti.cast(emin, grid.k0.dtype), ti.cast(penal, grid.k0.dtype)
        )
        displacement = _element_displacements(x, correction, compensated, cell, grid.k0.dtype)
        response = _element_product(grid.k0, displacement)
        for a in ti.static(range(24)):
            node = cell + ti.Vector(OFFSET[a // 3])
            ti.atomic_add(y[node][a % 3], young * response[a])
    for node in ti.grouped(y):
        y[node] = y[node] * grid.free[node]


@ti.kernel
def _build_diag(grid: ti.template(), emin: ti.f64, penal: ti.f64):
    for node in ti.grouped(grid.diag):
        grid.diag[node] = ti.Vector.zero(grid.k0.dtype, 3)
    for cell in ti.grouped(grid.rho_phys):
        young = _young_modulus(
            grid.rho_phys[cell], ti.cast(emin, grid.k0.dtype), ti.cast(penal, grid.k0.dtype)
        )
        for a in ti.static(range(24)):
            node = cell + ti.Vector(OFFSET[a // 3])
            ti.atomic_add(grid.diag[node][a % 3], young * grid.k0[a, a])
    for node in ti.grouped(grid.diag):
        for component in ti.static(range(3)):
            if grid.free[node][component] == 0:
                grid.diag[node][component] = 1.0


@ti.kernel
def _element_energy(grid: ti.template(), correction: ti.template(), compensated: ti.template()):
    for cell in ti.grouped(grid.ce):
        displacement = _element_displacements(grid.u, correction, compensated, cell, grid.k0.dtype)
        response = _element_product(grid.k0, displacement)
        grid.ce[cell] = displacement.dot(response)


def matvec(
    grid: Grid,
    x: ti.Field,
    y: ti.Field,
    *,
    correction: ti.Field | None = None,
    emin: float = config.EMIN,
    penal: float = config.PENAL,
) -> None:
    """Write K_ff x to y, optionally including the low part of x."""
    _matvec(grid, x, y, correction, correction is not None, emin, penal)


def build_diag(
    grid: Grid, *, emin: float = config.EMIN, penal: float = config.PENAL
) -> None:
    """Set the Jacobi diagonal from the physical density, using 1 on fixed DOFs."""
    _build_diag(grid, emin, penal)


def element_energy(grid: Grid, *, correction: ti.Field | None = None) -> None:
    """Write the unweighted quadratic form u_e^T k0 u_e to each cell's ce."""
    _element_energy(grid, correction, correction is not None)
