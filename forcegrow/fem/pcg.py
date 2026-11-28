"""Resumable conjugate gradients with Jacobi or a geometric V-cycle on the free DOFs."""

from math import isfinite, sqrt

import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import Grid
from forcegrow.fem.multigrid import GeometricMultigrid
from forcegrow.fem.operator import build_diag, matvec
from forcegrow.fem.residual import ResidualOperator


@ti.func
def _dot64(a, b):
    return ti.cast(a, ti.f64).dot(ti.cast(b, ti.f64))


@ti.kernel
def _project_displacement(grid: ti.template()):
    for node in ti.grouped(grid.u):
        grid.u[node] = grid.u[node] * grid.free[node]


@ti.kernel
def _initialize_search(grid: ti.template()) -> ti.types.vector(3, ti.f64):
    rz = ti.cast(0.0, ti.f64)
    residual_squared = ti.cast(0.0, ti.f64)
    load_squared = ti.cast(0.0, ti.f64)
    for node in ti.grouped(grid.r):
        load = grid.f[node] * grid.free[node]
        residual = load - grid.Ap[node]
        preconditioned = residual / grid.diag[node]
        grid.r[node] = residual
        grid.z[node] = preconditioned
        grid.p[node] = preconditioned
        rz += _dot64(residual, preconditioned)
        residual_squared += _dot64(residual, residual)
        load_squared += _dot64(load, load)
    return ti.Vector([rz, residual_squared, load_squared])


@ti.kernel
def _curvature(grid: ti.template()) -> ti.f64:
    result = ti.cast(0.0, ti.f64)
    for node in ti.grouped(grid.p):
        result += _dot64(grid.p[node], grid.Ap[node])
    return result


@ti.kernel
def _advance_solution(
    grid: ti.template(), correction: ti.template(), compensated: ti.template(), alpha: ti.f64,
) -> ti.types.vector(2, ti.f64):
    rz = ti.cast(0.0, ti.f64)
    residual_squared = ti.cast(0.0, ti.f64)
    step = ti.cast(alpha, grid.u.dtype)
    for node in ti.grouped(grid.u):
        increment = step * grid.p[node]
        if ti.static(compensated):
            # Kahan update retains corrections too small to store in grid.u.
            previous = grid.u[node]
            adjusted = increment + correction[node]
            updated = previous + adjusted
            correction[node] = adjusted - (updated - previous)
            grid.u[node] = updated
        else:
            grid.u[node] += increment
        residual = grid.r[node] - step * grid.Ap[node]
        preconditioned = residual / grid.diag[node]
        grid.r[node] = residual
        grid.z[node] = preconditioned
        rz += _dot64(residual, preconditioned)
        residual_squared += _dot64(residual, residual)
    return ti.Vector([rz, residual_squared])


@ti.kernel
def _advance_direction(grid: ti.template(), beta: ti.f64):
    weight = ti.cast(beta, grid.p.dtype)
    for node in ti.grouped(grid.p):
        grid.p[node] = grid.z[node] + weight * grid.p[node]


class PCGState:
    """Solve one stiffness system in batches, using grid.u as a warm start."""

    def __init__(
        self,
        grid: Grid,
        *,
        tol: float = 1e-4,
        max_iter: int = 2000,
        check_every: int = 10,
        preconditioner: str = 'jacobi',
        emin: float = config.EMIN,
        penal: float = config.PENAL,
    ) -> None:
        if not isfinite(tol) or tol <= 0 or min(max_iter, check_every) < 1:
            raise ValueError("tol, max_iter, and check_every must be positive.")

        if preconditioner not in ('jacobi', 'gmg'):
            raise ValueError('Choose jacobi or gmg.')
        self.multigrid = GeometricMultigrid(grid) if preconditioner == 'gmg' else None
        self.grid = grid
        self.tol = tol
        self.max_iter = max_iter
        self.check_every = check_every
        self.emin = emin
        self.penal = penal
        self.iterations = 0
        self.converged = False
        self.relative_residual = float("inf")
        self._started = False
        self._rz = 0.0
        self._load_squared = 0.0
        self.displacement_correction = None
        self._residual_operator = None
        if grid.u.dtype == ti.f32:
            self.displacement_correction = ti.Vector.field(3, dtype=ti.f32, shape=grid.node_shape)
            self._residual_operator = ResidualOperator(grid)

    def _restart_search(self) -> None:
        grid = self.grid
        if self._residual_operator is None:
            matvec(grid, grid.u, grid.Ap, emin=self.emin, penal=self.penal)
        else:
            self._residual_operator.apply(self.displacement_correction, self.emin, self.penal)
        self._rz, residual_squared, self._load_squared = map(float, _initialize_search(grid))
        if self.multigrid is not None:
            self._rz = self.multigrid.apply()
            grid.p.copy_from(grid.z)
        if not isfinite(residual_squared + self._load_squared):
            raise RuntimeError("PCG encountered a non-finite initial residual.")

        if self._load_squared == 0:
            # The homogeneous supported system has the exact solution u = 0.
            for field in (grid.u, grid.r, grid.z, grid.p, grid.Ap):
                field.fill(0.0)
            if self.displacement_correction is not None:
                self.displacement_correction.fill(0.0)
            self.relative_residual = 0.0
        else:
            self.relative_residual = sqrt(residual_squared / self._load_squared)
        self.converged = self.relative_residual <= self.tol

    def start(self) -> None:
        """Start a new system using the current displacement, density and supports."""
        self._started = False
        self.iterations = 0
        if self.displacement_correction is not None:
            self.displacement_correction.fill(0.0)
        _project_displacement(self.grid)
        build_diag(self.grid, emin=self.emin, penal=self.penal)
        if self.multigrid is not None:
            self.multigrid.update(self.emin, self.penal)
        self._restart_search()
        self._started = True

    def iterate(self, n: int) -> tuple[bool, int]:
        """Advance by up to n iterations and return convergence and total iterations."""
        if not self._started:
            raise RuntimeError("Call start() before iterate().")
        grid = self.grid
        for _ in range(min(n, self.max_iter - self.iterations)):
            if self.converged:
                break
            matvec(grid, grid.p, grid.Ap, emin=self.emin, penal=self.penal)
            curvature = _curvature(grid)
            if not isfinite(curvature) or curvature <= 0:
                raise RuntimeError("PCG lost positive curvature. Check supports and stiffness.")

            rz, residual_squared = map(
                float, _advance_solution(
                    grid, self.displacement_correction, self.displacement_correction is not None,
                    self._rz / curvature,
                )
            )
            if not isfinite(rz + residual_squared):
                raise RuntimeError("PCG encountered a non-finite residual.")
            self.iterations += 1
            self.relative_residual = sqrt(residual_squared / self._load_squared)

            at_limit = self.iterations == self.max_iter
            check_due = self.iterations % self.check_every == 0 or rz == 0
            if at_limit or (check_due and self.relative_residual <= self.tol):
                # Verify convergence against f - K u and restart if recurrence drifted.
                self._restart_search()
            else:
                if self.multigrid is not None:
                    rz = self.multigrid.apply()
                _advance_direction(grid, rz / self._rz)
                self._rz = rz
        return self.converged, self.iterations

    def solve(self) -> tuple[bool, int]:
        """Start and run the solve up to convergence or the iteration limit."""
        self.start()
        return self.iterate(self.max_iter)
