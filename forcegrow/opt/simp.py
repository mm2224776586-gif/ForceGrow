"""SIMP compliance and sensitivities on the physical density field."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import DESIGN, SOLID, Grid
from forcegrow.fem.operator import _young_modulus, element_energy
from forcegrow.fem.pcg import PCGState
from forcegrow.geom.case import Case, rasterize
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
    grid: Grid, *, emin: float = config.EMIN, penal: float = config.PENAL,
    correction: ti.Field | None = None,
) -> float:
    """Evaluate compliance from the equilibrium u and fill physical dc and dv."""
    element_energy(grid, correction=correction)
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


@dataclass(frozen=True)
class IterationStats:
    """Metrics for one accepted optimization step, with times in seconds."""

    it: int
    c: float
    vol: float
    change: float
    pcg_iters: int
    t_fem: float
    t_total: float
    pcg_residual: float
    penal: float


class Optimizer:
    """Solve equilibrium and apply one filtered SIMP/OC update at a time."""

    def __init__(
        self,
        grid: Grid,
        *,
        volfrac: float = 0.3,
        vol_box_frac: float | None = None,
        rmin: float = 1.5,
        move: float = 0.2,
        max_iter: int = 120,
        continuation: bool = False,
        heaviside_beta: float = 0.0,
        symmetry: tuple[bool, bool, bool] = (False, False, False),
    ) -> None:
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")
        self.grid = grid
        self.move = move
        self.max_iter = max_iter
        self.target_beta = float(max(0.0, heaviside_beta))
        self.symmetry = symmetry
        self.history: list[IterationStats] = []
        mask = grid.mask.to_numpy()
        design = mask == DESIGN
        design_count = int(np.count_nonzero(design))
        if design_count == 0:
            raise ValueError("The grid must have at least one design cell.")

        self.target_volume = (
            volfrac * design_count if vol_box_frac is None else vol_box_frac * mask.size
        )
        if not 0 <= self.target_volume <= design_count:
            raise ValueError("The material budget must fit in the design cells.")
        density = np.where(design, self.target_volume / design_count, mask == SOLID)
        dtype = np.float32 if grid.rho.dtype == ti.f32 else np.float64
        grid.rho.from_numpy(density.astype(dtype))

        init_beta = (1.0 if continuation else self.target_beta) if self.target_beta > 0 else 0.0
        self.density_filter = DensityFilter(grid, rmin, beta=init_beta)
        self.density_filter.apply()
        self.oc = OCUpdater(self.density_filter)
        self.pcg = PCGState(grid, penal=1.0 if continuation else config.PENAL)
        self._stage_steps = 0

    @classmethod
    def from_case(cls, case: Case) -> "Optimizer":
        """Rasterize a case and set up its optimizer on the active runtime."""
        mask, free, force = rasterize(case)
        grid = Grid(*case.res)
        dtype = np.float32 if grid.rho.dtype == ti.f32 else np.float64
        grid.mask.from_numpy(mask)
        grid.free.from_numpy(free.astype(dtype, copy=False))
        grid.f.from_numpy(force.astype(dtype, copy=False))
        if case.volfrac is None and case.vol_box_frac is None:
            raise ValueError("The case must define a volume fraction or a box volume fraction.")
        return cls(
            grid,
            volfrac=0.3 if case.volfrac is None else case.volfrac,
            vol_box_frac=case.vol_box_frac,
            rmin=case.rmin,
            max_iter=case.max_iter,
            continuation=case.continuation,
            heaviside_beta=case.heaviside_beta,
            symmetry=case.symmetry,
        )

    @property
    def done(self) -> bool:
        """Return whether the change criterion or outer iteration limit was reached."""
        beta_done = self.density_filter.beta >= self.target_beta - 1e-9
        return len(self.history) >= self.max_iter or (
            bool(self.history)
            and self.history[-1].penal == config.PENAL
            and beta_done
            and self.history[-1].change < 0.01
        )

    def seed_design(self, source: np.ndarray) -> None:
        """Project a positive starting guess onto the current mask and material budget."""
        grid = self.grid
        if (source.shape != grid.element_shape or not np.all(np.isfinite(source))
                or np.any((source < 0) | (source > 1))):
            raise ValueError("Seed must contain finite design densities in [0, 1] on the case grid.")
        mask = grid.mask.to_numpy()
        design = mask == DESIGN
        dtype = grid.rho.to_numpy().dtype
        passive = (mask == SOLID).astype(dtype)
        delta = np.where(design, np.maximum(source, 1e-5), 0).astype(dtype)

        def apply(factor: float) -> float:
            grid.rho.from_numpy(passive + dtype.type(factor) * delta)
            self.density_filter.apply()
            return grid.rho_phys.to_numpy()[design].sum(dtype=np.float64)

        if apply(1.0) <= self.target_volume:
            return
        if apply(0.0) >= self.target_volume:
            raise ValueError("Passive solids already fill the filtered design budget.")
        lo, hi = 0.0, 1.0
        for _ in range(20):
            factor = (lo + hi) / 2
            if apply(factor) > self.target_volume:
                hi = factor
            else:
                lo = factor
        apply(lo)

    def _require_convergence(self) -> None:
        if not self.pcg.converged:
            raise RuntimeError(
                f"PCG failed before OC step {len(self.history) + 1}: "
                f"{self.pcg.iterations} iterations, relative residual {self.pcg.relative_residual:.3e}."
            )

    def _sensitivities(self) -> float:
        return compliance_and_sensitivities(
            self.grid, emin=self.pcg.emin, penal=self.pcg.penal,
            correction=self.pcg.displacement_correction,
        )

    def _symmetrize_gradients(self) -> None:
        if not any(self.symmetry):
            return
        dc = self.grid.dc.to_numpy()
        dv = self.grid.dv.to_numpy()
        for axis, active in enumerate(self.symmetry):
            if active:
                dc = 0.5 * (dc + np.flip(dc, axis=axis))
                dv = 0.5 * (dv + np.flip(dv, axis=axis))
        self.grid.dc.from_numpy(dc)
        self.grid.dv.from_numpy(dv)

    def step(self) -> IterationStats:
        """Apply one OC update after PCG converges and record the iteration."""
        stats = next(self.step_in_batches(self.pcg.max_iter))
        assert stats is not None
        return stats

    def step_in_batches(self, batch_size: int) -> Iterator[IterationStats | None]:
        """Yield between PCG batches, then yield the accepted optimization step."""
        if self.done:
            raise RuntimeError("The optimization is already complete.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if self.pcg.penal < config.PENAL and self._stage_steps and (
            self._stage_steps >= 20 or self.history[-1].change < 0.01
        ):
            self.pcg.penal += 0.5
            self._stage_steps = 0
        elif (
            self.pcg.penal >= config.PENAL
            and self.density_filter.beta < self.target_beta
            and self._stage_steps >= 22
        ):
            self.density_filter.beta = min(self.target_beta, max(2.0, self.density_filter.beta * 2.0))
            self.density_filter.apply()
            self._stage_steps = 0
        started = perf_counter()
        self.pcg.start()
        t_fem = perf_counter() - started
        while not self.pcg.converged and self.pcg.iterations < self.pcg.max_iter:
            started = perf_counter()
            self.pcg.iterate(batch_size)
            t_fem += perf_counter() - started
            if not self.pcg.converged and self.pcg.iterations < self.pcg.max_iter:
                yield None
        self._require_convergence()
        yield self.finish_update(t_fem)

    def finish_update(self, t_fem: float) -> IterationStats:
        """Apply one OC step from a finished equilibrium solve and log its residual."""
        started = perf_counter()
        compliance = self._sensitivities()
        self.density_filter.backpropagate()
        self._symmetrize_gradients()
        change, volume = self.oc.update(self.target_volume, move=self.move)
        stats = IterationStats(
            it=len(self.history) + 1, c=compliance, vol=volume, change=change,
            pcg_iters=self.pcg.iterations, t_fem=t_fem, t_total=t_fem + perf_counter() - started,
            pcg_residual=self.pcg.relative_residual,
            penal=self.pcg.penal,
        )
        self.history.append(stats)
        self._stage_steps += 1
        return stats

    def evaluate_compliance(self) -> float:
        """Resolve the current density and report its compliance without an OC step."""
        self.pcg.solve()
        self._require_convergence()
        return self._sensitivities()
