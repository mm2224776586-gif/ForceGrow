"""Benchmark one CUDA PCG solve on three uniform-density cantilevers."""

from time import perf_counter

import numpy as np
import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import Grid
from forcegrow.fem.pcg import PCGState

_SIZES = ((24, 8, 8), (48, 16, 16), (96, 32, 16))


def _benchmark(shape: tuple[int, int, int]) -> tuple[float, int, float, bool]:
    grid = Grid(*shape)
    grid.rho.fill(0.3)
    grid.rho_phys.fill(0.3)
    free = np.ones((*grid.node_shape, 3), dtype=np.float32)
    free[0] = 0
    load = np.zeros_like(free)
    load[-1, 0, :, 1] = -1.0
    grid.free.from_numpy(free)
    grid.f.from_numpy(load)
    solver = PCGState(grid)

    # Warm this grid's kernels, then reset the initial guess outside the timer.
    solver.solve()
    grid.u.fill(0.0)
    ti.sync()

    start = perf_counter()
    converged, iterations = solver.solve()
    ti.sync()
    elapsed_ms = 1000 * (perf_counter() - start)
    return elapsed_ms, iterations, solver.relative_residual, converged


def main() -> None:
    """Print synchronized timings and residuals for all three grid sizes."""
    config.init()
    print("CUDA f32 | rho=0.3 | tol=1e-4 | zero displacement initial guess")
    print("| Grid | Solve (ms) | PCG iterations | Relative residual | Converged |")
    print("| --- | ---: | ---: | ---: | --- |")
    for shape in _SIZES:
        elapsed_ms, iterations, residual, converged = _benchmark(shape)
        size = "x".join(map(str, shape))
        print(
            f"| {size} | {elapsed_ms:.3f} | {iterations} | {residual:.3e} | "
            f"{'yes' if converged else 'no'} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
