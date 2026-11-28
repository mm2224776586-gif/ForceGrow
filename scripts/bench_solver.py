"""Benchmark one CUDA PCG solve on three uniform-density cantilevers."""

from time import perf_counter

import numpy as np
import taichi as ti

from forcegrow import config
from forcegrow.fem.grid import Grid
from forcegrow.fem.pcg import PCGState

SIZES = ((24, 8, 8), (48, 16, 16), (96, 32, 16))


def cantilever_fields(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the uniform physical density, free-DOF mask and nodal load."""
    rho_phys = np.full(shape, 0.3, dtype=np.float32)
    node_shape = tuple(size + 1 for size in shape)
    free = np.ones((*node_shape, 3), dtype=bool)
    free[0] = False
    load = np.zeros(free.shape, dtype=np.float32)
    load[-1, 0, :, 1] = -1.0
    return rho_phys, free, load


def cantilever_solver(rho_phys: np.ndarray, free: np.ndarray, load: np.ndarray) -> PCGState:
    """Upload a benchmark cantilever and construct the default offline PCG solver."""
    grid = Grid(*rho_phys.shape)
    grid.rho.from_numpy(rho_phys)
    grid.rho_phys.from_numpy(rho_phys)
    grid.free.from_numpy(free.astype(np.float32))
    grid.f.from_numpy(load)
    return PCGState(grid)


def _benchmark(shape: tuple[int, int, int]) -> tuple[float, int, float, bool]:
    solver = cantilever_solver(*cantilever_fields(shape))

    # Warm this grid's kernels, then reset the initial guess outside the timer.
    solver.solve()
    solver.grid.u.fill(0.0)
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
    for shape in SIZES:
        elapsed_ms, iterations, residual, converged = _benchmark(shape)
        size = "x".join(map(str, shape))
        print(
            f"| {size} | {elapsed_ms:.3f} | {iterations} | {residual:.3e} | "
            f"{'yes' if converged else 'no'} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
