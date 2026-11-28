"""Compare cold-start PCG preconditioners on identical physical density fields."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import taichi as ti

from cases import bridge, torsion_tower
from forcegrow import config
from forcegrow.geom.case import Case
from forcegrow.fem.pcg import PCGState
from forcegrow.opt.simp import Optimizer


def measure(case: Case, density: np.ndarray, repeats: int, max_iter: int) -> dict:
    """Time synchronized solves including coarse setup, excluding JIT and allocations."""
    opt = Optimizer.from_case(case)
    grid = opt.grid
    grid.rho_phys.from_numpy(density)
    result = {}
    for method in ("jacobi", "gmg"):
        solver = PCGState(grid, preconditioner=method, max_iter=max_iter)
        elapsed, iters, residuals, costs = [], [], [], []
        for run in range(repeats + 1):
            grid.u.fill(0)
            ti.sync()
            start = perf_counter()
            _, steps = solver.solve()
            ti.sync()
            seconds = perf_counter() - start
            if run:
                elapsed.append(seconds)
                iters.append(steps)
                residuals.append(solver.relative_residual)
                u = grid.u.to_numpy().astype(np.float64)
                if solver.displacement_correction is not None:
                    u += solver.displacement_correction.to_numpy()
                costs.append(float(np.sum(u * grid.f.to_numpy())))
        result[method] = dict(seconds=elapsed, median_seconds=median(elapsed), steps=iters,
                              residual=residuals, compliance=costs, tol=solver.tol,
                              all_converged=all(r <= solver.tol for r in residuals))
    return result


def main() -> None:
    """Load a saved optimized field and record both solvers' timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["bridge_showcase", "torsion_tower"])
    parser.add_argument("density", type=Path)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=6000)
    args = parser.parse_args()
    config.init()
    case = (bridge.build_showcase if args.case == "bridge_showcase" else torsion_tower.build)(args.scale)
    with np.load(args.density) as data:
        result = measure(case, data["rho_phys"], args.repeat, args.max_iter)
    print(json.dumps(dict(shape=case.res, max_iter=args.max_iter, **result), indent=2))


if __name__ == "__main__":
    main()
