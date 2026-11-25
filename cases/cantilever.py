"""Run the 60×20×4 cantilever benchmark described in the project plan."""

import argparse
import csv
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from forcegrow import config
from forcegrow.fem.grid import Grid
from forcegrow.opt.simp import IterationStats, Optimizer


def create_optimizer() -> Optimizer:
    """Set up the all-design cantilever on the active Taichi backend."""
    grid = Grid(60, 20, 4)
    free = np.ones((*grid.node_shape, 3), dtype=np.float32)
    free[0] = 0
    load = np.zeros_like(free)
    load[-1, 0, :, 1] = -1.0
    grid.free.from_numpy(free)
    grid.f.from_numpy(load)
    return Optimizer(grid, volfrac=0.3, rmin=1.5, max_iter=120)


def main() -> None:
    """Run the CUDA case and write the iteration log and final density."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/cantilever"))
    args = parser.parse_args()

    config.init()
    optimizer = create_optimizer()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "log.csv").open("w", encoding="utf-8", newline="") as stream:
        log = csv.DictWriter(stream, fieldnames=[field.name for field in fields(IterationStats)])
        log.writeheader()
        while not optimizer.done:
            result = optimizer.step()
            log.writerow(asdict(result))
            stream.flush()
            if result.it == 1 or result.it % 10 == 0 or optimizer.done:
                print(
                    f"it={result.it:3d} c={result.c:.6f} vol={result.vol:.3f} "
                    f"change={result.change:.4f} pcg={result.pcg_iters} "
                    f"residual={result.pcg_residual:.2e}",
                    flush=True,
                )

    compliance = optimizer.evaluate_compliance()
    np.savez_compressed(
        args.out / "final.npz",
        rho_phys=optimizer.grid.rho_phys.to_numpy(),
        compliance=compliance,
        pcg_residual=optimizer.pcg.relative_residual,
    )
    print(f"Final compliance: {compliance:.6f}; residual: {optimizer.pcg.relative_residual:.3e}")


if __name__ == "__main__":
    main()
