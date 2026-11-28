"""Run the 60×20×4 cantilever benchmark described in the project plan."""

import argparse
import csv
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from forcegrow import config
from forcegrow.geom.case import Case, Load, Support
from forcegrow.geom.sdf import box
from forcegrow.opt.simp import IterationStats, Optimizer


def build(scale: float = 1.0) -> Case:
    """Build the cantilever case with the left face fixed and a loaded end edge."""
    nx, ny, nz = (max(1, round(size * scale)) for size in (60, 20, 4))
    return Case(
        name="cantilever",
        res=(nx, ny, nz),
        supports=[Support(box((0, 0, 0), (0, ny, nz)))],
        loads=[Load(box((nx, 0, 0), (nx, 0, nz)), (0, -5, 0))],
        volfrac=0.3,
        rmin=1.5 * scale,
        max_iter=120,
        continuation=False,
    )


def create_optimizer() -> Optimizer:
    """Set up the standard cantilever on the active Taichi backend."""
    return Optimizer.from_case(build())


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
