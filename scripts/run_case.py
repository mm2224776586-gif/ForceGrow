"""Run a ForceGrow case headlessly and export its history and final mesh."""

import argparse
import csv
from dataclasses import asdict, fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cases import bridge, cantilever, shelf_bracket, stool
from forcegrow import config
from forcegrow.fem.grid import DESIGN, Grid
from forcegrow.geom.case import Case, make_case
from forcegrow.geom.export import write_obj
from forcegrow.geom.marching_cubes import MarchingCubes
from forcegrow.geom.mesh_post import (
    export_surface, is_watertight, signed_volume,
)
from forcegrow.opt.simp import IterationStats, Optimizer
from forcegrow.viz.stress import solved_stress

_BUILDERS = {
    "cantilever": cantilever.build, "bridge_a": bridge.build_a,
    "bridge_b": bridge.build_b, "bridge_b_wide": bridge.build_wide,
    "shelf_bracket": shelf_bracket.build, "stool": stool.build,
}


def _frame(grid: Grid) -> np.ndarray:
    density = np.clip(grid.rho_phys.to_numpy(), 0, 1)
    return np.rint(density * 255).astype(np.uint8)


def _run(case: Case, scale: float, out: Path, stride: int) -> None:
    optimizer = Optimizer.from_case(case)
    grid = optimizer.grid
    design = grid.mask.to_numpy() == DESIGN
    change = 0.0
    volume = float(grid.rho_phys.to_numpy()[design].sum(dtype=np.float64))
    snapshots = []
    stress_frames, stress_scales = [], []
    metadata = []

    while not optimizer.done:
        index = len(optimizer.history)
        density = grid.rho_phys.to_numpy() if index % stride == 0 else None
        stats = optimizer.step()
        if density is not None:
            # The next solve measures the same density as the saved frame.
            snapshots.append(np.rint(density.clip(0, 1) * 255).astype(np.uint8))
            vm, upper = solved_stress(optimizer, density)
            stress_frames.append(vm)
            stress_scales.append(upper)
            metadata.append((index, stats.c, volume, change, stats.pcg_iters))
        volume, change = stats.vol, stats.change
        if stats.it == 1 or stats.it % 10 == 0 or optimizer.done:
            print(
                f"it={stats.it:3d} c={stats.c:.6f} vol={stats.vol:.3f} "
                f"change={stats.change:.4f} residual={stats.pcg_residual:.2e}",
                flush=True,
            )

    final_c = optimizer.evaluate_compliance()
    last = optimizer.history[-1]
    snapshots.append(_frame(grid))
    vm, upper = solved_stress(optimizer, grid.rho_phys.to_numpy())
    stress_frames.append(vm)
    stress_scales.append(upper)
    metadata.append((last.it, final_c, volume, change, optimizer.pcg.iterations))
    surface = MarchingCubes(case.res).from_density(grid.rho_phys)
    mesh = export_surface(surface, case.solid)

    case_data = {
        "name": case.name,
        "res": case.res,
        "scale": scale,
        "mm_per_cell": case.mm_per_cell,
        "volfrac": case.volfrac,
        "vol_box_frac": case.vol_box_frac,
        "target_volume": optimizer.target_volume,
        "rmin": case.rmin,
        "move": optimizer.move,
        "max_iter": case.max_iter,
        "save_every": stride,
        "pcg_tol": optimizer.pcg.tol,
        "pcg_max_iter": optimizer.pcg.max_iter,
        "iterations": last.it,
        "final_compliance": final_c,
        "final_design_volume": volume,
        "final_pcg_residual": optimizer.pcg.relative_residual,
        "mesh": {
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.faces),
            "watertight": is_watertight(mesh),
            "signed_volume": signed_volume(mesh),
        },
    }
    case_data["final_material_volume"] = float(grid.rho_phys.to_numpy().sum(dtype=np.float64))
    if case.name in ("bridge_a", "bridge_b", "bridge_b_wide"):
        deck_top = round(14 * scale)
        vertical = grid.u.to_numpy()[:, deck_top, :, 1].astype(np.float64)
        low = optimizer.pcg.displacement_correction
        if low is not None:
            vertical += low.to_numpy()[:, deck_top, :, 1]
        case_data["max_deck_vertical_displacement"] = float(np.abs(vertical).max())
    it, costs, volumes, changes, pcg_iters = zip(*metadata, strict=True)
    out.mkdir(parents=True, exist_ok=True)
    # Stage all outputs before replacing the corresponding files in out.
    with TemporaryDirectory(prefix=".forcegrow-", dir=out) as temporary:
        staging = Path(temporary)
        np.savez_compressed(
            staging / "history.npz", frames=np.stack(snapshots),
            it=it, c=costs, vol=volumes, change=changes, pcg_iters=pcg_iters,
            stress=np.stack(stress_frames), stress_p95=stress_scales,
        )
        with (staging / "log.csv").open("w", encoding="utf-8", newline="") as stream:
            logger = csv.DictWriter(stream, fieldnames=[field.name for field in fields(IterationStats)])
            logger.writeheader()
            logger.writerows(asdict(stats) for stats in optimizer.history)
        write_obj(mesh, staging / "final.obj", mm_per_cell=case.mm_per_cell)
        (staging / "case.json").write_text(json.dumps(case_data, indent=2) + "\n", encoding="utf-8")
        for name in ("history.npz", "log.csv", "final.obj", "case.json"):
            (staging / name).replace(out / name)

    print(f"Saved {len(snapshots)} frames and {len(mesh.faces)} triangles under {out}.")
    print(f"Final compliance {final_c:.6f}, residual {optimizer.pcg.relative_residual:.3e}.")


def main() -> None:
    """Optimize one registered case and export its headless run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=_BUILDERS)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--save-every", type=int, default=2)
    args = parser.parse_args()
    if args.save_every < 1:
        parser.error("--save-every must be positive.")
    case = make_case(_BUILDERS[args.case], args.scale)
    config.init()
    out = args.out if args.out is not None else Path("results") / f"{args.case}_headless"
    _run(case, args.scale, out, args.save_every)


if __name__ == "__main__":
    main()
