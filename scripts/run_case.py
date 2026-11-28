"""Run a ForceGrow case headlessly and export its history and final mesh."""

import argparse
import csv
from dataclasses import asdict, fields, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import taichi as ti

from cases import bridge, bridge_deck, canopy, cantilever, shelf_bracket, stool, torsion_tower
from forcegrow import config
from forcegrow.fem.multigrid import GeometricMultigrid
from forcegrow.fem.grid import DESIGN
from forcegrow.geom.case import Case, make_case
from forcegrow.geom.export import write_obj
from forcegrow.geom.marching_cubes import MarchingCubes
from forcegrow.geom.mesh_post import (
    Mesh, calibrated_surface, export_surface, is_watertight, refined_density, signed_volume,
)
from forcegrow.geom.sdf import SDF
from forcegrow.opt.simp import IterationStats, Optimizer
from forcegrow.viz.stress import solved_stress

_BUILDERS = {
    "cantilever": cantilever.build, "bridge_a": bridge.build_a,
    "bridge_b": bridge.build_b, "bridge_b_wide": bridge.build_wide, "bridge_c": bridge.build_c,
    "deck_a": bridge_deck.build_a, "deck_b": bridge_deck.build_b,
    "shelf_bracket": shelf_bracket.build, "stool": stool.build,
    "canopy": canopy.build, "bridge_showcase": bridge.build_showcase,
    "bracket_showcase": shelf_bracket.build_showcase, "stool_showcase": stool.build_showcase,
    "torsion_tower": torsion_tower.build,
}


def _frame(density: np.ndarray) -> np.ndarray:
    return np.rint(density.clip(0, 1) * 255).astype(np.uint8)


def _load_seed(optimizer: Optimizer, path: Path) -> None:
    with np.load(path, allow_pickle=False) as data:
        optimizer.seed_design(data["rho"])


def export_density_mesh(
    density: ti.Field, solid: list[SDF], upsample: int, *, mask: np.ndarray | None = None,
    metrics: dict | None = None, void: list[SDF] | None = None,
) -> Mesh:
    """Extract grid-space geometry and optionally record the calibrated threshold."""
    if upsample < 1:
        raise ValueError("upsample must be a positive integer.")
    if upsample == 1:
        return export_surface(MarchingCubes(tuple(density.shape)).from_density(density), solid)
    source = density.to_numpy()
    if mask is None:
        # Older callers only supply density. Exact endpoints remain fixed.
        mask = np.where(source == 0, 2, np.where(source == 1, 1, 0)).astype(np.uint8)
    refined = refined_density(source, mask, upsample)
    field = ti.field(ti.f32, shape=refined.shape)
    field.from_numpy(refined)
    extractor = MarchingCubes(tuple(refined.shape))
    target = float(source.sum(dtype=np.float64))
    mesh, iso = calibrated_surface(lambda level: extractor.from_density(field, level),
                                   target, solid, upsample, void or ())
    if metrics is not None:
        metrics.update(iso=iso, relative_volume_error=abs(signed_volume(mesh) / target - 1))
    return mesh


def _run(
    case: Case, scale: float, out: Path, stride: int, seed: Path | None = None, upsample: int = 1,
) -> None:
    optimizer = Optimizer.from_case(case)
    if case.name == 'bridge_showcase':
        optimizer.pcg.multigrid = GeometricMultigrid(optimizer.grid)
    if seed is not None:
        _load_seed(optimizer, seed)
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
            snapshots.append(_frame(density))
            vm, upper = solved_stress(optimizer, density)
            stress_frames.append(vm)
            stress_scales.append(upper)
            metadata.append((index, stats.c, volume, change, stats.pcg_iters, stats.penal))
        volume, change = stats.vol, stats.change
        if stats.it == 1 or stats.it % 10 == 0 or optimizer.done:
            print(
                f"it={stats.it:3d} p={stats.penal:.1f} c={stats.c:.6f} vol={stats.vol:.3f} "
                f"change={stats.change:.4f} residual={stats.pcg_residual:.2e}",
                flush=True,
            )

    optimizer.pcg.penal = config.PENAL
    final_c = optimizer.evaluate_compliance()
    last = optimizer.history[-1]
    final_density = grid.rho_phys.to_numpy()
    snapshots.append(_frame(final_density))
    vm, upper = solved_stress(optimizer, final_density)
    stress_frames.append(vm)
    stress_scales.append(upper)
    metadata.append((last.it, final_c, volume, change, optimizer.pcg.iterations, optimizer.pcg.penal))
    mesh_metrics = {}
    mesh = export_density_mesh(grid.rho_phys, case.solid, upsample, mask=grid.mask.to_numpy(), metrics=mesh_metrics, void=case.void)

    case_data = {
        "name": case.name,
        "res": case.res,
        "scale": scale,
        "mm_per_cell": case.mm_per_cell,
        "upsample": upsample,
        "volfrac": case.volfrac,
        "vol_box_frac": case.vol_box_frac,
        "target_volume": optimizer.target_volume,
        "rmin": case.rmin,
        "move": optimizer.move,
        "max_iter": case.max_iter,
        "continuation": case.continuation,
        "seed": str(seed) if seed is not None else None,
        "final_penal": optimizer.pcg.penal,
        "final_beta": optimizer.density_filter.beta,
        "preconditioner": "gmg" if optimizer.pcg.multigrid is not None else "jacobi",
        "save_every": stride,
        "pcg_tol": optimizer.pcg.tol,
        "pcg_max_iter": optimizer.pcg.max_iter,
        "iterations": last.it,
        "final_compliance": final_c,
        "final_design_volume": volume,
        "final_pcg_residual": optimizer.pcg.relative_residual,
        "mesh": {
            **mesh_metrics,
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.faces),
            "watertight": is_watertight(mesh),
            "signed_volume": signed_volume(mesh),
        },
    }
    case_data["final_material_volume"] = float(final_density.sum(dtype=np.float64))
    if case.name in ("bridge_a", "bridge_b", "bridge_b_wide", "bridge_c", "deck_a", "deck_b"):
        deck_top = round(14 * scale)
        vertical = grid.u.to_numpy()[:, deck_top, :, 1].astype(np.float64)
        low = optimizer.pcg.displacement_correction
        if low is not None:
            vertical += low.to_numpy()[:, deck_top, :, 1]
        case_data["max_deck_vertical_displacement"] = float(np.abs(vertical).max())
    it, costs, volumes, changes, pcg_iters, penal = zip(*metadata, strict=True)
    out.mkdir(parents=True, exist_ok=True)
    # Stage all outputs before replacing the corresponding files in out.
    with TemporaryDirectory(prefix=".forcegrow-", dir=out) as temporary:
        staging = Path(temporary)
        np.savez_compressed(
            staging / "history.npz", frames=np.stack(snapshots),
            it=it, c=costs, vol=volumes, change=changes, pcg_iters=pcg_iters,
            stress=np.stack(stress_frames), stress_p95=stress_scales, penal=penal,
        )
        np.savez_compressed(staging / "final.npz", rho=grid.rho.to_numpy(), rho_phys=final_density)
        with (staging / "log.csv").open("w", encoding="utf-8", newline="") as stream:
            logger = csv.DictWriter(stream, fieldnames=[field.name for field in fields(IterationStats)])
            logger.writeheader()
            logger.writerows(asdict(stats) for stats in optimizer.history)
        write_obj(mesh, staging / "final.obj", mm_per_cell=case.mm_per_cell)
        (staging / "case.json").write_text(json.dumps(case_data, indent=2) + "\n", encoding="utf-8")
        for name in ("history.npz", "final.npz", "log.csv", "final.obj", "case.json"):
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
    parser.add_argument("--upsample", type=int, default=1,
                        help="Optionally refine the final density before surface extraction.")
    parser.add_argument("--continue-from", type=Path,
                        help="Start at p=3 from the design variables in a same-grid final.npz.")
    args = parser.parse_args()
    if args.upsample < 1:
        parser.error("--upsample must be positive.")
    if args.save_every < 1:
        parser.error("--save-every must be positive.")
    case = make_case(_BUILDERS[args.case], args.scale)
    if args.continue_from is not None:
        case = replace(case, continuation=False)
    config.init()
    out = args.out if args.out is not None else Path("results") / f"{args.case}_headless"
    _run(case, args.scale, out, args.save_every, args.continue_from, args.upsample)


if __name__ == "__main__":
    main()
