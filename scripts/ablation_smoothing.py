"""Compare raw Marching Cubes, Laplacian and Taubin on the R2 navigation bridge."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import taichi as ti

from cases.bridge_deck import build_b
from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes
from forcegrow.geom.mesh_post import (
    Mesh, fixed_vertex_mask, is_watertight, keep_largest_component, signed_volume,
    taubin_smooth, weld,
)
from scripts.compare_stool_mesh import _faceted
from scripts.replay_compare import _draw_surface


def _surface_area(mesh: Mesh) -> float:
    a, b, c = mesh.vertices.astype(np.float64, copy=False)[mesh.faces].transpose(1, 0, 2)
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def _plot(meshes: tuple[Mesh, ...], rows: list[dict], scale: float, path: Path) -> None:
    plt.switch_backend("Agg")
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.3), layout="constrained",
                            facecolor="#f5f3ed", gridspec_kw={"height_ratios": (1, 1.35)})
    fig.suptitle("上承式航道桥光顺消融 · 同一曲面与视角", fontsize=16)
    titles = ("原始 Marching Cubes", "Laplacian · 20 轮", "Taubin · 20 轮")
    full = (-6, 96, -2, 24)
    detail = (64, 85, 1, 17)
    for column, (mesh, row, title) in enumerate(zip(meshes, rows, titles, strict=True)):
        surface = _faceted(mesh)
        axes[0, column].set_title(f"{title}\n体积 {row['signed_volume']:.1f} 格³ · "
                                  f"变化 {row['volume_change_pct']:+.2f}%", fontsize=11)
        for axis, bounds in zip(axes[:, column], (full, detail), strict=True):
            axis.add_collection(_draw_surface(surface, 0, (0.16, 0.55, 0.59),
                                             yaw_degrees=15, pitch_degrees=-10))
            axis.set(xlim=np.asarray(bounds[:2]) * scale, ylim=np.asarray(bounds[2:]) * scale,
                     aspect="equal", xticks=(), yticks=())
        axes[0, column].set_axis_off()
        axes[1, column].set_title("右侧斜撑局部", fontsize=9)
        for spine in axes[1, column].spines.values():
            spine.set_color("#b8c6c5")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main() -> None:
    """Extract once, apply each smoothing option and export measured geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=Path("results/review_r2/deck_b"))
    parser.add_argument("--out", type=Path, default=Path("results/ablation_smoothing"))
    args = parser.parse_args()
    metadata = json.loads((args.run / "case.json").read_text(encoding="utf-8"))
    if metadata["name"] != "deck_b":
        parser.error("Expected a deck_b output directory from scripts.run_case.")
    case = build_b(metadata["scale"])
    with np.load(args.run / "final.npz", allow_pickle=False) as archive:
        rho = archive["rho_phys"]
    if rho.shape != case.res:
        raise ValueError("The saved density shape does not match the case grid.")
    config.init()
    field = ti.field(ti.f32, shape=case.res)
    field.from_numpy(rho)
    base = keep_largest_component(weld(MarchingCubes(case.res).from_density(field)))
    volume = signed_volume(base)
    locked = fixed_vertex_mask(base.vertices, case.solid)
    if volume <= 0 or not np.any(locked) or np.all(locked):
        raise RuntimeError("Expected an outward surface with both locked and movable vertices.")
    meshes = (base, taubin_smooth(base, mu=0.0, locked=locked), taubin_smooth(base, locked=locked))
    rows = []
    for name, mesh in zip(("raw_mc", "laplacian", "taubin"), meshes, strict=True):
        measured = signed_volume(mesh)
        rows.append({
            "method": name, "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
            "locked_vertices": int(np.count_nonzero(locked)),
            "max_locked_displacement": float(np.linalg.norm(mesh.vertices[locked] - base.vertices[locked],
                                                           axis=1).max()),
            "watertight": is_watertight(mesh), "signed_volume": measured,
            "volume_change_pct": 100 * (measured / volume - 1), "surface_area": _surface_area(mesh),
        })
        print(f"{name}: volume {measured:.3f}, change {rows[-1]['volume_change_pct']:+.3f}%, "
              f"watertight={rows[-1]['watertight']}")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "ablation_smoothing.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(meshes, rows, metadata["scale"], args.out / "ablation_smoothing.png")
    if any(not row["watertight"] or row["signed_volume"] <= 0 or row["max_locked_displacement"] != 0
           for row in rows):
        raise SystemExit("A mesh failed watertightness, orientation or locked vertex verification.")


if __name__ == "__main__":
    main()
