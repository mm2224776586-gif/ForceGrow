"""Verify the R2 comparisons and export one 2×2 figure and a compliance table."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import taichi as ti

from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes
from scripts.replay_compare import _draw_surface


def main() -> None:
    """Compare the three final fields from two matched pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("open_deck", type=Path)
    parser.add_argument("deck_a", type=Path)
    parser.add_argument("deck_b", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/review_r2"))
    args = parser.parse_args()
    directories = (args.open_deck, args.deck_a, args.deck_b)
    cases = [json.loads((path / "case.json").read_text(encoding="utf-8")) for path in directories]
    if [case["name"] for case in cases] != ["bridge_a", "deck_a", "deck_b"]:
        parser.error("Expected bridge_a, deck_a and deck_b in that order.")
    scale, res = cases[0]["scale"], tuple(cases[0]["res"])
    if any(tuple(case["res"]) != res or case["scale"] != scale
           or case["target_volume"] != cases[0]["target_volume"] or case["final_penal"] != 3
           for case in cases):
        parser.error("All cases must have the same grid and budget and be evaluated at p=3.")
    density = []
    for path in directories:
        with np.load(path / "final.npz", allow_pickle=False) as archive:
            density.append(archive["rho_phys"])
    under_deck = round(12 * scale)
    a_solid, b_solid = (rho[:, :under_deck, :] > 0.5 for rho in density[1:])
    union = np.count_nonzero(a_solid | b_solid)
    iou = np.count_nonzero(a_solid & b_solid) / union if union else 1.0

    config.init()
    density_field = ti.field(dtype=ti.f32, shape=res)
    extractor = MarchingCubes(res)
    meshes = []
    for rho in density:
        density_field.from_numpy(rho)
        meshes.append(extractor.from_density(density_field))

    open_c, a_c, b_c = (case["final_compliance"] for case in cases)
    plt.switch_backend("Agg")
    mpl.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout="constrained")
    fig.patch.set_facecolor("#f5f3ed")
    fig.suptitle(f"桥面净空与航道对照 · 桥下实体 IoU {iou:.1%}", fontsize=17, color="#263842")
    pairs = ((1, "桥面上方净空 · 无航道"), (2, "桥面上方净空 · 有航道"),
             (0, "桥面上方开放 · 无航道"), (1, "桥面上方净空 · 无航道"))
    nx, ny, nz = res
    for axis, (index, title) in zip(axes.flat, pairs, strict=True):
        axis.set_title(f"{title}\n柔度 {cases[index]['final_compliance']:.3f}", fontsize=12, color="#263842")
        axis.add_collection(_draw_surface(meshes[index], 0, (.16, .55, .59),
                                         yaw_degrees=15, pitch_degrees=-10))
        axis.set_xlim(-0.32 * nz - 2, nx + 2)
        axis.set_ylim(-2, ny + 0.2 * (0.27 * nx + nz) + 2)
        axis.set_aspect("equal")
        axis.set_axis_off()

    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "bridge_deck_comparison.png", dpi=170)
    plt.close(fig)
    with (args.out / "bridge_deck_compliance.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ("name", "seed", "iterations", "final_compliance", "final_material_volume",
                   "max_deck_vertical_displacement", "final_pcg_residual")
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cases)
    print(f"open={open_c:.6f} deck_a={a_c:.6f} deck_b={b_c:.6f} IoU={iou:.5f}")
    print(f"Ordering (deck A <= B): {a_c <= b_c}; (open <= deck A): {open_c <= a_c}; IoU < 0.8: {iou < .8}")
    if not (a_c <= b_c and open_c <= a_c and iou < .8):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
