"""Compare three density filter radii on the standard cantilever."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cases.cantilever import build
from forcegrow import config
from forcegrow.geom.case import Case
from forcegrow.opt.simp import Optimizer

_RADII = (1.0, 1.5, 2.5)


def _run(case: Case) -> tuple[np.ndarray, dict]:
    optimizer = Optimizer.from_case(case)
    print(f"rmin={case.rmin:.1f}: starting", flush=True)
    while not optimizer.done:
        stats = optimizer.step()
        if stats.it % 30 == 0 or optimizer.done:
            print(f"  it={stats.it} c={stats.c:.3f} change={stats.change:.4f} "
                  f"residual={stats.pcg_residual:.2e}", flush=True)
    compliance = optimizer.evaluate_compliance()
    density = optimizer.grid.rho_phys.to_numpy()
    volume = float(density.sum(dtype=np.float64))  # The entire cantilever is designable.
    if abs(volume / optimizer.target_volume - 1) >= 2e-3:
        raise RuntimeError(f"rmin={case.rmin}: volume {volume} misses the material budget.")
    return density, {
        "rmin": case.rmin,
        "iterations": len(optimizer.history),
        "compliance": compliance,
        "target_volume": optimizer.target_volume,
        "volume": volume,
        "last_change": optimizer.history[-1].change,
        "intermediate_density_fraction": float(np.mean((density > 0.1) & (density < 0.9))),
        "final_pcg_residual": optimizer.pcg.relative_residual,
        "max_pcg_residual": max(stats.pcg_residual for stats in optimizer.history),
        "optimizer_seconds": sum(stats.t_total for stats in optimizer.history),
    }


def _plot(densities: list[np.ndarray], rows: list[dict], path: Path) -> None:
    plt.switch_backend("Agg")
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 9.1), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("悬臂梁密度滤波消融 · 60×20×4", fontsize=16)
    for axis, density, row in zip(axes, densities, rows, strict=True):
        nx, ny, nz = density.shape
        image = axis.imshow(density[:, :, nz // 2].T, origin="lower", extent=(0, nx, 0, ny),
                            interpolation="nearest", cmap="viridis", vmin=0, vmax=1)
        axis.set_title(f"rmin = {row['rmin']:.1f}  ·  柔度 {row['compliance']:.1f}  ·  "
                       f"中间密度占 {row['intermediate_density_fraction']:.1%}", loc="left", fontsize=11)
        axis.set(yticks=(0, 10, 20), ylabel="y（格）")
    axes[-1].set_xlabel("x（格）")
    fig.colorbar(image, ax=axes, label="物理密度（z = 2.5 格）", shrink=0.86, pad=0.02)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Run the three radii and export same-scale cross sections and data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/ablation_filter"))
    args = parser.parse_args()
    config.init()
    case = build()
    args.out.mkdir(parents=True, exist_ok=True)
    densities, rows = [], []
    for radius in _RADII:
        density, row = _run(replace(case, rmin=radius))
        densities.append(density)
        rows.append(row)
        np.savez_compressed(args.out / f"rmin_{radius:.1f}.npz", rho_phys=density)
    with (args.out / "ablation_filter.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(densities, rows, args.out / "ablation_filter.png")


if __name__ == "__main__":
    main()
