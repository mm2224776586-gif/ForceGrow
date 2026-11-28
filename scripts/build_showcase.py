"""Generate all high-definition Heaviside showcase models and GPU studio renders."""

import argparse
import json
from pathlib import Path

import numpy as np
from time import perf_counter

import taichi as ti

from cases import bridge, canopy, shelf_bracket, stool, torsion_tower
from forcegrow import config
from render.gpu_studio_render import compose_showcase_gallery, render_obj_file
from scripts.run_case import _run
from forcegrow.geom.case import rasterize
from forcegrow.fem.grid import SOLID, VOID


def main() -> None:
    """Optimize or explicitly reuse verified physical fields to render the showcase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/showcase"))
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--case", nargs="+", choices=("bridge", "torsion_tower", "canopy", "shelf_bracket", "stool"))
    args = parser.parse_args()
    config.init()
    ti.set_logging_level(ti.WARN)
    out_root = args.root
    fig_dir = Path("docs/figures")

    jobs = [
        ("bridge", bridge.build_showcase(1.0), out_root / "bridge_showcase"),
        ("torsion_tower", torsion_tower.build(), out_root / "torsion_tower"),
        ("canopy", canopy.build(1.0), out_root / "canopy"),
        ("shelf_bracket", shelf_bracket.build_showcase(1.0), out_root / "bracket_showcase"),
        ("stool", stool.build_showcase(1.0), out_root / "stool_showcase"),
    ]

    rendered = {key: fig_dir / f"render_{key}.png" for key, _, _ in jobs}
    for render_key, case_obj, case_dir in jobs:
        if args.case and render_key not in args.case:
            continue
        obj_file = case_dir / "final.obj"
        if args.render_only:
            meta = json.loads((case_dir / "case.json").read_text())
            mask, _, _ = rasterize(case_obj)
            with np.load(case_dir / "final.npz") as data:
                rho = data["rho_phys"]
                if (rho.shape != mask.shape or np.any(rho[mask == SOLID] != 1)
                        or np.any(rho[mask == VOID] != 0) or meta["upsample"] < 2
                        or meta["mesh"].get("relative_volume_error", 1) >= 0.005):
                    raise ValueError(f"Cached geometry for {case_obj.name} needs regeneration.")
        else:
            t0 = perf_counter()
            print(f"\n=== Optimizing showcase case: {case_obj.name} {case_obj.res} ===", flush=True)
            _run(case_obj, 1.0, case_dir, stride=10, upsample=2)
            print(f"Finished {case_obj.name} in {perf_counter() - t0:.1f} s.", flush=True)

        target_png = fig_dir / f"render_{render_key}.png"
        t0 = perf_counter()
        render_obj_file(render_key, obj_file, target_png, samples=160, size=(1600, 1000))
        print(f"Path-traced {target_png.name} in {perf_counter() - t0:.1f} s.", flush=True)
        rendered[render_key] = target_png

    compose_showcase_gallery(rendered, fig_dir / "showcase_gallery.png")


if __name__ == "__main__":
    main()
