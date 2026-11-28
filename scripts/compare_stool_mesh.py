"""Compare native and 2× export surfaces from one solved stool density."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import taichi as ti

from cases import stool
from forcegrow import config
from forcegrow.geom.export import write_obj
from forcegrow.geom.marching_cubes import TriangleSoup
from forcegrow.geom.mesh_post import Mesh, is_watertight, signed_volume
from scripts.replay_compare import _draw_surface
from scripts.run_case import export_density_mesh


def _read_export(path: Path, mm_per_cell: float) -> Mesh:
    vertices, faces = [], []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:]])
            elif line.startswith("f "):
                faces.append([int(value.split("/", 1)[0]) - 1 for value in line.split()[1:]])
    return Mesh(np.asarray(vertices) / mm_per_cell, np.asarray(faces))


def _faceted(mesh: Mesh) -> TriangleSoup:
    triangles = mesh.vertices[mesh.faces]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return TriangleSoup(triangles, normals, mesh.faces)


def main() -> None:
    """Recreate the native mesh and verify watertightness of both exported variants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.run
    info = json.loads((root / "case.json").read_text(encoding="utf-8"))
    if info["name"] != "stool" or info["upsample"] != 2:
        parser.error("Expected a stool output directory from run_case --upsample 2.")
    case = stool.build(info["scale"])
    with np.load(root / "final.npz", allow_pickle=False) as archive:
        density = archive["rho_phys"]
    config.init()
    field = ti.field(ti.f32, shape=density.shape)
    field.from_numpy(density)
    base = export_density_mesh(field, case.solid, 1)
    write_obj(base, root / "final_native.obj", mm_per_cell=case.mm_per_cell)
    refined = _read_export(root / "final.obj", case.mm_per_cell)

    plt.switch_backend("Agg")
    mpl.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained", facecolor="#f5f3ed")
    nx, ny, nz = case.res
    checks = []
    for axis, mesh, title in zip(axes, (base, refined), ("原始密度网格", "密度三线性上采样 2 倍"), strict=True):
        ok = is_watertight(mesh)
        checks.append(ok)
        print(f"{title}: {len(mesh.faces)} triangles, watertight={ok}, volume={signed_volume(mesh):.4f}")
        axis.set_title(f"{title}\n{len(mesh.faces):,} 个三角形", color="#263842")
        axis.add_collection(_draw_surface(_faceted(mesh), 0, (.79, .46, .26),
                                         yaw_degrees=29, pitch_degrees=15))
        axis.set_xlim(-.53 * nz - 1, .9 * nx + 2)
        axis.set_ylim(-.28 * (.5 * nx + nz) - 1, ny + 2)
        axis.set_aspect("equal")
        axis.set_axis_off()
    fig.savefig(root / "stool_upsample_comparison.png", dpi=160)
    plt.close(fig)
    if not all(checks):
        raise SystemExit("At least one stool mesh has a non-manifold or boundary edge.")


if __name__ == "__main__":
    main()
