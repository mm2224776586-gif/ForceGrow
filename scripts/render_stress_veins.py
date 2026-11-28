"""Render X-Ray frosted-glass bridge shell with internal 3D tension & compression stress veins."""

import argparse
from pathlib import Path

import numpy as np
import taichi as ti

from cases import bridge
from forcegrow import config
from forcegrow.fem.multigrid import GeometricMultigrid
from forcegrow.geom.mesh_post import Mesh
from forcegrow.opt.simp import Optimizer
from forcegrow.viz.principal_stress import (
    cauchy_stress_field,
    principal_stress_directions,
    streamlines_to_tubes,
    trace_principal_streamlines,
)
from render.gpu_studio_render import GPUStudioRenderer, load_obj_mesh


def build_xray_vein_mesh(
    npz_path: Path,
    shell_obj_path: Path,
) -> tuple[Mesh, np.ndarray, int, int]:
    """Solve 3D Cauchy equilibrium on saved bridge and build merged Glass + Vein mesh."""
    case = bridge.build_showcase(1.0)
    with np.load(npz_path) as data:
        rho_phys = data["rho_phys"].astype(np.float32)

    opt = Optimizer.from_case(case)
    opt.grid.rho_phys.from_numpy(rho_phys)
    opt.pcg.multigrid = GeometricMultigrid(opt.grid)
    opt.pcg.penal = 3.0
    opt.pcg.tol = 1e-5
    opt.pcg.max_iter = 2000
    if not opt.pcg.solve()[0]:
        raise RuntimeError(f"Unconverged stress field: residual {opt.pcg.relative_residual:g}")

    u = opt.grid.u.to_numpy()
    corr = opt.pcg.displacement_correction.to_numpy() if opt.pcg.displacement_correction is not None else None
    sigma_v = cauchy_stress_field(rho_phys, u, corr, opt.pcg.emin, opt.pcg.penal)
    comp_mag, comp_dir, tens_mag, tens_dir = principal_stress_directions(sigma_v, rho_phys, min_rho=0.30)

    comp_lines = trace_principal_streamlines(
        comp_mag,
        comp_dir,
        rho_phys,
        num_seeds=150,
        step_size=0.42,
        max_steps=240,
        min_length=10,
        min_rho=0.32,
        min_seed_dist=2.3,
    )
    tens_lines = trace_principal_streamlines(
        tens_mag,
        tens_dir,
        rho_phys,
        num_seeds=140,
        step_size=0.42,
        max_steps=220,
        min_length=8,
        min_rho=0.30,
        min_seed_dist=2.2,
    )

    peaks = np.maximum(comp_mag, tens_mag)
    reference = float(np.percentile(peaks[peaks > 0], 95))
    comp_tubes = streamlines_to_tubes(comp_lines, radius=0.32, magnitude=comp_mag, reference=reference)
    tens_tubes = streamlines_to_tubes(tens_lines, radius=0.32, magnitude=tens_mag, reference=reference)
    shell = load_obj_mesh(shell_obj_path)
    scale_factor = case.mm_per_cell
    comp_v = comp_tubes.vertices * scale_factor
    tens_v = tens_tubes.vertices * scale_factor

    n_s = len(shell.vertices)
    n_c = len(comp_v)
    n_t = len(tens_v)

    verts = np.vstack([shell.vertices, comp_v, tens_v])
    faces = np.vstack([
        shell.faces,
        comp_tubes.faces + n_s,
        tens_tubes.faces + (n_s + n_c),
    ])
    # Material codes: 2.0 = frosted glass shell, 3.0 = sapphire compression, 4.0 = ruby-gold tension
    mat_flags = np.concatenate([
        np.full(n_s, 2.0, dtype=np.float32),
        np.full(n_c, 3.0, dtype=np.float32),
        np.full(n_t, 4.0, dtype=np.float32),
    ])
    return Mesh(verts, faces), mat_flags, len(comp_lines), len(tens_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--npz",
        type=Path,
        default=Path("results/showcase/bridge_showcase/final.npz"),
    )
    parser.add_argument(
        "--obj",
        type=Path,
        default=Path("results/showcase/bridge_showcase/final.obj"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/figures/render_stress_veins.png"),
    )
    parser.add_argument("--samples", type=int, default=192)
    args = parser.parse_args()

    config.init()
    ti.set_logging_level(ti.WARN)
    mesh, mat_flags, n_comp, n_tens = build_xray_vein_mesh(args.npz, args.obj)
    print(
        f"Traced {n_comp} compression veins + {n_tens} tension veins "
        f"({len(mesh.faces)} total triangles). Rendering {args.samples} SPP...",
        flush=True,
    )
    renderer = GPUStudioRenderer(mesh, mat_flags, width=1600, height=1000)
    img = renderer.render("stress_veins", samples=args.samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
    print(f"Saved X-Ray 3D stress veins studio render -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
