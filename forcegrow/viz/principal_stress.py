"""3D Cauchy stress tensor eigendecomposition and principal tension/compression tube generation."""

from math import pi
import numpy as np
from scipy.ndimage import map_coordinates

from forcegrow import config
from forcegrow.fem.grid import OFFSET
from forcegrow.fem.hex8 import hex8_B, iso_D
from forcegrow.geom.mesh_post import Mesh

_DB = (iso_D() @ hex8_B(0, 0, 0)).astype(np.float32)


def cauchy_stress_field(
    rho: np.ndarray, u: np.ndarray, correction: np.ndarray | None, emin: float, penal: float,
) -> np.ndarray:
    """Compute Voigt stress [xx, yy, zz, xy, yz, zx] at every cell center."""
    nx, ny, nz = rho.shape
    anchor = u[:nx, :ny, :nz]
    sigma = np.zeros((*rho.shape, 6), dtype=np.float32)
    for n, (i, j, k) in enumerate(OFFSET[1:], 1):
        corner = np.s_[i : i + nx, j : j + ny, k : k + nz]
        delta = u[corner] - anchor
        if correction is not None:
            delta = delta + (correction[corner] - correction[:nx, :ny, :nz])
        sigma += delta @ _DB[:, 3 * n : 3 * n + 3].T
    stiffness = (emin + rho ** penal * (config.E0 - emin)).astype(np.float32)
    return sigma * stiffness[..., None]


def principal_stress_directions(
    sigma_voigt: np.ndarray, rho: np.ndarray, *, min_rho: float = 0.40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (sigma_comp, dir_comp, sigma_tens, dir_tens) over the 3D grid.

    `sigma_comp` stores max(-lambda_min, 0) (compression magnitude >= 0);
    `sigma_tens` stores max(+lambda_max, 0) (tension magnitude >= 0).
    """
    shape = rho.shape
    comp_mag = np.zeros(shape, dtype=np.float32)
    tens_mag = np.zeros(shape, dtype=np.float32)
    comp_dir = np.zeros((*shape, 3), dtype=np.float32)
    tens_dir = np.zeros((*shape, 3), dtype=np.float32)

    active = rho >= min_rho
    if not np.any(active):
        return comp_mag, comp_dir, tens_mag, tens_dir

    s = sigma_voigt[active]  # (M, 6): xx, yy, zz, xy, yz, zx
    mat = np.zeros((len(s), 3, 3), dtype=np.float32)
    mat[:, 0, 0] = s[:, 0]
    mat[:, 1, 1] = s[:, 1]
    mat[:, 2, 2] = s[:, 2]
    mat[:, 0, 1] = mat[:, 1, 0] = s[:, 3]
    mat[:, 1, 2] = mat[:, 2, 1] = s[:, 4]
    mat[:, 0, 2] = mat[:, 2, 0] = s[:, 5]

    vals, vecs = np.linalg.eigh(mat)  # ascending: vals[:, 0] <= vals[:, 1] <= vals[:, 2]
    comp_mag[active] = np.maximum(-vals[:, 0], 0.0)
    tens_mag[active] = np.maximum(vals[:, 2], 0.0)
    gap = 1e-4 * np.max(np.abs(vals), axis=1)
    comp_dir[active] = vecs[:, :, 0] * ((vals[:, 0] < 0) & (vals[:, 1] - vals[:, 0] > gap))[:, None]
    tens_dir[active] = vecs[:, :, 2] * ((vals[:, 2] > 0) & (vals[:, 2] - vals[:, 1] > gap))[:, None]
    return comp_mag, comp_dir, tens_mag, tens_dir


def _sample_direction(
    pt: np.ndarray,
    dir_field: np.ndarray,
    rho: np.ndarray,
    prev_dir: np.ndarray | None,
    min_rho: float = 0.35,
) -> tuple[np.ndarray | None, float]:
    """Sign-consistent local neighborhood interpolation of bidirectional eigenvector field."""
    shape = rho.shape
    idx = np.floor(pt).astype(int)
    if np.any(idx < 0) or np.any(idx >= shape):
        return None, 0.0
    dens = float(rho[idx[0], idx[1], idx[2]])
    if dens < min_rho:
        return None, dens

    # Blend 3x3x3 neighborhood with sign alignment to smooth voxel discretization noise
    lo = np.maximum(0, idx - 1)
    hi = np.minimum(shape, idx + 2)
    sub_d = dir_field[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].reshape(-1, 3)
    sub_r = rho[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].ravel()
    valid = sub_r >= min_rho
    if not np.any(valid):
        return None, 0.0
    sub_d = sub_d[valid]
    sub_w = sub_r[valid]
    ref = prev_dir if prev_dir is not None else sub_d[0]
    dots = sub_d @ ref
    aligned = np.where(dots[:, None] < 0.0, -sub_d, sub_d)
    avg = (aligned * sub_w[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(avg))
    if norm < 1e-6:
        return None, 0.0
    vec = avg / norm
    if prev_dir is not None and float(vec @ prev_dir) < 0.25:
        return None, 0.0  # Stop on sharp singular turns
    return vec, dens


def trace_principal_streamlines(
    mag_field: np.ndarray,
    dir_field: np.ndarray,
    rho: np.ndarray,
    *,
    num_seeds: int = 90,
    step_size: float = 0.45,
    max_steps: int = 180,
    min_length: int = 12,
    min_rho: float = 0.35,
    min_seed_dist: float = 2.6,
    seed_mask: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Trace bidirectional 3D principal stress trajectories seeded at high-stress structural cells."""
    rho = np.where((mag_field > 0) & np.any(dir_field != 0, axis=-1), rho, 0)
    solid_vals = mag_field[rho >= max(0.45, min_rho)]
    if not len(solid_vals):
        return []
    thresh = max(1e-8, float(np.percentile(solid_vals, 30)))
    eligible = (rho >= max(0.48, min_rho)) & (mag_field >= thresh) & (mag_field > 1e-8)
    if seed_mask is not None:
        eligible &= seed_mask
    candidates = np.argwhere(eligible)
    if not len(candidates):
        return []

    scores = mag_field[tuple(candidates.T)]
    order = np.argsort(scores)[::-1]
    candidates = candidates[order]

    # Spatially thin seeds so trajectories distribute evenly across all ribs & hangers
    chosen: list[np.ndarray] = []
    min_dist_sq = min_seed_dist ** 2
    occupied = np.zeros(rho.shape, dtype=bool)
    span = int(np.ceil(min_seed_dist))
    offset = np.indices((2 * span + 1,) * 3).reshape(3, -1).T - span
    offset = offset[np.sum(offset ** 2, axis=1) < min_dist_sq]
    for c in candidates:
        pt = c.astype(np.float64) + 0.5
        if not occupied[tuple(c)]:
            neighbors = np.clip(c + offset, 0, np.array(rho.shape) - 1)
            occupied[tuple(neighbors.T)] = True
            chosen.append(pt)
            if len(chosen) >= num_seeds:
                break

    polylines: list[np.ndarray] = []
    for seed in chosen:
        d0, _ = _sample_direction(seed, dir_field, rho, None, min_rho=min_rho)
        if d0 is None:
            continue
        branches = []
        for sign in (-1.0, 1.0):
            pts = [seed.copy()]
            cur = seed.copy()
            prev = sign * d0
            for _ in range(max_steps):
                d1, _ = _sample_direction(cur, dir_field, rho, prev, min_rho=min_rho)
                if d1 is None:
                    break
                mid = cur + 0.5 * step_size * d1
                d2, _ = _sample_direction(mid, dir_field, rho, d1, min_rho=min_rho)
                if d2 is None:
                    break
                cur = cur + step_size * d2
                cell = np.floor(cur).astype(int)
                if np.any(cell < 0) or np.any(cell >= rho.shape) or rho[tuple(cell)] < min_rho:
                    break
                prev = d2
                pts.append(cur.copy())
            branches.append(pts)
        line = np.asarray(branches[0][::-1] + branches[1][1:])
        if len(line) >= min_length:
            polylines.append(line)
    return polylines


def streamlines_to_tubes(
    polylines: list[np.ndarray], *, radius: float = 0.24, sides: int = 8,
    magnitude: np.ndarray | None = None, reference: float = 1.0,
) -> Mesh:
    """Extrude 3D polylines into smooth closed cylindrical tube meshes."""
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    v_offset = 0
    angles = np.linspace(0.0, 2.0 * pi, sides, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    for line in polylines:
        n_pts = len(line)
        if n_pts < 2:
            continue
        tangents = np.zeros_like(line)
        tangents[0] = line[1] - line[0]
        tangents[-1] = line[-1] - line[-2]
        if n_pts > 2:
            tangents[1:-1] = line[2:] - line[:-2]
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents = np.divide(tangents, np.maximum(norms, 1e-8))

        # Parallel-transport frame along curve to prevent twisting
        t0 = tangents[0]
        ref = np.array([1.0, 0.0, 0.0]) if abs(t0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        normal = np.cross(t0, ref)
        normal /= np.linalg.norm(normal)

        radii = np.full(n_pts, radius)
        if magnitude is not None:
            local = map_coordinates(magnitude, (line - 0.5).T, order=1, mode='nearest')
            radii *= np.sqrt(np.clip(local / max(reference, 1e-20), 0.04, 2.25))
        rings = np.empty((n_pts, sides, 3), dtype=np.float64)
        for i in range(n_pts):
            ti_vec = tangents[i]
            normal = normal - np.dot(normal, ti_vec) * ti_vec
            n_len = np.linalg.norm(normal)
            if n_len < 1e-6:
                ref = np.array([0.0, 1.0, 0.0]) if abs(ti_vec[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
                normal = np.cross(ti_vec, ref)
                n_len = np.linalg.norm(normal)
            normal /= n_len
            binormal = np.cross(ti_vec, normal)
            r = radii[i]
            rings[i] = (
                line[i][None, :]
                + r * (cos_a[:, None] * normal[None, :] + sin_a[:, None] * binormal[None, :])
            )

        verts = rings.reshape(-1, 3)
        faces = []
        for i in range(n_pts - 1):
            r0 = v_offset + i * sides
            r1 = v_offset + (i + 1) * sides
            for s in range(sides):
                sn = (s + 1) % sides
                faces.append([r0 + s, r1 + s, r1 + sn])
                faces.append([r0 + s, r1 + sn, r0 + sn])
        faces = [face[::-1] for face in faces]
        last = v_offset + (n_pts - 1) * sides
        for j in range(1, sides - 1):
            faces.append([v_offset, v_offset + j + 1, v_offset + j])
            faces.append([last, last + j, last + j + 1])
        all_verts.append(verts)
        all_faces.append(np.asarray(faces, dtype=np.int32))
        v_offset += len(verts)

    if not all_verts:
        return Mesh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32))
    return Mesh(np.vstack(all_verts), np.vstack(all_faces))

def stress_tubes(sigma: np.ndarray, rho: np.ndarray, *, seeds: int, steps: int) -> tuple[Mesh, Mesh]:
    """Trace compression and tension using the same stress-to-radius scale."""
    comp, dc, tens, dt = principal_stress_directions(sigma, rho, min_rho=0.30)
    peak = np.maximum(comp, tens)
    positive = peak[peak > 0]
    reference = float(np.percentile(positive, 95)) if positive.size else 1.0
    def tubes(magnitude: np.ndarray, direction: np.ndarray) -> Mesh:
        lines = trace_principal_streamlines(magnitude, direction, rho, num_seeds=seeds,
                                            max_steps=steps, min_length=5, min_rho=0.3)
        return streamlines_to_tubes(lines, magnitude=magnitude, reference=reference, radius=0.32)
    return tubes(comp, dc), tubes(tens, dt)
