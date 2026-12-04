"""Seamless 3D density-to-architectural-engineering structure reconstruction.

Transforms noisy/blobby voxel density fields (`rho_phys`) into clean, continuous,
un-segmented architectural engineering structures (Calatrava / modern steel-bridge style):
- Passive `SOLID` slabs (bridge deck, mounting plates) -> single ruler-flat sharp-edged prisms;
- Active `DESIGN` skeleton -> 3D EDT medial graph + Gabriel (RNG) pruning + full dead-end
  spur removal + 1D Taubin curve regularization -> continuous smooth-normal circular/elliptical
  steel arches, seamless spherical welded joints, and razor-straight tension cables.
"""

from __future__ import annotations

from math import pi, sqrt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

from forcegrow.fem.grid import DESIGN, SOLID, VOID
from forcegrow.geom.case import Case
from forcegrow.geom.mesh_post import Mesh


# Clean modern architectural engineering palette (zero grid clutter, seamless smooth steel)
COLOR_SLAB = (0.68, 0.72, 0.76)       # Crisp architectural concrete / steel-plate grey
COLOR_ARCH_RIB = (0.11, 0.55, 0.63)   # Smooth satin engineering teal-steel primary ribs
COLOR_CABLE = (0.24, 0.43, 0.56)      # Sleek dark-steel taut tension hangers / cables


def _append_clean_box(
    lo: np.ndarray,
    hi: np.ndarray,
    color: tuple[float, float, float],
    *,
    verts_out: list[np.ndarray],
    norms_out: list[np.ndarray],
    cols_out: list[np.ndarray],
    faces_out: list[np.ndarray],
    v_cursor: int,
) -> int:
    """Append a single clean, un-segmented, sharp-edged architectural prism (6 flat quads)."""
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
    quads = np.array([
        [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],  # +Y top
        [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],  # -Y bottom
        [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],  # +Z front
        [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],  # -Z back
        [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],  # +X right
        [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],  # -X left
    ], dtype=np.float32)
    face_ns = np.array([
        [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0],
    ], dtype=np.float32)

    v_arr = quads.reshape(-1, 3)
    n_arr = np.repeat(face_ns, 4, axis=0)
    idx_base = v_cursor + (np.arange(6, dtype=np.int32) * 4)[:, None]
    f_arr = np.hstack([idx_base + [0, 1, 2], idx_base + [0, 2, 3]]).reshape(-1, 3)

    verts_out.append(v_arr)
    norms_out.append(n_arr)
    cols_out.append(np.broadcast_to(np.asarray(color, dtype=np.float32), v_arr.shape).copy())
    faces_out.append(f_arr)
    return v_cursor + 24


def _append_smooth_tube(
    pts: np.ndarray,
    radius_y: float,
    radius_z: float,
    color: tuple[float, float, float],
    *,
    sides: int = 16,
    cap_ends: bool = True,
    verts_out: list[np.ndarray],
    norms_out: list[np.ndarray],
    cols_out: list[np.ndarray],
    faces_out: list[np.ndarray],
    v_cursor: int,
) -> int:
    """Sweep a seamless, smooth-shaded continuous circular/elliptical rib along `pts`."""
    n_pts = len(pts)
    if n_pts < 2:
        return v_cursor
    tangents = np.zeros_like(pts, dtype=np.float64)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n_pts > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    t_len = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = np.divide(tangents, np.maximum(t_len, 1e-8))

    up_hint = np.array([0.0, 1.0, 0.0])
    ref = up_hint if abs(float(np.dot(tangents[0], up_hint))) < 0.92 else np.array([0.0, 0.0, 1.0])
    u_cur = np.cross(tangents[0], ref)
    u_cur /= max(float(np.linalg.norm(u_cur)), 1e-8)

    ang = np.linspace(0.0, 2.0 * pi, sides, endpoint=False)
    ca = np.cos(ang)
    sa = np.sin(ang)

    rings_v = np.empty((n_pts, sides, 3), dtype=np.float32)
    rings_n = np.empty((n_pts, sides, 3), dtype=np.float32)

    for i in range(n_pts):
        ti_v = tangents[i]
        if abs(float(np.dot(ti_v, up_hint))) < 0.85:
            u_pref = np.cross(ti_v, up_hint)
            u_pref /= max(float(np.linalg.norm(u_pref)), 1e-8)
            if float(np.dot(u_cur, u_pref)) < 0.0:
                u_pref = -u_pref
            u_cur = 0.70 * u_cur + 0.30 * u_pref
        u_cur = u_cur - float(np.dot(u_cur, ti_v)) * ti_v
        un = float(np.linalg.norm(u_cur))
        if un < 1e-6:
            alt = np.array([1.0, 0.0, 0.0]) if abs(ti_v[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
            u_cur = np.cross(ti_v, alt)
            un = float(np.linalg.norm(u_cur))
        u_cur /= max(un, 1e-8)
        v_cur = np.cross(u_cur, ti_v)

        offset = (radius_z * ca[:, None]) * u_cur[None, :] + (radius_y * sa[:, None]) * v_cur[None, :]
        nrm = (ca[:, None] / max(radius_z, 1e-4)) * u_cur[None, :] + (sa[:, None] / max(radius_y, 1e-4)) * v_cur[None, :]
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        rings_v[i] = pts[i][None, :] + offset
        rings_n[i] = nrm

    v_body = rings_v.reshape(-1, 3)
    n_body = rings_n.reshape(-1, 3)

    ii = np.arange(n_pts - 1, dtype=np.int32)[:, None]
    ss = np.arange(sides, dtype=np.int32)[None, :]
    sn = (ss + 1) % sides
    r0 = v_cursor + ii * sides
    r1 = v_cursor + (ii + 1) * sides
    f1 = np.stack([r0 + ss, r0 + sn, r1 + sn], axis=-1).reshape(-1, 3)
    f2 = np.stack([r0 + ss, r1 + sn, r1 + ss], axis=-1).reshape(-1, 3)
    faces_list = [f1, f2]
    verts_list = [v_body]
    norms_list = [n_body]
    cur = v_cursor + len(v_body)

    if cap_ends:
        # Smooth hemispherical/flat end caps so exposed ends never look hollow
        c0 = pts[0].astype(np.float32)[None, :]
        c1 = pts[-1].astype(np.float32)[None, :]
        n0 = (-tangents[0]).astype(np.float32)
        n1 = tangents[-1].astype(np.float32)
        cap_v = np.vstack([c0, rings_v[0], c1, rings_v[-1]])
        cap_n = np.vstack([
            np.broadcast_to(n0, (sides + 1, 3)).copy(),
            np.broadcast_to(n1, (sides + 1, 3)).copy(),
        ])
        s_idx = np.arange(sides, dtype=np.int32)
        sn_idx = (s_idx + 1) % sides
        fc0 = np.stack([np.full(sides, cur, dtype=np.int32), cur + 1 + sn_idx, cur + 1 + s_idx], axis=-1)
        b1 = cur + sides + 1
        fc1 = np.stack([np.full(sides, b1, dtype=np.int32), b1 + 1 + s_idx, b1 + 1 + sn_idx], axis=-1)
        verts_list.append(cap_v)
        norms_list.append(cap_n)
        faces_list.extend([fc0, fc1])
        cur += len(cap_v)

    v_all = np.vstack(verts_list)
    n_all = np.vstack(norms_list)
    f_all = np.vstack(faces_list)
    verts_out.append(v_all)
    norms_out.append(n_all)
    cols_out.append(np.broadcast_to(np.asarray(color, dtype=np.float32), v_all.shape).copy())
    faces_out.append(f_all)
    return cur


def _append_joint_sphere(
    center: np.ndarray,
    radius: float,
    color: tuple[float, float, float],
    *,
    n_lat: int = 8,
    n_lon: int = 14,
    verts_out: list[np.ndarray],
    norms_out: list[np.ndarray],
    cols_out: list[np.ndarray],
    faces_out: list[np.ndarray],
    v_cursor: int,
) -> int:
    """Append a smooth welded joint sphere so intersecting ribs blend with zero seam/step."""
    lats = np.linspace(-0.5 * pi, 0.5 * pi, n_lat + 1)
    lons = np.linspace(0.0, 2.0 * pi, n_lon, endpoint=False)
    clat = np.cos(lats)[:, None]
    slat = np.sin(lats)[:, None]
    clon = np.cos(lons)[None, :]
    slon = np.sin(lons)[None, :]

    nx_s = (clat * clon).ravel()
    ny_s = np.broadcast_to(slat, (n_lat + 1, n_lon)).ravel()
    nz_s = (clat * slon).ravel()
    n_arr = np.column_stack([nx_s, ny_s, nz_s]).astype(np.float32)
    v_arr = center.astype(np.float32)[None, :] + radius * n_arr

    ii = np.arange(n_lat, dtype=np.int32)[:, None]
    jj = np.arange(n_lon, dtype=np.int32)[None, :]
    jn = (jj + 1) % n_lon
    r0 = v_cursor + ii * n_lon
    r1 = v_cursor + (ii + 1) * n_lon
    f1 = np.stack([r0 + jj, r1 + jj, r1 + jn], axis=-1).reshape(-1, 3)
    f2 = np.stack([r0 + jj, r1 + jn, r0 + jn], axis=-1).reshape(-1, 3)
    f_arr = np.vstack([f1, f2])

    verts_out.append(v_arr)
    norms_out.append(n_arr)
    cols_out.append(np.broadcast_to(np.asarray(color, dtype=np.float32), v_arr.shape).copy())
    faces_out.append(f_arr)
    return v_cursor + len(v_arr)


def _taubin_polyline(pts: np.ndarray, iterations: int = 12) -> np.ndarray:
    """1D curvature-preserving Taubin smoothing (eliminates all wobble without arch sag)."""
    if len(pts) <= 2:
        return pts.copy()
    out = pts.astype(np.float64, copy=True)
    for _ in range(iterations):
        for factor in (0.46, -0.48):
            lap = 0.5 * (out[:-2] + out[2:]) - out[1:-1]
            out[1:-1] += factor * lap
    return out


def _catmull_rom_upsample(pts: np.ndarray, samples_per_seg: int = 6) -> np.ndarray:
    """Upsample a smoothed control polyline with centripetal Catmull-Rom spline into silky curves."""
    n = len(pts)
    if n <= 2:
        return pts
    padded = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out: list[np.ndarray] = []
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
    t2 = t * t
    t3 = t2 * t
    for i in range(n - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(seg)
    out.append(pts[-1:])
    return np.vstack(out)


def reconstruct_cad_frame(
    rho_phys: np.ndarray,
    mask: np.ndarray,
    case: Case,
    *,
    free_nodal: np.ndarray | None = None,
    force_nodal: np.ndarray | None = None,
) -> tuple[Mesh, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct a seamless, smooth, un-segmented architectural structure from `rho_phys`.

    Returns `(mesh, vertex_normals, vertex_colors, edge_lines)` where `edge_lines` is empty
    for seamless smooth aesthetics (kept in tuple for API compatibility).
    """
    nx, ny, nz = rho_phys.shape
    max_dim = max(nx, ny, nz)

    verts_out: list[np.ndarray] = []
    norms_out: list[np.ndarray] = []
    cols_out: list[np.ndarray] = []
    faces_out: list[np.ndarray] = []
    v_cursor = 0

    # ------------------------------------------------------------------
    # 1. Crisp, seamless, un-gridded architectural slabs / piers (`SOLID`)
    # ------------------------------------------------------------------
    solid_mask = mask == SOLID
    solid_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    if np.any(solid_mask):
        centers = np.moveaxis(np.indices(rho_phys.shape, dtype=np.float32) + 0.5, 0, -1).reshape(-1, 3)
        regions_vox: list[np.ndarray] = []
        if case.solid:
            for sdf_fn in case.solid:
                reg_m = (sdf_fn(centers) <= 0.0).reshape(rho_phys.shape) & solid_mask
                if np.any(reg_m):
                    regions_vox.append(np.argwhere(reg_m))
        else:
            comp_lbl, n_comp = label(solid_mask)
            for cid in range(1, n_comp + 1):
                regions_vox.append(np.argwhere(comp_lbl == cid))

        for vox in regions_vox:
            if not len(vox):
                continue
            lo = vox.min(axis=0).astype(np.float64)
            hi = (vox.max(axis=0) + 1).astype(np.float64)
            fill_ratio = len(vox) / max(1.0, float(np.prod(hi - lo)))
            is_ring = case.name.startswith("torsion_tower") and fill_ratio < 0.58
            if not is_ring:
                solid_boxes.append((lo, hi))
                v_cursor = _append_clean_box(
                    lo,
                    hi,
                    COLOR_SLAB,
                    verts_out=verts_out,
                    norms_out=norms_out,
                    cols_out=cols_out,
                    faces_out=faces_out,
                    v_cursor=v_cursor,
                )
            else:
                cx, cz, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2]), 0.5 * (lo[1] + hi[1])
                radii = np.hypot(vox[:, 0] + 0.5 - cx, vox[:, 2] + 0.5 - cz)
                r_mid = float(np.median(radii))
                r_rad = max(0.8, 0.5 * float(np.percentile(radii, 90) - np.percentile(radii, 10)))
                ang = np.linspace(0.0, 2.0 * pi, 49)
                r_pts = np.column_stack([cx + r_mid * np.cos(ang), np.full_like(ang, cy), cz + r_mid * np.sin(ang)])
                v_cursor = _append_smooth_tube(
                    r_pts,
                    max(0.8, 0.5 * float(hi[1] - lo[1])),
                    r_rad,
                    COLOR_SLAB,
                    sides=16,
                    cap_ends=False,
                    verts_out=verts_out,
                    norms_out=norms_out,
                    cols_out=cols_out,
                    faces_out=faces_out,
                    v_cursor=v_cursor,
                )

    # ------------------------------------------------------------------
    # 2. Extract 3D Medial Supernodes on active DESIGN material
    # ------------------------------------------------------------------
    design_cells = mask == DESIGN
    if not np.any(design_cells):
        return _finalize(verts_out, norms_out, cols_out, faces_out)

    des_vals = rho_phys[design_cells]
    if float(np.std(des_vals)) < 0.025 and float(des_vals.max()) < 0.45:
        return _finalize(verts_out, norms_out, cols_out, faces_out)

    p80 = float(np.percentile(des_vals, 80))
    tau = float(np.clip(max(0.22, 0.52 * p80), 0.22, 0.42))
    active = design_cells & (rho_phys >= tau)
    if int(active.sum()) < 8:
        return _finalize(verts_out, norms_out, cols_out, faces_out)

    act_lbl, n_act = label(active | solid_mask)
    if n_act > 1:
        counts = np.bincount(act_lbl.ravel())
        keep_lbl = counts >= 8
        keep_lbl[0] = False
        active = active & keep_lbl[act_lbl]
        if not np.any(active):
            return _finalize(verts_out, norms_out, cols_out, faces_out)

    edt = distance_transform_edt(active | solid_mask).astype(np.float32)
    rho_smooth = gaussian_filter(
        np.where(mask == VOID, 0.0, rho_phys).astype(np.float32), sigma=0.70, mode="nearest",
    )

    target_step = float(np.clip(max_dim / 24.0, 2.4, 4.5))
    bx = max(2, round(nx / target_step))
    by = max(2, round(ny / target_step))
    bz = max(1, round(nz / max(2.4, target_step * 0.90)))
    step_avg = float(np.mean([nx / bx, ny / by, nz / bz]))

    act_idx = np.argwhere(active)
    pts_act = act_idx.astype(np.float64) + 0.5
    ix = np.clip((pts_act[:, 0] / nx * bx).astype(np.int32), 0, bx - 1)
    iy = np.clip((pts_act[:, 1] / ny * by).astype(np.int32), 0, by - 1)
    iz = np.clip((pts_act[:, 2] / nz * bz).astype(np.int32), 0, bz - 1)
    flat_b = (ix * by + iy) * bz + iz

    n_blocks = bx * by * bz
    mass_v = rho_phys[active].astype(np.float64)
    ridge_w = (rho_smooth[active].astype(np.float64) ** 2) * (0.4 + edt[active].astype(np.float64))

    block_mass = np.bincount(flat_b, weights=mass_v, minlength=n_blocks)
    block_wsum = np.bincount(flat_b, weights=ridge_w, minlength=n_blocks)
    occ = np.flatnonzero((block_mass >= 0.35) & (block_wsum > 1e-8))
    if len(occ) < 2:
        return _finalize(verts_out, norms_out, cols_out, faces_out)

    cx_all = np.bincount(flat_b, weights=ridge_w * pts_act[:, 0], minlength=n_blocks)[occ] / block_wsum[occ]
    cy_all = np.bincount(flat_b, weights=ridge_w * pts_act[:, 1], minlength=n_blocks)[occ] / block_wsum[occ]
    cz_all = np.bincount(flat_b, weights=ridge_w * pts_act[:, 2], minlength=n_blocks)[occ] / block_wsum[occ]
    node_pos = np.column_stack([cx_all, cy_all, cz_all])
    node_mass = block_mass[occ].copy()
    b_coords = np.column_stack([occ // (by * bz), (occ // bz) % by, occ % bz])

    merge_dist = 0.85 * step_avg
    alive = np.ones(len(node_pos), dtype=bool)
    for u in np.argsort(-node_mass):
        if not alive[u]:
            continue
        diff_b = np.abs(b_coords - b_coords[u]).max(axis=1)
        for v in np.flatnonzero(alive & (diff_b <= 1)):
            if v != u and float(np.linalg.norm(node_pos[u] - node_pos[v])) < merge_dist:
                tot = node_mass[u] + node_mass[v]
                node_pos[u] = (node_mass[u] * node_pos[u] + node_mass[v] * node_pos[v]) / tot
                node_mass[u] = tot
                alive[v] = False

    node_pos = node_pos[alive]
    node_mass = node_mass[alive]
    n_core = len(node_pos)
    if n_core < 2:
        return _finalize(verts_out, norms_out, cols_out, faces_out)

    # ------------------------------------------------------------------
    # 3. Line-of-sight edge construction + Relative Neighborhood (RNG) pruning
    # ------------------------------------------------------------------
    adj: dict[int, set[int]] = {i: set() for i in range(n_core)}
    edge_scores: dict[tuple[int, int], float] = {}

    def _line_solid_score(pa: np.ndarray, pb: np.ndarray) -> float:
        ts = np.linspace(0.15, 0.85, 5)[:, None]
        samples = pa[None, :] * (1.0 - ts) + pb[None, :] * ts
        ic = np.clip(np.floor(samples).astype(np.int32), 0, [nx - 1, ny - 1, nz - 1])
        if np.any(mask[ic[:, 0], ic[:, 1], ic[:, 2]] == VOID):
            return -1.0
        r_vals = rho_smooth[ic[:, 0], ic[:, 1], ic[:, 2]]
        if float(r_vals.min()) < 0.56 * tau:
            return -1.0
        return float(r_vals.mean()) / max(float(np.linalg.norm(pb - pa)) ** 0.55, 0.5)

    for i in range(n_core):
        diffs = node_pos[i + 1:] - node_pos[i]
        dists = np.linalg.norm(diffs, axis=1)
        max_reach = 2.45 * step_avg
        vert_reach = (
            (np.abs(diffs[:, 0]) < 0.75 * step_avg)
            & (np.abs(diffs[:, 2]) < 0.75 * step_avg)
            & (np.abs(diffs[:, 1]) <= 3.2 * step_avg)
        )
        for offset in np.flatnonzero((dists <= max_reach) | vert_reach):
            j = i + 1 + int(offset)
            sc = _line_solid_score(node_pos[i], node_pos[j])
            if sc > 0.0:
                adj[i].add(j)
                adj[j].add(i)
                edge_scores[(i, j)] = sc

    # Gabriel / Relative-Neighborhood pruning eliminates ALL overlapping skip-chords & web clutter
    dmat = np.linalg.norm(node_pos[:, None, :] - node_pos[None, :, :], axis=-1)
    for u, v in sorted(edge_scores.keys(), key=lambda e: dmat[e[0], e[1]]):
        if v not in adj[u]:
            continue
        duv = dmat[u, v]
        between = np.maximum(dmat[u], dmat[v]) < 0.88 * duv
        between[u] = False
        between[v] = False
        for w in np.flatnonzero(between):
            if (w in adj[u]) and (w in adj[v]):
                adj[u].discard(v)
                adj[v].discard(u)
                break

    # ------------------------------------------------------------------
    # 4. Boundary anchoring + FULL dead-end spur elimination (zero floating stubs!)
    # ------------------------------------------------------------------
    pos_list = list(node_pos)
    mass_list = list(node_mass)
    is_anchor = [False] * n_core

    # Mark nodes near loaded regions as valid structural terminals (e.g. cantilever tip load)
    centers_node = np.indices((nx + 1, ny + 1, nz + 1), dtype=np.float32)
    load_pts: list[np.ndarray] = []
    if force_nodal is not None:
        l_idx = np.argwhere(np.linalg.norm(force_nodal, axis=-1) > 1e-7)
        if len(l_idx):
            load_pts.append(l_idx.astype(np.float64))
    elif case.loads:
        flat_n = centers_node.reshape(3, -1).T
        for ld in case.loads:
            sel = flat_n[ld.region(flat_n) <= 0.55]
            if len(sel):
                load_pts.append(sel.astype(np.float64))
    if load_pts:
        all_l = np.vstack(load_pts)
        for i in range(n_core):
            if float(np.min(np.linalg.norm(all_l - node_pos[i], axis=1))) <= 1.5 * step_avg:
                is_anchor[i] = True

    sup_mask_node = ~np.all(free_nodal > 0.5, axis=-1) if free_nodal is not None else None
    snap_tol = 1.45 * step_avg
    for i in range(n_core):
        p = node_pos[i]
        # Snap to at most ONE closest SOLID slab face so a single node never forms a tiny 'Λ' tent!
        if solid_boxes:
            best_clamped = min(
                (np.clip(p, lo, hi) for lo, hi in solid_boxes),
                key=lambda c_pt: float(np.linalg.norm(p - c_pt)),
            )
            d_box = float(np.linalg.norm(p - best_clamped))
            if 0.12 < d_box <= snap_tol and _line_solid_score(p, 0.85 * best_clamped + 0.15 * p) > 0:
                aid = len(pos_list)
                pos_list.append(best_clamped)
                mass_list.append(node_mass[i] * 0.85)
                is_anchor.append(True)
                adj[aid] = {i}
                adj[i].add(aid)

        for axis, bound_val in ((0, 0.0), (0, float(nx)), (1, 0.0)):
            if abs(p[axis] - bound_val) <= snap_tol:
                proj = p.copy()
                proj[axis] = bound_val
                ni = np.clip(np.round(proj).astype(int), 0, [nx, ny, nz])
                has_sup = bool(sup_mask_node[ni[0], ni[1], ni[2]]) if sup_mask_node is not None else True
                if has_sup and _line_solid_score(p, 0.8 * proj + 0.2 * p) > 0:
                    aid = len(pos_list)
                    pos_list.append(proj)
                    mass_list.append(node_mass[i])
                    is_anchor.append(True)
                    adj[aid] = {i}
                    adj[i].add(aid)

    # Equilibrium dead-end spur pruning: remove ALL unanchored degree-1 mid-air dead ends!
    changed = True
    while changed:
        changed = False
        for u in list(adj.keys()):
            if not is_anchor[u] and len(adj[u]) == 1:
                nb = next(iter(adj[u]))
                adj[nb].discard(u)
                adj[u].clear()
                changed = True

    all_pos = np.asarray(pos_list, dtype=np.float64)
    all_mass = np.asarray(mass_list, dtype=np.float64)

    # ------------------------------------------------------------------
    # 5. Planar-consistent through-curve continuation + smooth spline sweep
    # ------------------------------------------------------------------
    through_pair: dict[int, tuple[int, int]] = {}
    for u, nbrs_set in adj.items():
        if is_anchor[u] or len(nbrs_set) < 2:
            continue
        nbrs = sorted(nbrs_set)
        best_pair = None
        best_score = 1e9
        for ia, n1 in enumerate(nbrs):
            d1 = all_pos[n1] - all_pos[u]
            l1 = float(np.linalg.norm(d1))
            if l1 < 1e-5:
                continue
            u1 = d1 / l1
            for n2 in nbrs[ia + 1:]:
                d2 = all_pos[n2] - all_pos[u]
                l2 = float(np.linalg.norm(d2))
                if l2 < 1e-5:
                    continue
                u2 = d2 / l2
                cos_ang = float(np.dot(u1, u2))
                if cos_ang < -0.40:
                    # Keep side arches in their own Z-plane instead of jumping onto diagonal wind braces
                    z_jump = abs(u1[2] + u2[2]) * 0.25
                    mass_bonus = 0.28 * min(all_mass[n1], all_mass[n2]) / max(1.0, all_mass[u])
                    score = cos_ang + z_jump - mass_bonus
                    if score < best_score:
                        best_score = score
                        best_pair = (n1, n2)
        if best_pair is not None:
            through_pair[u] = best_pair

    def _next_through(node: int, prev_node: int) -> int | None:
        pair = through_pair.get(node)
        if pair is None:
            return None
        if pair[0] == prev_node:
            return pair[1]
        if pair[1] == prev_node:
            return pair[0]
        return None

    chains: list[list[int]] = []
    visited_edges: set[tuple[int, int]] = set()
    for u in sorted(adj):
        for nb in sorted(adj[u]):
            ekey = (min(u, nb), max(u, nb))
            if ekey in visited_edges:
                continue
            pair_u = through_pair.get(u)
            if pair_u is not None and nb in pair_u:
                other_u = pair_u[1] if pair_u[0] == nb else pair_u[0]
                if (min(u, other_u), max(u, other_u)) not in visited_edges:
                    continue
            chain = [u, nb]
            visited_edges.add(ekey)
            prev, cur = u, nb
            while True:
                nxt = _next_through(cur, prev)
                if nxt is None:
                    break
                ek2 = (min(cur, nxt), max(cur, nxt))
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev, cur = cur, nxt
            chains.append(chain)

    for u in sorted(adj):
        for nb in sorted(adj[u]):
            ekey = (min(u, nb), max(u, nb))
            if ekey not in visited_edges:
                chain = [u, nb]
                visited_edges.add(ekey)
                prev, cur = u, nb
                while True:
                    nxt = _next_through(cur, prev)
                    if nxt is None:
                        cands = [x for x in adj[cur] if (min(cur, x), max(cur, x)) not in visited_edges]
                        nxt = cands[0] if cands else None
                    if nxt is None or (min(cur, nxt), max(cur, nxt)) in visited_edges:
                        break
                    visited_edges.add((min(cur, nxt), max(cur, nxt)))
                    chain.append(nxt)
                    prev, cur = cur, nxt
                chains.append(chain)

    if not chains:
        return _finalize(verts_out, norms_out, cols_out, faces_out)

    # Smooth curved primary arches first & update shared junction coordinates so cables lock flush!
    for ch in sorted(chains, key=len, reverse=True):
        if len(ch) >= 3:
            pts = all_pos[ch]
            chord = pts[-1] - pts[0]
            chord_len = float(np.linalg.norm(chord))
            if chord_len > 1e-5:
                u_ch = chord / chord_len
                rel = pts[1:-1] - pts[0]
                proj = (rel @ u_ch)[:, None] * u_ch[None, :]
                max_dev = float(np.linalg.norm(rel - proj, axis=1).max())
                if max_dev > max(0.55, 0.045 * chord_len):
                    smoothed_nodes = _taubin_polyline(pts, iterations=12)
                    for k_node in range(1, len(ch) - 1):
                        if not is_anchor[ch[k_node]]:
                            all_pos[ch[k_node]] = smoothed_nodes[k_node]

    deck_top_y = max(
        (float(hi[1]) for lo, hi in solid_boxes if (hi[1] - lo[1]) < (hi[0] - lo[0]) * 0.25),
        default=-1e9,
    )
    chain_radii: list[float] = []
    chain_geom: list[tuple[list[int], np.ndarray, float, float]] = []
    for ch in chains:
        pts = all_pos[ch]
        total_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if total_len < 0.55 * step_avg:
            continue
        if solid_boxes:
            max_clear = max(
                min(float(np.linalg.norm(p_chk - np.clip(p_chk, lo, hi))) for lo, hi in solid_boxes)
                for p_chk in pts
            )
            if max_clear < 0.90 * step_avg:
                continue
        weights_deg = np.array([1.0 / max(1, len(adj[idx])) for idx in ch])
        vol_est = float(np.sum(all_mass[ch] * weights_deg)) * 1.50
        # Equivalent circular radius r = sqrt(Area / pi)
        eq_rad = sqrt(max(vol_est / max(total_len * pi, 1.0), 0.08))
        chord = pts[-1] - pts[0]
        chord_len = float(np.linalg.norm(chord))
        max_dev = 0.0
        if len(pts) > 2 and chord_len > 1e-5:
            u_ch = chord / chord_len
            rel = pts[1:-1] - pts[0]
            proj = (rel @ u_ch)[:, None] * u_ch[None, :]
            max_dev = float(np.linalg.norm(rel - proj, axis=1).max())
        chain_radii.append(eq_rad)
        chain_geom.append((ch, pts, chord_len, max_dev))

    if not chain_geom:
        return _finalize(verts_out, norms_out, cols_out, faces_out)

    r_p90 = float(np.percentile(chain_radii, 90))
    r_min = max(0.32, 0.0065 * max_dim)
    r_max = max(1.05, 0.022 * max_dim)
    welded_joints: dict[int, float] = {}

    for (ch, pts, chord_len, max_dev), raw_r in zip(chain_geom, chain_radii):
        r_rib = float(np.clip(1.06 * raw_r, r_min, r_max))
        is_straight = (len(pts) == 2) or (max_dev <= max(0.55, 0.045 * chord_len))
        verticality = abs(pts[-1][1] - pts[0][1]) / max(chord_len, 1e-5)
        above_deck = (deck_top_y > -1e8) and (min(float(pts[0][1]), float(pts[-1][1])) >= deck_top_y - 0.6)
        is_cable = (
            (above_deck and verticality > 0.62 and max_dev < 2.2 and chord_len < 0.72 * nx)
            or (is_straight and r_rib < 0.66 * r_p90 and chord_len > 1.8 * step_avg)
        )

        if is_cable:
            # Skip short broken hanger splinters that don't span a real structural height
            if above_deck and chord_len < 2.1 * step_avg:
                continue
            r_cab = float(np.clip(0.45 * r_rib, 0.24, 0.44))
            # Straighten vertical/inclined cable cleanly from start node to end node
            v_cursor = _append_smooth_tube(
                np.array([pts[0], pts[-1]]),
                r_cab,
                r_cab,
                COLOR_CABLE,
                sides=12,
                cap_ends=True,
                verts_out=verts_out,
                norms_out=norms_out,
                cols_out=cols_out,
                faces_out=faces_out,
                v_cursor=v_cursor,
            )
        elif is_straight:
            for ep in (ch[0], ch[-1]):
                if not is_anchor[ep]:
                    welded_joints[ep] = max(welded_joints.get(ep, 0.0), r_rib)
            v_cursor = _append_smooth_tube(
                np.array([pts[0], pts[-1]]),
                0.92 * r_rib,
                r_rib,
                COLOR_ARCH_RIB,
                sides=16,
                cap_ends=True,
                verts_out=verts_out,
                norms_out=norms_out,
                cols_out=cols_out,
                faces_out=faces_out,
                v_cursor=v_cursor,
            )
        else:
            # Silky Catmull-Rom spline upsampling -> zero kinks, zero bricks, constant sleek profile!
            fine_curve = _catmull_rom_upsample(_taubin_polyline(pts, iterations=10), samples_per_seg=6)
            for ep in (ch[0], ch[-1]):
                if not is_anchor[ep]:
                    welded_joints[ep] = max(welded_joints.get(ep, 0.0), r_rib)
            v_cursor = _append_smooth_tube(
                fine_curve,
                0.92 * r_rib,
                1.05 * r_rib,
                COLOR_ARCH_RIB,
                sides=18,
                cap_ends=True,
                verts_out=verts_out,
                norms_out=norms_out,
                cols_out=cols_out,
                faces_out=faces_out,
                v_cursor=v_cursor,
            )

    # Seamless flush spherical joints (radius matches minor semi-axis 0.90*j_rad -> zero bulge!)
    for j_idx, j_rad in welded_joints.items():
        if len(adj.get(j_idx, ())) >= 2:
            v_cursor = _append_joint_sphere(
                all_pos[j_idx],
                0.90 * j_rad,
                COLOR_ARCH_RIB,
                verts_out=verts_out,
                norms_out=norms_out,
                cols_out=cols_out,
                faces_out=faces_out,
                v_cursor=v_cursor,
            )

    return _finalize(verts_out, norms_out, cols_out, faces_out)


def _finalize(
    verts_out: list[np.ndarray],
    norms_out: list[np.ndarray],
    cols_out: list[np.ndarray],
    faces_out: list[np.ndarray],
) -> tuple[Mesh, np.ndarray, np.ndarray, np.ndarray]:
    empty_e = np.zeros((0, 3), dtype=np.float32)
    if not verts_out:
        empty_v = np.zeros((0, 3), dtype=np.float32)
        empty_f = np.zeros((0, 3), dtype=np.int32)
        return Mesh(empty_v, empty_f), empty_v, empty_v, empty_e
    v = np.vstack(verts_out).astype(np.float32, copy=False)
    n = np.vstack(norms_out).astype(np.float32, copy=False)
    c = np.vstack(cols_out).astype(np.float32, copy=False)
    f = np.vstack(faces_out).astype(np.int32, copy=False)
    return Mesh(v, f), n, c, empty_e
