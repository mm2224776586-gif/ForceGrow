"""Taichi CUDA Wavefront studio path-tracer with dual materials, soft shadows, AO, and water."""

import argparse
from math import cos, isqrt, pi, radians, sin, tan
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import taichi as ti

from cases import bridge, canopy, shelf_bracket, stool, torsion_tower
from forcegrow import config
from forcegrow.geom.mesh_post import Mesh, fixed_vertex_mask, vertex_normals

_CASE_SPECS = {
    "bridge": {
        "builder": bridge.build_showcase,
        "fallback_builder": bridge.build_b,
        "yaw": 0.44,
        "pitch": 0.22,
        "fov": 33.0,
        "dist": 2.95,
        "water": True,
        "organic_color": (0.11, 0.25, 0.32),  # Blue-gray steel separates thin members from the sky
        "organic_metal": 0.22,
        "organic_rough": 0.24,
        "passive_color": (0.20, 0.23, 0.27),  # Dark slate asphalt roadway deck
        "passive_metal": 0.08,
        "passive_rough": 0.52,
        "wood_passive": False,
        "title": "跨河通航系杆拱桥",
        "caption": "蓝灰色流线钢拱与吊杆 + 深岩灰桥面 · 桥下预留通航水道",
    },
    "canopy": {
        "builder": canopy.build,
        "fallback_builder": canopy.build,
        "yaw": 0.62,
        "pitch": 0.14,
        "fov": 36.0,
        "dist": 2.85,
        "water": False,
        "organic_color": (0.89, 0.85, 0.78),  # Warm champagne architectural concrete/titanium
        "organic_metal": 0.30,
        "organic_rough": 0.26,
        "passive_color": (0.22, 0.33, 0.42),  # Sleek architectural steel-glass roof slab
        "passive_metal": 0.52,
        "passive_rough": 0.18,
        "wood_passive": False,
        "title": "分形树状建筑雨棚",
        "caption": "四象限仿生树冠分叉支撑柱 + 钢构采光顶盖",
    },
    "shelf_bracket": {
        "builder": shelf_bracket.build_showcase,
        "fallback_builder": shelf_bracket.build,
        "yaw": 0.52,
        "pitch": 0.20,
        "fov": 35.0,
        "dist": 2.85,
        "water": False,
        "organic_color": (0.80, 0.54, 0.30),  # Anodized satin bronze-gold truss
        "organic_metal": 0.76,
        "organic_rough": 0.22,
        "passive_color": (0.17, 0.19, 0.22),  # Matte charcoal mounting & shelf plates
        "passive_metal": 0.32,
        "passive_rough": 0.42,
        "wood_passive": False,
        "title": "多肋镂空书架托架",
        "caption": "拉丝暖铜金多级分叉斜撑 + 哑光深空灰装配板",
    },
    "stool": {
        "builder": stool.build_showcase,
        "fallback_builder": stool.build,
        "yaw": 0.66,
        "pitch": 0.30,
        "fov": 35.0,
        "dist": 2.85,
        "water": False,
        "organic_color": (0.77, 0.80, 0.84),  # Brushed satin titanium legs
        "organic_metal": 0.70,
        "organic_rough": 0.23,
        "passive_color": (0.42, 0.24, 0.12),  # Procedural American walnut wood seat
        "passive_metal": 0.04,
        "passive_rough": 0.34,
        "wood_passive": True,
        "title": "胡桃木仿生四足方凳",
        "caption": "三维程序化胡桃木纹坐面 + 哑光钛银树枝状支撑腿",
    },
    "torsion_tower": {
        "builder": torsion_tower.build,
        "fallback_builder": torsion_tower.build,
        "yaw": 0.58,
        "pitch": 0.16,
        "fov": 35.0,
        "dist": 2.95,
        "water": False,
        "organic_color": (0.85, 0.78, 0.68),  # Brushed champagne-titanium diagrid exoskeleton
        "organic_metal": 0.68,
        "organic_rough": 0.21,
        "passive_color": (0.16, 0.22, 0.30),  # Deep architectural navy-slate crown ring
        "passive_metal": 0.45,
        "passive_rough": 0.20,
        "wood_passive": False,
        "title": "双螺旋受扭仿生晶格塔",
        "caption": "纯扭转力偶诱导出 ±45° 正交双螺旋斜交外骨骼（仿偕老同穴海绵/广州塔）",
    },
    "stress_veins": {
        "builder": bridge.build_showcase,
        "fallback_builder": bridge.build_b,
        "yaw": 0.41,
        "pitch": 0.21,
        "fov": 32.0,
        "dist": 2.90,
        "water": False,
        "organic_color": (0.90, 0.94, 0.98),
        "organic_metal": 0.16,
        "organic_rough": 0.12,
        "passive_color": (0.20, 0.24, 0.29),
        "passive_metal": 0.10,
        "passive_rough": 0.45,
        "wood_passive": False,
        "title": "X-Ray 冰晶半透明桥壳 · 三维拉压主应力脉络",
        "caption": "柯西应力张量特征分解：宝蓝脉络为主压应力传力拱(σ3)，赤金脉络为主拉应力吊杆与系梁(σ1)",
    },
}


def load_obj_mesh(path: Path) -> Mesh:
    """Parse vertices and triangles from a ForceGrow Wavefront OBJ file."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(tok.split("/")[0]) - 1 for tok in parts]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    if not verts or not faces:
        raise ValueError(f"Empty OBJ mesh: {path}")
    return Mesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))


def _classify_passive_vertices(mesh: Mesh, case_key: str) -> tuple[np.ndarray, tuple[float, float]]:
    """Return smooth per-vertex passive blend weight in [0, 1] and normalized channel x-bounds."""
    spec = _CASE_SPECS[case_key]
    verts = mesh.vertices
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    span_in = hi - lo

    for builder_fn in (spec["builder"], spec["fallback_builder"]):
        built = builder_fn(1.0)
        expected = np.asarray(built.res, dtype=float) * built.mm_per_cell
        ratio = span_in / np.maximum(expected, 1e-6)
        if np.all((0.75 <= ratio) & (ratio <= 1.30)):
            grid_pts = verts / built.mm_per_cell
            if built.solid:
                dist = np.minimum.reduce([region(grid_pts) for region in built.solid])
                # Smooth transition over [0.35, 0.75] cells eliminates jagged triangle-border teeth
                blend = np.clip((0.75 - dist) / 0.40, 0.0, 1.0).astype(np.float32)
            else:
                blend = np.zeros(len(verts), dtype=np.float32)
            chan_bounds = (-0.28, 0.28)
            if case_key == "bridge":
                c_lo, c_hi = (34 / 120, 86 / 120) if built.name == "bridge_showcase" else (32 / 96, 64 / 96)
                scale = 2.0 / max(span_in)
                mid_x = 0.5 * (lo[0] + hi[0])
                chan_bounds = (
                    float(((lo[0] + c_lo * span_in[0]) - mid_x) * scale),
                    float(((lo[0] + c_hi * span_in[0]) - mid_x) * scale),
                )
            return blend, chan_bounds

    rel_y = (verts[:, 1] - lo[1]) / max(1e-6, span_in[1])
    blend = np.clip((rel_y - 0.88) / 0.04, 0.0, 1.0).astype(np.float32)
    return blend, (-0.28, 0.28)


@ti.data_oriented
class GPUStudioRenderer:
    """Wavefront Monte-Carlo path-tracer on Taichi CUDA (fast compile, zero inlining explosion)."""

    GRID_N = 64

    def __init__(
        self,
        mesh: Mesh,
        mat_flags: np.ndarray,
        *,
        width: int = 1600,
        height: int = 1000,
    ) -> None:
        self.width = width
        self.height = height
        self.chan_bounds = (-0.28, 0.28)

        lo = mesh.vertices.min(axis=0)
        hi = mesh.vertices.max(axis=0)
        scale = 2.0 / float(np.max(hi - lo))
        origin = np.array([0.5 * (lo[0] + hi[0]), lo[1], 0.5 * (lo[2] + hi[2])], dtype=np.float64)
        v_norm = ((mesh.vertices - origin) * scale).astype(np.float32)
        n_vert = vertex_normals(Mesh(v_norm.astype(np.float64), mesh.faces)).astype(np.float32)
        self.bounds_lo = v_norm.min(axis=0)
        self.bounds_hi = v_norm.max(axis=0)

        bmin = v_norm.min(axis=0) - 2e-3
        bmax = v_norm.max(axis=0) + 2e-3
        self.bmin = ti.Vector.field(3, ti.f32, shape=())
        self.bmax = ti.Vector.field(3, ti.f32, shape=())
        self.bmin[None] = bmin
        self.bmax[None] = bmax

        n_tris = len(mesh.faces)
        n_cells = self.GRID_N ** 3
        self.n_tris = n_tris

        self.v0 = ti.Vector.field(3, ti.f32, shape=n_tris)
        self.e1 = ti.Vector.field(3, ti.f32, shape=n_tris)
        self.e2 = ti.Vector.field(3, ti.f32, shape=n_tris)
        self.vn0 = ti.Vector.field(3, ti.f32, shape=n_tris)
        self.vn1 = ti.Vector.field(3, ti.f32, shape=n_tris)
        self.vn2 = ti.Vector.field(3, ti.f32, shape=n_tris)
        self.vm0 = ti.field(ti.f32, shape=n_tris)
        self.vm1 = ti.field(ti.f32, shape=n_tris)
        self.vm2 = ti.field(ti.f32, shape=n_tris)

        tv0 = v_norm[mesh.faces[:, 0]]
        tv1 = v_norm[mesh.faces[:, 1]]
        tv2 = v_norm[mesh.faces[:, 2]]
        self.v0.from_numpy(tv0)
        self.e1.from_numpy(tv1 - tv0)
        self.e2.from_numpy(tv2 - tv0)
        self.vn0.from_numpy(n_vert[mesh.faces[:, 0]])
        self.vn1.from_numpy(n_vert[mesh.faces[:, 1]])
        self.vn2.from_numpy(n_vert[mesh.faces[:, 2]])
        v_blend = mat_flags.astype(np.float32)
        self.vm0.from_numpy(v_blend[mesh.faces[:, 0]])
        self.vm1.from_numpy(v_blend[mesh.faces[:, 1]])
        self.vm2.from_numpy(v_blend[mesh.faces[:, 2]])

        # Build 3D uniform grid CSR on GPU in milliseconds
        self.cell_count = ti.field(ti.i32, shape=n_cells)
        self.cell_start = ti.field(ti.i32, shape=n_cells)
        self.cell_cursor = ti.field(ti.i32, shape=n_cells)
        self.cell_count.fill(0)
        self._count_grid_cells()
        counts_np = self.cell_count.to_numpy()
        starts_np = np.zeros(n_cells, dtype=np.int32)
        np.cumsum(counts_np[:-1], out=starts_np[1:])
        total_refs = max(1, int(counts_np.sum()))
        self.cell_start.from_numpy(starts_np)
        self.cell_cursor.from_numpy(starts_np)
        self.tri_list = ti.field(ti.i32, shape=total_refs)
        self._fill_grid_cells()

        # Wavefront G-buffer per pixel for the current sample
        self.ray_d = ti.Vector.field(3, ti.f32, shape=(width, height))
        self.hit_kind = ti.field(ti.i32, shape=(width, height))  # 0=sky, 1=mesh, 2=ground/water, 3=refl
        self.hit_pos = ti.Vector.field(3, ti.f32, shape=(width, height))
        self.hit_nrm = ti.Vector.field(3, ti.f32, shape=(width, height))
        self.hit_mat = ti.field(ti.f32, shape=(width, height))
        self.refl_fres = ti.field(ti.f32, shape=(width, height))
        self.base_col = ti.Vector.field(3, ti.f32, shape=(width, height))

        self.accum = ti.Vector.field(3, ti.f32, shape=(width, height))
        self.image = ti.Vector.field(3, ti.f32, shape=(width, height))

    @ti.kernel
    def _count_grid_cells(self):
        gn = ti.static(self.GRID_N)
        bmin = self.bmin[None]
        cell_sz = (self.bmax[None] - bmin) / gn
        for t in range(self.n_tris):
            p0 = self.v0[t]
            p1 = p0 + self.e1[t]
            p2 = p0 + self.e2[t]
            lo = ti.max(0, ti.min(gn - 1, ti.floor((ti.min(p0, p1, p2) - bmin) / cell_sz, ti.i32)))
            hi = ti.max(0, ti.min(gn - 1, ti.floor((ti.max(p0, p1, p2) - bmin) / cell_sz, ti.i32)))
            for ix in range(lo[0], hi[0] + 1):
                for iy in range(lo[1], hi[1] + 1):
                    for iz in range(lo[2], hi[2] + 1):
                        ti.atomic_add(self.cell_count[(ix * gn + iy) * gn + iz], 1)

    @ti.kernel
    def _fill_grid_cells(self):
        gn = ti.static(self.GRID_N)
        bmin = self.bmin[None]
        cell_sz = (self.bmax[None] - bmin) / gn
        for t in range(self.n_tris):
            p0 = self.v0[t]
            p1 = p0 + self.e1[t]
            p2 = p0 + self.e2[t]
            lo = ti.max(0, ti.min(gn - 1, ti.floor((ti.min(p0, p1, p2) - bmin) / cell_sz, ti.i32)))
            hi = ti.max(0, ti.min(gn - 1, ti.floor((ti.max(p0, p1, p2) - bmin) / cell_sz, ti.i32)))
            for ix in range(lo[0], hi[0] + 1):
                for iy in range(lo[1], hi[1] + 1):
                    for iz in range(lo[2], hi[2] + 1):
                        slot = ti.atomic_add(self.cell_cursor[(ix * gn + iy) * gn + iz], 1)
                        self.tri_list[slot] = t

    @ti.func
    def _intersect_tri(self, ro, rd, idx):
        v0 = self.v0[idx]
        e1 = self.e1[idx]
        e2 = self.e2[idx]
        h = rd.cross(e2)
        a = e1.dot(h)
        t_hit = 1e20
        u_hit = 0.0
        v_hit = 0.0
        if ti.abs(a) > 1e-8:
            f = 1.0 / a
            s = ro - v0
            u = f * s.dot(h)
            if 0.0 <= u <= 1.0:
                q = s.cross(e1)
                v = f * rd.dot(q)
                if 0.0 <= v and u + v <= 1.0:
                    t = f * e2.dot(q)
                    if t > 1e-4:
                        t_hit, u_hit, v_hit = t, u, v
        return t_hit, u_hit, v_hit

    @ti.func
    def _trace_closest(self, ro, rd, max_dist):
        bmin = self.bmin[None]
        bmax = self.bmax[None]
        inv_d = 1.0 / ti.select(ti.abs(rd) < 1e-8, ti.Vector([1e-8, 1e-8, 1e-8]), rd)
        t0s = (bmin - ro) * inv_d
        t1s = (bmax - ro) * inv_d
        tmin = ti.max(0.0, ti.min(t0s, t1s).max())
        tmax = ti.min(max_dist, ti.max(t0s, t1s).min())

        best_t = 1e20
        best_id = -1
        best_u = 0.0
        best_v = 0.0
        if tmin < tmax:
            gn = ti.static(self.GRID_N)
            cell_sz = (bmax - bmin) / gn
            pos = ro + (tmin + 1e-5) * rd
            cell = ti.max(0, ti.min(gn - 1, ti.floor((pos - bmin) / cell_sz, ti.i32)))
            step = ti.Vector([1 if rd[k] >= 0 else -1 for k in range(3)])
            next_t = ti.Vector([0.0, 0.0, 0.0])
            delta_t = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                bound = bmin[k] + (cell[k] + (1 if step[k] > 0 else 0)) * cell_sz[k]
                next_t[k] = (bound - ro[k]) * inv_d[k]
                delta_t[k] = ti.abs(cell_sz[k] * inv_d[k])

            t_cur = tmin
            for _ in range(192):
                if t_cur >= tmax or (cell < 0).any() or (cell >= gn).any():
                    break
                c_idx = (cell[0] * gn + cell[1]) * gn + cell[2]
                start = self.cell_start[c_idx]
                cnt = self.cell_count[c_idx]
                for i in range(cnt):
                    tri_idx = self.tri_list[start + i]
                    th, uh, vh = self._intersect_tri(ro, rd, tri_idx)
                    if th < best_t and th <= max_dist:
                        best_t, best_id, best_u, best_v = th, tri_idx, uh, vh
                t_exit = next_t.min()
                if best_t <= t_exit + 1e-4:
                    break
                t_cur = t_exit
                if next_t[0] <= next_t[1] and next_t[0] <= next_t[2]:
                    cell[0] += step[0]
                    next_t[0] += delta_t[0]
                elif next_t[1] <= next_t[2]:
                    cell[1] += step[1]
                    next_t[1] += delta_t[1]
                else:
                    cell[2] += step[2]
                    next_t[2] += delta_t[2]

        hit_n = ti.Vector([0.0, 1.0, 0.0])
        mat = 0.0
        if best_id >= 0:
            w = 1.0 - best_u - best_v
            raw_n = w * self.vn0[best_id] + best_u * self.vn1[best_id] + best_v * self.vn2[best_id]
            hit_n = raw_n.normalized()
            if hit_n.dot(rd) > 0:
                hit_n = -hit_n
            mat = w * self.vm0[best_id] + best_u * self.vm1[best_id] + best_v * self.vm2[best_id]
        return best_t, best_id, hit_n, mat

    @ti.func
    def _trace_any_hit(self, ro, rd, max_dist):
        """Fast shadow/AO any-hit query: exits immediately upon first intersection."""
        bmin = self.bmin[None]
        bmax = self.bmax[None]
        inv_d = 1.0 / ti.select(ti.abs(rd) < 1e-8, ti.Vector([1e-8, 1e-8, 1e-8]), rd)
        t0s = (bmin - ro) * inv_d
        t1s = (bmax - ro) * inv_d
        tmin = ti.max(0.0, ti.min(t0s, t1s).max())
        tmax = ti.min(max_dist, ti.max(t0s, t1s).min())

        hit = 0
        if tmin < tmax:
            gn = ti.static(self.GRID_N)
            cell_sz = (bmax - bmin) / gn
            pos = ro + (tmin + 1e-5) * rd
            cell = ti.max(0, ti.min(gn - 1, ti.floor((pos - bmin) / cell_sz, ti.i32)))
            step = ti.Vector([1 if rd[k] >= 0 else -1 for k in range(3)])
            next_t = ti.Vector([0.0, 0.0, 0.0])
            delta_t = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                bound = bmin[k] + (cell[k] + (1 if step[k] > 0 else 0)) * cell_sz[k]
                next_t[k] = (bound - ro[k]) * inv_d[k]
                delta_t[k] = ti.abs(cell_sz[k] * inv_d[k])

            t_cur = tmin
            for _ in range(128):
                if hit != 0 or t_cur >= tmax or (cell < 0).any() or (cell >= gn).any():
                    break
                c_idx = (cell[0] * gn + cell[1]) * gn + cell[2]
                start = self.cell_start[c_idx]
                cnt = self.cell_count[c_idx]
                for i in range(cnt):
                    tri_idx = self.tri_list[start + i]
                    if self.vm0[tri_idx] < 1.5 or self.vm0[tri_idx] >= 2.5:
                        th, _u1, _u2 = self._intersect_tri(ro, rd, tri_idx)
                        if th < max_dist:
                            hit = 1
                            break
                t_cur = next_t.min()
                if next_t[0] <= next_t[1] and next_t[0] <= next_t[2]:
                    cell[0] += step[0]
                    next_t[0] += delta_t[0]
                elif next_t[1] <= next_t[2]:
                    cell[1] += step[1]
                    next_t[1] += delta_t[1]
                else:
                    cell[2] += step[2]
                    next_t[2] += delta_t[2]
        return hit

    @ti.func
    def _sky_color(self, rd, water_mode):
        t = ti.max(0.0, rd[1])
        zenith = ti.Vector([0.74, 0.82, 0.90]) if water_mode != 0 else ti.Vector([0.87, 0.89, 0.92])
        horizon = ti.Vector([0.93, 0.92, 0.90]) if water_mode != 0 else ti.Vector([0.95, 0.94, 0.92])
        w = ti.pow(t, 0.58)
        return horizon * (1.0 - w) + zenith * w

    @ti.func
    def _walnut_wood(self, p):
        q = p * 9.5 + ti.Vector([1.7, 0.0, 2.3])
        warp = 0.22 * ti.sin(q[0] * 1.9 + ti.cos(q[2] * 2.4)) + 0.11 * ti.sin(q[2] * 5.2)
        rings = 0.5 + 0.5 * ti.sin((ti.sqrt((q[0] + 4.5) ** 2 + (q[2] * 0.65) ** 2) + warp) * 7.5)
        fibers = 0.5 + 0.5 * ti.sin(q[0] * 38.0 + warp * 12.0)
        dark = ti.Vector([0.23, 0.12, 0.06])
        warm = ti.Vector([0.49, 0.29, 0.15])
        return (dark * (1.0 - rings) + warm * rings) * (0.90 + 0.14 * fibers)

    @ti.func
    def _cosine_hemisphere(self, n):
        r1 = ti.random(ti.f32)
        r2 = ti.random(ti.f32)
        phi = 2.0 * pi * r1
        sr = ti.sqrt(r2)
        t1 = ti.Vector([1.0, 0.0, 0.0]) if ti.abs(n[0]) < 0.8 else ti.Vector([0.0, 1.0, 0.0])
        u = n.cross(t1).normalized()
        v = n.cross(u)
        return (u * (ti.cos(phi) * sr) + v * (ti.sin(phi) * sr) + n * ti.sqrt(1.0 - r2)).normalized()

    @ti.kernel
    def _kernel_primary(
        self,
        cam_pos: ti.types.vector(3, ti.f32),
        cam_fwd: ti.types.vector(3, ti.f32),
        cam_right: ti.types.vector(3, ti.f32),
        cam_up: ti.types.vector(3, ti.f32),
        half_h: ti.f32,
        aspect: ti.f32,
        water_mode: ti.i32,
        chan_lo: ti.f32,
        chan_hi: ti.f32,
        strata: ti.i32, stratum: ti.i32,
    ):
        for px, py in self.hit_kind:
            dx, dy = ti.random(ti.f32), ti.random(ti.f32)
            if strata > 1:
                dx = (stratum % strata + dx) / strata
                dy = (stratum // strata + dy) / strata
            u = (2.0 * (px + dx) / self.width - 1.0) * aspect * half_h
            v = (1.0 - 2.0 * (py + dy) / self.height) * half_h
            rd = (cam_fwd + u * cam_right + v * cam_up).normalized()
            self.ray_d[px, py] = rd
            self.refl_fres[px, py] = 0.0

            ro_cur = cam_pos
            rd_cur = rd
            glass_tint = ti.Vector([1.0, 1.0, 1.0])
            t_mesh = 1e20
            tri_id = -1
            hit_n = ti.Vector([0.0, 1.0, 0.0])
            mat = 0.0
            hit_p = cam_pos
            for _ in range(6):
                tm, tid, hn, m = self._trace_closest(ro_cur, rd_cur, 30.0)
                if tid < 0:
                    tri_id = -1
                    break
                hp = ro_cur + tm * rd_cur
                if 1.5 <= m < 2.5:
                    cos_i = ti.abs(hn.dot(rd_cur))
                    p_refl = 0.09 + 0.56 * ti.pow(1.0 - cos_i, 3.2)
                    if ti.random(ti.f32) < p_refl:
                        t_mesh, tri_id, hit_n, mat, hit_p = tm, tid, hn, m, hp
                        break
                    glass_tint *= ti.Vector([0.93, 0.965, 0.995])
                    ro_cur = hp + 1.8e-3 * rd_cur
                    jitter_g = ti.Vector([ti.random() - 0.5, ti.random() - 0.5, ti.random() - 0.5]) * 0.016
                    rd_cur = (rd_cur + jitter_g).normalized()
                    self.ray_d[px, py] = rd_cur
                else:
                    t_mesh, tri_id, hit_n, mat, hit_p = tm, tid, hn, m, hp
                    break

            t_ground = 1e20
            if rd_cur[1] < -1e-5:
                tg = -ro_cur[1] / rd_cur[1]
                if tg > 1e-4:
                    t_ground = tg

            if tri_id >= 0 and t_mesh <= t_ground:
                self.hit_kind[px, py] = 1
                self.hit_pos[px, py] = hit_p
                self.hit_nrm[px, py] = hit_n
                self.hit_mat[px, py] = mat
                self.base_col[px, py] = glass_tint
            elif t_ground < 24.0:
                gp = ro_cur + t_ground * rd_cur
                self.hit_kind[px, py] = 2
                self.hit_pos[px, py] = gp
                if water_mode != 0:
                    wnx = 0.014 * ti.sin(gp[0] * 26.0 + gp[2] * 9.0) + 0.008 * ti.cos(gp[2] * 42.0)
                    wnz = 0.014 * ti.cos(gp[2] * 22.0 - gp[0] * 7.0)
                    wn = ti.Vector([wnx, 1.0, wnz]).normalized()
                    self.hit_nrm[px, py] = wn
                    water_tint = ti.Vector([0.11, 0.25, 0.31])
                    dist_lane = ti.min(ti.abs(gp[0] - chan_lo), ti.abs(gp[0] - chan_hi))
                    if dist_lane < 0.012 and ti.abs(gp[2]) < 0.95 and ti.sin(gp[2] * 28.0) > -0.2:
                        water_tint = ti.Vector([0.92, 0.56, 0.16])
                        self.hit_mat[px, py] = 1.0
                    else:
                        self.hit_mat[px, py] = 0.0
                    self.base_col[px, py] = water_tint * glass_tint
                else:
                    self.hit_nrm[px, py] = ti.Vector([0.0, 1.0, 0.0])
                    self.hit_mat[px, py] = 0.0
                    self.base_col[px, py] = ti.Vector([0.945, 0.935, 0.915]) * glass_tint
            else:
                self.hit_kind[px, py] = 0
                self.base_col[px, py] = self._sky_color(rd_cur, water_mode) * glass_tint

    @ti.kernel
    def _kernel_water_reflect(self):
        """Redirect water hits along Fresnel reflection rays so bridge reflects in river."""
        for px, py in self.hit_kind:
            if self.hit_kind[px, py] == 2 and self.hit_mat[px, py] < 0.5:
                rd = self.ray_d[px, py]
                gp = self.hit_pos[px, py]
                wn = self.hit_nrm[px, py]
                cos_t = ti.max(0.0, (-rd).dot(wn))
                fres = 0.08 + 0.78 * ti.pow(1.0 - cos_t, 4.0)
                refl_rd = (rd - 2.0 * rd.dot(wn) * wn).normalized()
                rt, r_id, rn, rmat = self._trace_closest(gp + ti.Vector([0.0, 2e-3, 0.0]), refl_rd, 16.0)
                self.refl_fres[px, py] = fres
                self.ray_d[px, py] = refl_rd
                if r_id >= 0:
                    self.hit_kind[px, py] = 3  # Reflected mesh hit!
                    self.hit_pos[px, py] = gp + rt * refl_rd
                    self.hit_nrm[px, py] = rn
                    self.hit_mat[px, py] = rmat

    @ti.kernel
    def _kernel_shade(
        self,
        org_col: ti.types.vector(3, ti.f32),
        org_metal: ti.f32,
        org_rough: ti.f32,
        pas_col: ti.types.vector(3, ti.f32),
        pas_metal: ti.f32,
        pas_rough: ti.f32,
        wood_passive: ti.i32,
        water_mode: ti.i32,
    ):
        for px, py in self.accum:
            kind = self.hit_kind[px, py]
            sample_col = self.base_col[px, py]

            if kind == 1 or kind == 3:
                p = self.hit_pos[px, py]
                n = self.hit_nrm[px, py]
                view_dir = -self.ray_d[px, py]
                raw_mat = self.hit_mat[px, py]
                w_pas = ti.min(1.0, ti.max(0.0, raw_mat))

                pas_albedo = self._walnut_wood(p) if (wood_passive != 0 and w_pas > 0.01) else pas_col
                albedo = org_col * (1.0 - w_pas) + pas_albedo * w_pas
                metallic = org_metal * (1.0 - w_pas) + pas_metal * w_pas
                roughness = org_rough * (1.0 - w_pas) + pas_rough * w_pas
                emissive = ti.Vector([0.0, 0.0, 0.0])
                if 1.5 <= raw_mat < 2.5:
                    albedo = ti.Vector([0.90, 0.95, 0.99])
                    metallic = 0.14
                    roughness = 0.10
                elif 2.5 <= raw_mat < 3.5:
                    albedo = ti.Vector([0.05, 0.38, 0.88])
                    metallic = 0.45
                    roughness = 0.20
                    emissive = albedo * 0.10
                elif raw_mat >= 3.5:
                    albedo = ti.Vector([0.95, 0.24, 0.09])
                    metallic = 0.45
                    roughness = 0.20
                    emissive = albedo * 0.10

                key_base = ti.Vector([-0.55, 0.86, 0.62]).normalized()
                jitter = ti.Vector([ti.random() - 0.5, ti.random() - 0.5, ti.random() - 0.5]) * 0.18
                l_key = (key_base + jitter).normalized()
                l_fill = ti.Vector([0.70, 0.55, 0.45]).normalized()
                l_rim = ti.Vector([0.12, 0.62, -0.78]).normalized()

                p_eps = p + 1.5e-3 * n
                vis_key = 1.0 - 0.86 * ti.cast(self._trace_any_hit(p_eps, l_key, 10.0), ti.f32)
                ao_dir = self._cosine_hemisphere(n)
                ao_occ = self._trace_any_hit(p_eps, ao_dir, 0.85)
                ao = 0.24 if ao_occ != 0 else 1.0

                diff_color = albedo * (1.0 - 0.72 * metallic)
                f0 = ti.Vector([0.04, 0.04, 0.04]) * (1.0 - metallic) + albedo * metallic
                shininess = ti.max(8.0, 2.0 / ti.max(1e-3, roughness ** 4) - 2.0)

                lit = diff_color * self._sky_color(n, water_mode) * (0.44 * ao)
                if ao_occ != 0:
                    lit += diff_color * albedo * 0.09

                ndotl1 = ti.max(0.0, n.dot(l_key))
                if ndotl1 > 0.0:
                    h1 = (l_key + view_dir).normalized()
                    fres1 = f0 + (1.0 - f0) * ti.pow(1.0 - ti.max(0.0, view_dir.dot(h1)), 5.0)
                    spec1 = fres1 * ((shininess + 2.0) / (8.0 * pi)) * ti.pow(ti.max(0.0, n.dot(h1)), shininess)
                    lit += (diff_color / pi + spec1) * ti.Vector([1.36, 1.29, 1.20]) * vis_key * ndotl1

                ndotl2 = ti.max(0.0, n.dot(l_fill))
                if ndotl2 > 0.0:
                    h2 = (l_fill + view_dir).normalized()
                    spec2 = f0 * ((shininess + 2.0) / (12.0 * pi)) * ti.pow(ti.max(0.0, n.dot(h2)), shininess * 0.55)
                    lit += (diff_color / pi + spec2) * ti.Vector([0.52, 0.60, 0.72]) * (0.45 + 0.55 * ao) * ndotl2

                ndotl3 = ti.max(0.0, n.dot(l_rim))
                if ndotl3 > 0.0:
                    h3 = (l_rim + view_dir).normalized()
                    spec3 = f0 * 0.32 * ti.pow(ti.max(0.0, n.dot(h3)), shininess * 0.5)
                    lit += (diff_color * 0.14 + spec3) * ti.Vector([0.74, 0.80, 0.88]) * ndotl3

                if metallic > 0.18 or roughness < 0.25:
                    refl_d = (-view_dir - 2.0 * (-view_dir).dot(n) * n).normalized()
                    fres_env = f0 + (1.0 - f0) * ti.pow(1.0 - ti.max(0.0, n.dot(view_dir)), 5.0)
                    lit += fres_env * self._sky_color(refl_d, water_mode) * (0.28 * ao)

                if kind == 3:
                    fres_w = self.refl_fres[px, py]
                    sample_col = self.base_col[px, py] * (1.0 - fres_w) + (lit + emissive) * fres_w
                else:
                    sample_col = (lit + emissive) * self.base_col[px, py]

            elif kind == 2:
                gp = self.hit_pos[px, py]
                radial = ti.sqrt(gp[0] * gp[0] + gp[2] * gp[2])
                fade = ti.exp(-0.08 * radial * radial)
                key_l = (ti.Vector([-0.55, 0.86, 0.62]).normalized() + 0.18 * ti.Vector([
                    ti.random() - 0.5, ti.random() - 0.5, ti.random() - 0.5,
                ])).normalized()
                g_eps = gp + ti.Vector([0.0, 2e-3, 0.0])
                s_key = 1.0 - 0.44 * ti.cast(self._trace_any_hit(g_eps, key_l, 9.0), ti.f32)
                ao_d = self._cosine_hemisphere(ti.Vector([0.0, 1.0, 0.0]))
                s_ao = 0.52 if self._trace_any_hit(g_eps, ao_d, 0.55) != 0 else 1.0

                if water_mode != 0:
                    fres_w = self.refl_fres[px, py]
                    sky_refl = self._sky_color(self.ray_d[px, py], water_mode)
                    water_base = self.base_col[px, py] * (0.58 + 0.42 * s_key)
                    w_col = water_base * (1.0 - fres_w) + sky_refl * fres_w
                    horizon = ti.Vector([0.92, 0.92, 0.90])
                    sample_col = horizon * (1.0 - fade) + w_col * fade
                else:
                    paper = self.base_col[px, py]
                    lit_floor = paper * (0.62 * s_key + 0.38) * (0.46 + 0.54 * s_ao)
                    sample_col = paper * (1.0 - fade) + lit_floor * fade

            self.accum[px, py] += sample_col

    @ti.kernel
    def _tonemap(self, total_spp: ti.i32):
        inv = 1.0 / ti.cast(total_spp, ti.f32)
        for px, py in self.image:
            x = self.accum[px, py] * inv * 1.03
            mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
            clamped = ti.min(1.0, ti.max(0.0, mapped))
            self.image[px, py] = ti.pow(clamped, 1.0 / 2.2)

    def render(self, case_key: str, *, samples: int = 128) -> Image.Image:
        spec = _CASE_SPECS[case_key]
        self.accum.fill(0.0)
        yaw, pitch = spec["yaw"], spec["pitch"]
        fwd = -np.array([sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)], dtype=np.float32)
        right = np.array([cos(yaw), 0.0, -sin(yaw)], dtype=np.float32)
        up = np.cross(right, fwd).astype(np.float32)
        half_h = float(tan(radians(spec["fov"]) * 0.5))
        aspect = self.width / self.height
        chan_lo, chan_hi = self.chan_bounds
        water_flag = int(spec["water"])

        # Exact perspective auto-framing so every model + shadow/reflection fits with clean margins
        lo = self.bounds_lo.copy()
        hi = self.bounds_hi.copy()
        if water_flag:
            lo[1] = min(lo[1], -0.10 * hi[1])  # Reserve lower frame margin for river reflection
        else:
            lo[1] = min(lo[1], -0.06 * hi[1])  # Reserve subtle floor shadow margin
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float32,
        )
        cx = corners @ right
        cy = corners @ up
        target = (0.5 * (cx.min() + cx.max()) * right + 0.5 * (cy.min() + cy.max()) * up).astype(np.float32)
        rel = corners - target
        rx = np.abs(rel @ right)
        ry = np.abs(rel @ up)
        rz = rel @ fwd
        fill = 0.78 if not water_flag else 0.91
        req_dist = np.maximum(
            rx / (fill * aspect * half_h) - rz,
            ry / (fill * half_h) - rz,
        )
        dist = float(max(2.2, np.max(req_dist)))
        cam_pos = target - dist * fwd

        strata = isqrt(samples) if case_key == 'bridge' else 1
        for sample in range(samples):
            self._kernel_primary(
                cam_pos, fwd, right, up, half_h, aspect,
                water_flag, float(chan_lo), float(chan_hi),
                strata if sample < strata * strata else 1, sample,
            )
            if water_flag:
                self._kernel_water_reflect()
            self._kernel_shade(
                spec["organic_color"], float(spec["organic_metal"]), float(spec["organic_rough"]),
                spec["passive_color"], float(spec["passive_metal"]), float(spec["passive_rough"]),
                int(spec["wood_passive"]), water_flag,
            )

        self._tonemap(samples)
        arr = (self.image.to_numpy().swapaxes(0, 1) * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)


def render_obj_file(
    case_key: str,
    obj_path: Path,
    out_path: Path,
    *,
    samples: int = 128,
    size: tuple[int, int] | None = None,
) -> None:
    """Load a ForceGrow OBJ, classify dual materials, path-trace on GPU, and save PNG."""
    if size is None:
        size = (3200, 2000) if case_key == 'bridge' else (1600, 1000)
    mesh = load_obj_mesh(obj_path)
    mat_flags, chan_bounds = _classify_passive_vertices(mesh, case_key)
    renderer = GPUStudioRenderer(mesh, mat_flags, width=size[0], height=size[1])
    renderer.chan_bounds = chan_bounds
    img = renderer.render(case_key, samples=samples)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Rendered {case_key} ({len(mesh.faces)} triangles, {samples} SPP) -> {out_path}", flush=True)


def compose_showcase_gallery(renders: dict[str, Path], out_path: Path) -> None:
    """Assemble a 2×2 high-resolution presentation poster of the four signature structures."""
    tile_w, tile_h = 900, 562
    pad, header_h, cap_h = 26, 92, 54
    W = pad * 3 + tile_w * 2
    H = header_h + pad * 2 + (tile_h + cap_h) * 2 + 12
    poster = Image.new("RGB", (W, H), (245, 243, 237))
    draw = ImageDraw.Draw(poster)

    reg_font = "C:/Windows/Fonts/msyh.ttc"
    bold_font = "C:/Windows/Fonts/msyhbd.ttc"
    f_h1 = ImageFont.truetype(bold_font, 30) if Path(bold_font).exists() else ImageFont.load_default()
    f_sub = ImageFont.truetype(reg_font, 16) if Path(reg_font).exists() else ImageFont.load_default()
    f_t = ImageFont.truetype(bold_font, 19) if Path(bold_font).exists() else ImageFont.load_default()
    f_c = ImageFont.truetype(reg_font, 14) if Path(reg_font).exists() else ImageFont.load_default()

    draw.text(
        (pad, 20),
        "ForceGrow  ·  三维异形结构生成式拓扑优化设计作品集",
        font=f_h1,
        fill=(21, 34, 50),
    )
    draw.text(
        (pad, 60),
        "自研 Taichi GPU 无矩阵有限元 + Heaviside 锐化滤波 + 锁边界 Taubin 光顺 + GPU 蒙特卡洛双材质光追渲染",
        font=f_sub,
        fill=(82, 100, 118),
    )

    order = ["bridge", "canopy", "shelf_bracket", "stool"]
    for idx, key in enumerate(order):
        if key not in renders or not renders[key].exists():
            continue
        r, c = divmod(idx, 2)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + r * (tile_h + cap_h + pad)
        draw.rounded_rectangle(
            (x0 - 2, y0 - 2, x0 + tile_w + 2, y0 + tile_h + cap_h + 2),
            radius=12,
            fill=(255, 255, 255),
            outline=(208, 216, 226),
            width=2,
        )
        tile = Image.open(renders[key]).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        poster.paste(tile, (x0, y0))
        spec = _CASE_SPECS[key]
        draw.text((x0 + 16, y0 + tile_h + 13), spec["title"], font=f_t, fill=(21, 34, 50))
        tw = int(draw.textlength(spec["title"], font=f_t))
        draw.text(
            (x0 + 32 + tw, y0 + tile_h + 16),
            f"—  {spec['caption']}",
            font=f_c,
            fill=(95, 112, 130),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    poster.save(out_path)
    print(f"Saved 2x2 showcase gallery poster -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=tuple(_CASE_SPECS))
    parser.add_argument("obj", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()
    config.init()
    ti.set_logging_level(ti.WARN)
    render_obj_file(args.case, args.obj, args.out, samples=args.samples)


if __name__ == "__main__":
    main()
