"""Modern full-Chinese interactive 3D topology optimization presentation studio."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
import ctypes.wintypes
from dataclasses import dataclass
from datetime import datetime
from math import ceil, cos, hypot, pi, sin
from pathlib import Path
import sys
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Callable
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import zoom
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageTk
import taichi as ti

from cases import bridge, bridge_deck, canopy, cantilever, shelf_bracket, torsion_tower
from forcegrow import config
from forcegrow.fem.multigrid import GeometricMultigrid
from forcegrow.fem.grid import DESIGN, VOID
from forcegrow.geom.case import Case, rasterize
from forcegrow.geom.export import write_obj
from forcegrow.geom.marching_cubes import MarchingCubes
from forcegrow.geom.mesh_post import export_surface
from forcegrow.opt.filter import DensityFilter
from forcegrow.opt.simp import OCUpdater, Optimizer
from forcegrow.ui.camera_ray import OrbitCamera
from forcegrow.ui.picking import Hit, pick
from forcegrow.ui.surface import SurfaceDisplay, _interpolate_nodal_displacement
from forcegrow.ui.tools import DraggableLoad, SupportBrush
from forcegrow.ui.voxel_surface import VoxelSurface
from forcegrow.viz.cad_frame import reconstruct_cad_frame
from forcegrow.viz.colormap import colorbar_strip
from forcegrow.viz.principal_stress import cauchy_stress_field, stress_tubes
from forcegrow.viz.stress import solved_stress


@dataclass(frozen=True)
class PresetSpec:
    """Interactive case definition with tailored initial camera and description."""

    key: str
    title: str
    subtitle: str
    builder: Callable[[], Case]
    yaw: float
    pitch: float
    dist_factor: float
    target_y_ratio: float = 0.40
    is_bridge: bool = True


def _build_arch_interactive(scale: float = 0.60) -> Case:
    """Use the showcase clearance and a fixed penalty for interactive OC."""
    case = bridge.build_showcase(scale)
    case.continuation = False
    case.heaviside_beta = 2.0  # Allow material to grow in initially gray rib corridors.
    case.rmin = 1.55  # Include adjacent cells even on the smaller interactive grid.
    return case


def _seed_arch(optimizer: Optimizer, case: Case, results: Path) -> str:
    """Warm-start from compatible design variables, always solving the active loads anew."""
    full = bridge.build_showcase()
    full_mask, _, _ = rasterize(full)
    for folder in ("upgrade", "showcase"):
        path = results / folder / "bridge_showcase" / "final.npz"
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                rho = data["rho"]
        except (OSError, ValueError, KeyError, BadZipFile):
            continue
        if (rho.shape != full.res or np.any(rho[full_mask == VOID] != 0)
                or not np.all(np.isfinite(rho)) or np.any((rho < 0) | (rho > 1))):
            continue
        weights = zoom(rho, np.array(case.res) / full.res, order=1, mode="nearest", grid_mode=True)
        optimizer.seed_design(np.clip(0.1 + 0.9 * weights, 0, 1))
        return "全尺寸桥密度热启动"
    optimizer.seed_design(bridge.initial_arch_density(case))
    return "拱肋设计带初值"


def _build_deck_interactive() -> Case:
    case = bridge.interactive_bridge(high_res=True)
    case.name = "deck_interactive"
    nx, ny, nz = case.res
    deck_top = round(14 * 0.75)
    case.void = [
        bridge.box((0, deck_top, 0), (nx, ny, nz)),
        bridge.box((round(32 * 2 / 3), 0, 0), (round(64 * 2 / 3), round(8 * 0.75), nz)),
    ]
    case.vol_box_frac = 0.08
    return case


def _build_open_bridge_interactive() -> Case:
    case = bridge._build(2 / 3, "bridge_open_interactive", None, depth=16, vertical_scale=0.75)
    case.rmin = 1.5
    case.max_iter = 120
    case.continuation = False
    return case


def _build_cantilever_interactive() -> Case:
    case = cantilever.build(scale=0.8)
    nx, ny, _ = case.res
    case.res = (nx, ny, 8)
    case.supports = [cantilever.Support(cantilever.box((0, 0, 0), (0, ny, 8)))]
    case.loads = [cantilever.Load(cantilever.box((nx, 0, 0), (nx, 0, 8)), (0, -5, 0))]
    case.volfrac = 0.26
    case.rmin = 1.5
    case.continuation = False
    return case


def _build_bracket_interactive() -> Case:
    case = shelf_bracket.build(scale=0.9)
    case.continuation = False
    return case


PRESETS: tuple[PresetSpec, ...] = (
    PresetSpec(
        key="bridge_channel",
        title="跨河通航拱桥（主推演示）",
        subtitle="贯通车道与桥下航道 · 双侧拱肋及拱顶交叉风撑",
        builder=_build_arch_interactive,
        yaw=0.36,
        pitch=0.19,
        dist_factor=1.14,
        target_y_ratio=0.42,
        is_bridge=True,
    ),
    PresetSpec(
        key="bridge_detail",
        title="通航拱桥（高清细节）",
        subtitle="120×61×20 全尺寸网格 · 可旋转、缩放和编辑载荷",
        builder=lambda: _build_arch_interactive(1.0),
        yaw=0.43,
        pitch=0.22,
        dist_factor=1.13,
        target_y_ratio=0.42,
    ),
    PresetSpec(
        key="bridge_deck_limit",
        title="限高上承式拱桥（净空对照）",
        subtitle="桥面上方限高禁空 + 桥下通航禁区双重约束，迫使材料在桥面下方形成扁平肋拱",
        builder=_build_deck_interactive,
        yaw=0.34,
        pitch=-0.16,
        dist_factor=1.12,
        target_y_ratio=0.32,
        is_bridge=True,
    ),
    PresetSpec(
        key="bridge_open",
        title="无航道自由桥（对照基准）",
        subtitle="取消桥下通航限制，对比相同材料预算下自由生长的上下协同传力形态",
        builder=_build_open_bridge_interactive,
        yaw=0.36,
        pitch=0.19,
        dist_factor=1.14,
        target_y_ratio=0.40,
        is_bridge=True,
    ),
    PresetSpec(
        key="cantilever",
        title="三维悬臂梁（经典验证算例）",
        subtitle="左侧墙面全固定、右下端受向下集中荷载，自动生长出经典的拉压正交桁架",
        builder=_build_cantilever_interactive,
        yaw=0.28,
        pitch=0.16,
        dist_factor=1.22,
        target_y_ratio=0.48,
        is_bridge=False,
    ),
    PresetSpec(
        key="canopy",
        title="分形树状建筑雨棚（建筑仿生）",
        subtitle="屋盖平整受均布风雪荷载 · 中央柱脚锚固并保持四周地面通透，自动向上生长出树冠分叉托臂",
        builder=canopy.interactive_canopy,
        yaw=0.52,
        pitch=0.14,
        dist_factor=1.42,
        target_y_ratio=0.48,
        is_bridge=False,
    ),
    PresetSpec(
        key="torsion_tower",
        title="双螺旋受扭摩天塔（仿生晶格）",
        subtitle="塔顶施加纯扭转切向力偶 + 竖向重力 · 自动编织 ±45° 正交双螺旋斜交外骨骼（仿广州塔/海绵晶格）",
        builder=torsion_tower.interactive_tower,
        yaw=0.55,
        pitch=0.15,
        dist_factor=1.35,
        target_y_ratio=0.48,
        is_bridge=False,
    ),
    PresetSpec(
        key="shelf_bracket",
        title="墙面书架托架（工程家具件）",
        subtitle="墙板与顶板保留实心装配面、双螺栓孔固定、前端悬挑受载，生成三角斜撑肋",
        builder=_build_bracket_interactive,
        yaw=0.42,
        pitch=0.18,
        dist_factor=1.55,
        target_y_ratio=0.50,
        is_bridge=False,
    ),
)


def _load_fonts(scale: float = 1.0) -> dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Load crisp Microsoft YaHei fonts on Windows with graceful fallback."""
    s = max(1.0, min(scale, 1.35))
    candidates = [
        ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
        ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
    ]
    for reg, bold in candidates:
        if Path(reg).exists():
            bold_path = bold if Path(bold).exists() else reg
            return {
                "title": ImageFont.truetype(bold_path, round(17 * s)),
                "badge": ImageFont.truetype(bold_path, round(13 * s)),
                "body": ImageFont.truetype(reg, round(13 * s)),
                "small": ImageFont.truetype(reg, round(12 * s)),
                "tiny": ImageFont.truetype(reg, round(11 * s)),
            }
    default = ImageFont.load_default()
    return {k: default for k in ("title", "badge", "body", "small", "tiny")}


def _box_wireframe_lines(
    lo: tuple[float, float, float], hi: tuple[float, float, float], *, portal_cross: bool = False,
) -> np.ndarray:
    """Return (N, 3) float32 pairs of vertices for 12 box edges (+ optional portal X)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    c000, c100, c110, c010 = (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)
    c001, c101, c111, c011 = (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)
    segs = [
        c000, c100, c100, c110, c110, c010, c010, c000,
        c001, c101, c101, c111, c111, c011, c011, c001,
        c000, c001, c100, c101, c110, c111, c010, c011,
    ]
    if portal_cross:
        # Subtle corner ticks / cross on front & back faces to signify "forbidden clearance"
        segs.extend([c000, c110, c100, c010, c001, c111, c101, c011])
    return np.asarray(segs, dtype=np.float32)


class SceneGuides:
    """GPU line buffers for domain bounds, ground reference grid, void zones, and 3D hover ring."""

    def __init__(self, case: Case) -> None:
        nx, ny, nz = case.res
        domain = list(_box_wireframe_lines((0, 0, 0), (nx, ny, nz)))
        step_x = max(4, nx // 8)
        step_z = max(2, nz // 4)
        for gx in range(step_x, nx, step_x):
            domain.extend([(gx, 0.0, 0.0), (gx, 0.0, float(nz))])
        for gz in range(step_z, nz, step_z):
            domain.extend([(0.0, 0.0, gz), (float(nx), 0.0, gz)])
        domain_arr = np.asarray(domain, dtype=np.float32)
        self.domain_lines = ti.Vector.field(3, ti.f32, shape=max(2, len(domain_arr)))
        self.domain_count = len(domain_arr)
        self.domain_lines.from_numpy(domain_arr)

        # Extract void boxes that touch the lower half (ship channels) vs upper clearance
        centers = np.moveaxis(np.indices(case.res, dtype=np.float32) + 0.5, 0, -1).reshape(-1, 3)
        void_segs: list[np.ndarray] = []
        self.void_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], str]] = []
        for sdf_fn in case.void:
            inside = (sdf_fn(centers) < 0).reshape(case.res)
            if not np.any(inside):
                continue
            coords = np.argwhere(inside)
            lo = tuple(coords.min(axis=0).astype(float))
            hi = tuple((coords.max(axis=0) + 1).astype(float))
            if (hi[0] - lo[0]) >= nx * 0.98 and (hi[1] - lo[1]) >= ny * 0.98 and (hi[2] - lo[2]) >= nz * 0.98:
                continue  # Skip exterior shaping trim (e.g. cylindrical tower outer bound)
            is_lane = lo[1] > 0.5 and (hi[0] - lo[0]) >= nx * 0.95 and (hi[2] - lo[2]) < nz * 0.90
            if is_lane:
                continue  # Keep highway deck view uncluttered (no giant orange cage across bridge)
            is_channel = lo[1] <= 0.5 and (hi[0] - lo[0]) < nx * 0.95
            label = "通航禁空区" if is_channel else "内部/上方禁空区"
            self.void_boxes.append((lo, hi, label))
            void_segs.append(_box_wireframe_lines(lo, hi, portal_cross=is_channel))
        if void_segs:
            void_arr = np.concatenate(void_segs, axis=0)
            self.void_count = len(void_arr)
            self.void_lines = ti.Vector.field(3, ti.f32, shape=self.void_count)
            self.void_lines.from_numpy(void_arr)
        else:
            self.void_count = 0
            self.void_lines = None

        # 3D surface brush hover ring (16 circle segments + 2 crosshairs = 36 vertices)
        self.hover_lines = ti.Vector.field(3, ti.f32, shape=36)
        self.hover_active = False

        # Dynamic 3D obstacle wireframe spheres (up to 6 spheres * 3 orthogonal 16-seg rings * 2 = 576)
        self.obstacle_lines = ti.Vector.field(3, ti.f32, shape=576)
        self.obstacle_count = 0

    def update_obstacles(self, spheres: list[tuple[float, float, float, float]]) -> None:
        """Build 3-axis wireframe rings for up to 6 user-placed forbidden obstacle spheres."""
        if not spheres:
            self.obstacle_count = 0
            return
        segs: list[tuple[float, float, float]] = []
        steps = 16
        for cx, cy, cz, r in spheres[:6]:
            for i in range(steps):
                a0, a1 = 2 * pi * i / steps, 2 * pi * (i + 1) / steps
                c0, s0, c1, s1 = cos(a0) * r, sin(a0) * r, cos(a1) * r, sin(a1) * r
                segs.extend([(cx + c0, cy + s0, cz), (cx + c1, cy + s1, cz)])
                segs.extend([(cx, cy + c0, cz + s0), (cx, cy + c1, cz + s1)])
                segs.extend([(cx + c0, cy, cz + s0), (cx + c1, cy, cz + s1)])
        arr = np.zeros((576, 3), dtype=np.float32)
        n_v = min(576, len(segs))
        arr[:n_v] = np.asarray(segs[:n_v], dtype=np.float32)
        self.obstacle_lines.from_numpy(arr)
        self.obstacle_count = n_v

    def update_hover(self, hit: Hit | None, radius: float = 2.0) -> None:
        """Place a 3D ring tangent to the picked voxel face."""
        if hit is None:
            self.hover_active = False
            return
        n = np.asarray(hit.normal, dtype=float)
        if not np.any(n):
            n = np.array([0.0, 1.0, 0.0])
        n = n / np.linalg.norm(n)
        t1 = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, t1)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        center = np.asarray(hit.point, dtype=float) + 0.18 * n
        verts = np.zeros((36, 3), dtype=np.float32)
        steps = 16
        for i in range(steps):
            a0, a1 = 2 * pi * i / steps, 2 * pi * (i + 1) / steps
            verts[2 * i] = center + radius * (cos(a0) * u + sin(a0) * v)
            verts[2 * i + 1] = center + radius * (cos(a1) * u + sin(a1) * v)
        verts[32] = center - 0.65 * u
        verts[33] = center + 0.65 * u
        verts[34] = center - 0.65 * v
        verts[35] = center + 0.65 * v
        self.hover_lines.from_numpy(verts)
        self.hover_active = True


class StudioSession:
    """Interactive topology optimization state supporting arbitrary Case presets."""

    def __init__(self, spec: PresetSpec) -> None:
        self.spec = spec
        self.case = spec.builder()
        self.optimizer = Optimizer.from_case(self.case)
        self.grid = self.optimizer.grid
        self.seed_description = ''
        if spec.key in ('bridge_channel', 'bridge_detail'):
            results = Path(__file__).resolve().parents[2] / 'results'
            self.seed_description = _seed_arch(self.optimizer, self.case, results)
        self.initial_mask = self.grid.mask.to_numpy().copy()
        self.obstacles: list[tuple[float, float, float, float]] = []
        self.design_mask = self.initial_mask == DESIGN
        self.design_cells = int(self.design_mask.sum())
        self.total_cells = int(self.design_mask.size)
        self.initial_density = self.grid.rho.to_numpy()
        self.initial_free = self.grid.free.to_numpy()
        self.brush = SupportBrush(self.grid)
        self.load = DraggableLoad(self.grid)
        self.pcg = self.optimizer.pcg
        if spec.key in ('bridge_channel', 'bridge_detail'):
            self.pcg.multigrid = GeometricMultigrid(self.grid)
        self.gmg = self.pcg.multigrid
        self.epoch = 0
        self.principal_snapshot = None
        self.solve_error = ''
        self.pcg.emin, self.pcg.tol, self.pcg.max_iter = 1e-4, 1e-3, 6000
        self.paused = False
        self.dirty = True
        self.start_needed = True
        self.elapsed_fem = 0.0
        self.radius = float(self.case.rmin)
        self.budget_pct = round(100.0 * self.optimizer.target_volume / self.total_cells, 1)
        self.filters = {self.radius: (self.optimizer.density_filter, self.optimizer.oc)}
        self.stress_frame: tuple[np.ndarray, np.ndarray, float] | None = None
        self.last_u: np.ndarray | None = None
        self.disp_ref_scale: float | None = None
        self.compliance_trace: list[float] = []
        self.event_markers: list[tuple[int, str]] = []
        self.mc = MarchingCubes(self.case.res)
        self.voxels: VoxelSurface | None = None
        self.voxel_count = 0
        self.guides = SceneGuides(self.case)
        nx, ny, nz = self.case.res
        self.orbit = OrbitCamera(
            (nx / 2, ny * spec.target_y_ratio, nz / 2),
            max(nx, ny, nz) * spec.dist_factor,
            yaw=spec.yaw,
            pitch=spec.pitch,
        )

    def reset(self) -> None:
        """Restore initial uniform density, supports, obstacles, and load."""
        self.obstacles.clear()
        self.grid.mask.from_numpy(self.initial_mask)
        self.design_mask = self.initial_mask == DESIGN
        self.design_cells = int(self.design_mask.sum())
        self.optimizer.target_volume = min(
            (self.budget_pct / 100.0) * self.total_cells, 0.90 * max(1, self.design_cells),
        )
        self.guides.update_obstacles([])
        self.grid.rho.from_numpy(self.initial_density)
        self.optimizer.density_filter.apply()
        self.grid.u.fill(0)
        self.grid.free.from_numpy(self.initial_free)
        self.brush.count = self.brush.refresh()
        self.brush.stable = True
        self.load.reset()
        self.optimizer.history.clear()
        self.compliance_trace.clear()
        self.event_markers.clear()
        self.stress_frame = None
        self.principal_snapshot = None
        self.epoch += 1
        self.last_u = None
        self.disp_ref_scale = None
        self.dirty = True
        self.paused = False

    def _sync_obstacle_mask(self, heal_spheres: list[tuple[float, float, float, float]] | None = None) -> None:
        """Carve VOID obstacle spheres and seed a localized healing halo for rapid organic bypass."""
        mask = self.initial_mask.copy()
        rho = self.grid.rho.to_numpy()
        if self.obstacles:
            pts = np.indices(self.case.res, dtype=np.float32) + 0.5
            for cx, cy, cz, r in self.obstacles:
                d2 = (pts[0] - cx) ** 2 + (pts[1] - cy) ** 2 + (pts[2] - cz) ** 2
                carved = (self.initial_mask == DESIGN) & (d2 <= r * r)
                mask[carved] = VOID
                rho[carved] = 0.0
            if heal_spheres:
                for cx, cy, cz, r in heal_spheres:
                    d2 = (pts[0] - cx) ** 2 + (pts[1] - cy) ** 2 + (pts[2] - cz) ** 2
                    halo = (mask == DESIGN) & (d2 > r * r) & (d2 <= (1.95 * r) ** 2)
                    rho[halo] = np.maximum(rho[halo], 0.36)
        self.grid.mask.from_numpy(mask)
        self.grid.rho.from_numpy(rho)
        self.optimizer.density_filter.apply()
        self.design_mask = mask == DESIGN
        self.design_cells = int(self.design_mask.sum())
        self.optimizer.target_volume = min(
            (self.budget_pct / 100.0) * self.total_cells, 0.88 * max(1, self.design_cells),
        )
        self.guides.update_obstacles(self.obstacles)

    def place_obstacle(
        self, point: np.ndarray, *, erase: bool = False, drag_move: bool = False,
    ) -> bool:
        """Add, move, or erase a 3D forbidden obstacle sphere on the live structure."""
        px, py, pz = (float(point[0]), float(point[1]), float(point[2]))
        r_obs = max(3.2, 0.072 * max(self.case.res))
        if erase:
            if not self.obstacles:
                return False
            kept = [
                s for s in self.obstacles
                if (s[0] - px) ** 2 + (s[1] - py) ** 2 + (s[2] - pz) ** 2 > (s[3] * 1.35) ** 2
            ]
            if len(kept) == len(self.obstacles):
                return False
            self.obstacles = kept
            self._sync_obstacle_mask()
            self.invalidate("移除避障球")
            return True

        sphere = (px, py, pz, r_obs)
        if drag_move and self.obstacles:
            self.obstacles[-1] = sphere
        else:
            # Replace if clicking inside an existing sphere, else append (cap at 6)
            replaced = False
            for idx, (ox, oy, oz, orad) in enumerate(self.obstacles):
                if (ox - px) ** 2 + (oy - py) ** 2 + (oz - pz) ** 2 <= (0.85 * orad) ** 2:
                    self.obstacles[idx] = sphere
                    replaced = True
                    break
            if not replaced:
                if len(self.obstacles) >= 6:
                    self.obstacles.pop(0)
                self.obstacles.append(sphere)
        self._sync_obstacle_mask([sphere])
        self.invalidate("放置避障球")
        return True

    def clear_obstacles(self) -> bool:
        """Remove all interactive obstacle spheres and reopen design domain."""
        if not self.obstacles:
            return False
        self.obstacles.clear()
        self._sync_obstacle_mask()
        self.invalidate("清除避障球")
        return True

    def demo_obstacle_punch(self) -> str:
        """Place obstacle sphere(s) directly through a primary load-bearing strut for instant bypass."""
        nx, ny, nz = self.case.res
        r_obs = max(3.5, 0.076 * max(self.case.res))
        rho_p = self.grid.rho_phys.to_numpy()
        # Look for an active load-bearing arch/strut away from passive deck/walls
        cand_mask = (self.initial_mask == DESIGN) & (rho_p >= 0.52)
        ix, iy, iz = np.indices(self.case.res)
        cand_mask &= (ix >= int(0.20 * nx)) & (ix <= int(0.46 * nx))
        if self.spec.is_bridge and self.spec.key != "bridge_deck_limit":
            cand_mask &= (iy >= int(0.50 * ny)) & (iy <= int(0.86 * ny))
        else:
            cand_mask &= (iy >= int(0.20 * ny)) & (iy <= int(0.78 * ny))
        spheres: list[tuple[float, float, float, float]] = []
        if np.any(cand_mask):
            masked_rho = np.where(cand_mask, rho_p, -1.0)
            bx, by, bz = np.unravel_index(int(np.argmax(masked_rho)), self.case.res)
            spheres.append((bx + 0.5, by + 0.5, bz + 0.5, r_obs))
            if self.spec.is_bridge and abs((bz + 0.5) - 0.5 * nz) > 2.2:
                spheres.append((bx + 0.5, by + 0.5, nz - (bz + 0.5), r_obs))
        else:
            if self.spec.is_bridge:
                cy = ny * (0.28 if self.spec.key == "bridge_deck_limit" else 0.52)
                spheres.append((nx * 0.28, cy, nz * 0.22, r_obs))
                spheres.append((nx * 0.28, cy, nz * 0.78, r_obs))
            else:
                spheres.append((nx * 0.42, ny * 0.48, nz * 0.50, r_obs))
        self.obstacles = spheres[:6]
        self._sync_obstacle_mask(self.obstacles)
        self.paused = False
        self.invalidate("穿洞避障")
        return f"已在主传力路径打入 {len(self.obstacles)} 个紫色避障禁区，结构正在自动分叉绕行！"

    def mark_event(self, label: str) -> None:
        step = len(self.compliance_trace)
        if not self.event_markers or self.event_markers[-1][0] != step:
            self.event_markers.append((step, label))

    def invalidate(self, event_label: str | None = None) -> None:
        self.stress_frame = None
        self.principal_snapshot = None
        self.epoch += 1
        self.disp_ref_scale = None
        self.dirty = True
        if event_label:
            self.mark_event(event_label)

    def apply_design_params(self, budget_pct: float, radius: float, emin: float) -> None:
        """Update material budget (% of total box), filter radius, and Emin."""
        max_pct = 95.0 * self.design_cells / max(1, self.total_cells)
        budget_pct = float(np.clip(budget_pct, 3.0, max(5.0, max_pct)))
        if (abs(budget_pct - self.budget_pct) > 0.05) or (radius != self.radius):
            if radius not in self.filters:
                filt = DensityFilter(self.grid, radius)
                self.filters[radius] = (filt, OCUpdater(filt))
            self.optimizer.density_filter, self.optimizer.oc = self.filters[radius]
            self.optimizer.target_volume = (budget_pct / 100.0) * self.total_cells
            self.initial_density[self.design_mask] = self.optimizer.target_volume / self.design_cells
            self.grid.rho.from_numpy(self.initial_density)
            self.optimizer.density_filter.apply()
            self.grid.u.fill(0)
            self.optimizer.history.clear()
            self.compliance_trace.clear()
            self.event_markers.clear()
            self.budget_pct = budget_pct
            self.radius = radius
        self.pcg.emin = emin
        self.invalidate()

    def quick_load_preset(self, mode: str) -> bool:
        """Apply one-click load placement on bridge/cantilever for smooth stage demos."""
        nx, ny, nz = self.case.res
        if mode == "distributed":
            self.load.reset()
            self.invalidate("均布荷载")
            return True
        mixed = self.spec.key in ("bridge_channel", "bridge_detail") and mode in ("left", "right")
        ratios = {"center": 0.50, "right": 0.65 if mixed else 0.76, "left": 0.35 if mixed else 0.24}
        rx = ratios.get(mode, 0.50)
        origin = np.array([nx * rx, ny + 4.0, nz * 0.5], dtype=float)
        direction = np.array([0.0, -1.0, 0.0], dtype=float)
        hit = pick(self.grid.rho_phys, self.grid.mask, origin, direction)
        if hit is None:
            return False
        share = 0.75 if mixed else 0.0
        if self.load.move(hit.point, hit.normal, background_share=share):
            names = {"center": "跨中集中力", "right": "右侧偏载", "left": "左侧偏载"}
            self.invalidate(names.get(mode, "移动荷载"))
            return True
        return (not self.load.distributed and self.load.background_share == share
                and np.allclose(self.load.center, hit.point, atol=1e-5, rtol=0))

    def advance(self, budget_sec: float = 0.022) -> bool:
        """Advance PCG within frame budget; return True when an OC update completes."""
        if self.paused or not self.brush.stable:
            return False
        t0 = perf_counter()
        if self.dirty:
            self.optimizer.move = 0.2
            self.start_needed = True
            self.dirty = False
        if self.start_needed:
            self.solve_error = ''
            self.pcg.start()
            self.elapsed_fem = 0.0
            self.start_needed = False
        while not self.pcg.converged and self.pcg.iterations < self.pcg.max_iter:
            if perf_counter() - t0 >= budget_sec:
                self.elapsed_fem += perf_counter() - t0
                return False
            self.pcg.iterate(2 if self.pcg.multigrid is not None else 10)
        self.elapsed_fem += perf_counter() - t0
        if not self.pcg.converged:
            self.paused = True
            self.start_needed = True
            self.solve_error = f"平衡未收敛，残差 {self.pcg.relative_residual:.2e}，已暂停"
            return False
        density = self.grid.rho_phys.to_numpy()
        u_now = self.grid.u.to_numpy()
        low = self.pcg.displacement_correction
        correction = low.to_numpy() if low is not None else None
        self.principal_snapshot = (density, u_now, correction, self.pcg.emin, self.pcg.penal)
        if correction is not None:
            u_now = u_now + correction
        self.last_u = u_now.astype(np.float32, copy=False)
        if self.disp_ref_scale is None:
            peak_u = float(np.linalg.norm(self.last_u, axis=-1).max())
            if peak_u > 1e-8:
                self.disp_ref_scale = 0.085 * max(self.case.res) / peak_u
        vm, p95 = solved_stress(self.optimizer, density, region=self.design_mask)
        self.stress_frame = (density, vm, p95)
        stats = self.optimizer.finish_update(self.elapsed_fem)
        self.compliance_trace.append(stats.c)
        self.start_needed = True
        return True


class ForceGrowStudio:
    """Full-Chinese dual-mode interactive presentation studio for ForceGrow."""

    VP_W, VP_H = 920, 680

    def __init__(self, root: tk.Tk, *, demo_capture: Path | None = None) -> None:
        self.root = root
        self.demo_capture = demo_capture
        self.fonts = _load_fonts()
        self._colorbar_cache: dict[str, Image.Image] = {}

        # Offscreen Vulkan 3D renderer
        self.vk_win = ti.ui.Window(
            "ForceGrow Offscreen Renderer",
            (self.VP_W, self.VP_H),
            vsync=False,
            show_window=False,
        )
        self.vk_canvas = self.vk_win.get_canvas()
        self.vk_scene = self.vk_win.get_scene()
        self.vk_camera = ti.ui.Camera()
        self.mesh_display = SurfaceDisplay()
        self.member_display = SurfaceDisplay()
        self.cad_edge_lines: ti.Vector.field | None = None
        self.cad_edge_cap = 0
        self.cad_edge_count = 0
        self._last_cad_token: tuple | None = None
        self.stress_display = SurfaceDisplay()
        self.vein_displays = (SurfaceDisplay(), SurfaceDisplay())
        self.vein_worker = ThreadPoolExecutor(max_workers=1)
        self.vein_future = self.vein_job = self.vein_shown = None

        # Session cache & active state
        self.sessions: dict[str, StudioSession] = {}
        self.session: StudioSession = self._get_session(PRESETS[0])
        self.tool_mode = "load"  # "orbit" | "support" | "load" | "obstacle"
        self.view_mode = "smooth"  # Default to original organic smooth view!
        self._base_view_mode = "smooth"
        self.cmap_name = "turbo"
        self.light_theme = True
        self.smooth_live = True
        self.show_void = True
        self.show_domain = True
        self.deform_view = False
        self.slice_view = False
        self.hover_hit: Hit | None = None
        self.hover_erase = False
        self.geometry_dirty = True
        self.scene_dirty = True
        self._last_stress_token = None
        self._drag_btn: int | None = None
        self._prev_mouse: tuple[int, int] | None = None
        self._fps_ema = 30.0
        self._oc_times: list[float] = []
        self._last_tick = perf_counter()
        self._active_tab = "live"
        self._demo_step = 0
        self._last_composited: Image.Image | None = None

        # Replay tab state
        self.replay_frames: list[bytes] = []
        self.replay_timeline: np.ndarray = np.zeros(0, dtype=int)
        self.replay_index = -1
        self.replay_playing = False
        self.replay_loop = tk.BooleanVar(root, True)
        self.replay_stress = tk.BooleanVar(root, False)
        self.replay_speed = tk.DoubleVar(root, 1.0)
        self.replay_started: float | None = None
        self.replay_after_id: str | None = None

        self._setup_styles()
        self._build_ui()
        self._sync_controls_from_session()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._loop_id = self.root.after(15, self._tick)

    def _get_session(self, spec: PresetSpec) -> StudioSession:
        if spec.key not in self.sessions:
            self.sessions[spec.key] = StudioSession(spec)
        return self.sessions[spec.key]

    def _setup_styles(self) -> None:
        self.root.title("ForceGrow · 三维结构拓扑生长实时交互演示系统")
        self.root.configure(bg="#EEF1F5")
        self.dpi_scale = max(1.0, float(self.root.winfo_fpixels("1i")) / 96.0)
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        win_w = min(sw - 40, max(1360, int(sw * 0.90)))
        win_h = min(sh - 70, max(820, int(sh * 0.87)))
        pos_x = max(10, (sw - win_w) // 2)
        pos_y = max(10, (sh - win_h - 30) // 2)
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(1180, 720)
        # Compute viewport buffer size matched to available left pane at current DPI
        self.sidebar_px = int(round(382 * self.dpi_scale))
        self.VP_W = max(760, min(1580, win_w - self.sidebar_px - int(44 * self.dpi_scale)))
        self.VP_H = max(540, min(1040, win_h - int(142 * self.dpi_scale)))
        # Recreate offscreen Vulkan renderer if dimensions changed from initial default
        if (self.VP_W, self.VP_H) != (920, 680):
            self.vk_win.destroy()
            self.vk_win = ti.ui.Window(
                "ForceGrow Offscreen Renderer",
                (self.VP_W, self.VP_H),
                vsync=False,
                show_window=False,
            )
            self.vk_canvas = self.vk_win.get_canvas()
            self.vk_scene = self.vk_win.get_scene()
            self.fonts = _load_fonts(self.dpi_scale)
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Studio.TFrame", background="#EEF1F5")
        style.configure("Card.TFrame", background="#FFFFFF", relief="flat")
        style.configure("Header.TFrame", background="#152232")
        style.configure(
            "CardTitle.TLabel",
            background="#FFFFFF",
            foreground="#152232",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        style.configure(
            "Body.TLabel",
            background="#FFFFFF",
            foreground="#3D4F60",
            font=("Microsoft YaHei UI", 9),
        )
        style.configure(
            "Muted.TLabel",
            background="#FFFFFF",
            foreground="#6D7F91",
            font=("Microsoft YaHei UI", 8),
        )
        style.configure(
            "Action.TButton",
            font=("Microsoft YaHei UI", 9, "bold"),
            padding=(8, 5),
            background="#E6EDF5",
            foreground="#182B3C",
        )
        style.map(
            "Action.TButton",
            background=[("active", "#D0DFEE")],
        )
        style.configure(
            "Primary.TButton",
            font=("Microsoft YaHei UI", 9, "bold"),
            padding=(10, 6),
            background="#0F766E",
            foreground="#FFFFFF",
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#0D9488")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure(
            "Warn.TButton",
            font=("Microsoft YaHei UI", 9, "bold"),
            padding=(10, 6),
            background="#D97706",
            foreground="#FFFFFF",
        )
        style.map(
            "Warn.TButton",
            background=[("active", "#B45309")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure(
            "Studio.TCheckbutton",
            background="#FFFFFF",
            foreground="#2C3E50",
            font=("Microsoft YaHei UI", 9),
        )
        style.configure(
            "Studio.TCombobox",
            font=("Microsoft YaHei UI", 9),
            padding=4,
        )

    def _build_ui(self) -> None:
        # Top Navigation Banner
        header = tk.Frame(self.root, bg="#152232", height=54)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        brand = tk.Frame(header, bg="#152232")
        brand.pack(side="left", padx=18)
        tk.Label(
            brand,
            text="ForceGrow 力生",
            fg="#F8FAFC",
            bg="#152232",
            font=("Microsoft YaHei UI", 14, "bold"),
        ).pack(side="left")
        tk.Label(
            brand,
            text="  |  基于 GPU 无矩阵有限元的三维结构实时拓扑生长系统",
            fg="#94A3B8",
            bg="#152232",
            font=("Microsoft YaHei UI", 10),
        ).pack(side="left", pady=(2, 0))

        tab_bar = tk.Frame(header, bg="#152232")
        tab_bar.pack(side="right", padx=18)
        self.btn_tab_live = tk.Button(
            tab_bar,
            text="⚡ 实时拓扑生长工作台",
            font=("Microsoft YaHei UI", 10, "bold"),
            bd=0,
            padx=14,
            pady=6,
            cursor="hand2",
            command=lambda: self.switch_tab("live"),
        )
        self.btn_tab_live.pack(side="left", padx=(0, 8))
        self.btn_tab_replay = tk.Button(
            tab_bar,
            text="📊 双方案演进对比回放室",
            font=("Microsoft YaHei UI", 10, "bold"),
            bd=0,
            padx=14,
            pady=6,
            cursor="hand2",
            command=lambda: self.switch_tab("replay"),
        )
        self.btn_tab_replay.pack(side="left")

        # Main Content Container
        self.body = tk.Frame(self.root, bg="#EEF1F5")
        self.body.pack(fill="both", expand=True, padx=12, pady=10)

        self._build_live_tab()
        self._build_replay_tab()
        self._refresh_tab_buttons()

    def _card(self, parent: tk.Widget, title: str) -> tk.Frame:
        outer = tk.Frame(
            parent, bg="#FFFFFF", highlightbackground="#D8E1EB", highlightthickness=1, padx=11, pady=8,
        )
        outer.pack(fill="x", pady=(0, 8))
        tk.Label(
            outer, text=title, bg="#FFFFFF", fg="#152232", font=("Microsoft YaHei UI", 10, "bold"), anchor="w",
        ).pack(fill="x", pady=(0, 5))
        return outer

    def _build_live_tab(self) -> None:
        self.live_frame = tk.Frame(self.body, bg="#EEF1F5")
        self.live_frame.pack(fill="both", expand=True)

        # Pack Right Control Sidebar FIRST so Tkinter always reserves its full width at any DPI
        inner_w = self.sidebar_px - round(20 * self.dpi_scale)
        right_wrap = tk.Frame(self.live_frame, bg="#EEF1F5", width=self.sidebar_px)
        right_wrap.pack(side="right", fill="y", padx=(8, 0))
        right_wrap.pack_propagate(False)

        sidebar_canvas = tk.Canvas(
            right_wrap, bg="#EEF1F5", bd=0, highlightthickness=0, width=inner_w + 2,
        )
        scrollbar = ttk.Scrollbar(right_wrap, orient="vertical", command=sidebar_canvas.yview)
        self.sidebar = tk.Frame(sidebar_canvas, bg="#EEF1F5")
        self.sidebar.bind(
            "<Configure>",
            lambda e: sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all")),
        )
        self._sidebar_win = sidebar_canvas.create_window((0, 0), window=self.sidebar, anchor="nw", width=inner_w)
        sidebar_canvas.configure(yscrollcommand=scrollbar.set)
        sidebar_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        sidebar_canvas.bind(
            "<Enter>",
            lambda _: sidebar_canvas.bind_all(
                "<MouseWheel>",
                lambda ev: sidebar_canvas.yview_scroll(int(-1 * (ev.delta / 120)), "units"),
            ),
        )
        sidebar_canvas.bind("<Leave>", lambda _: sidebar_canvas.unbind_all("<MouseWheel>"))

        # Left column: 3D Viewport + Bottom quick help bar
        left_col = tk.Frame(self.live_frame, bg="#EEF1F5")
        left_col.pack(side="left", fill="both", expand=True)

        vp_card = tk.Frame(
            left_col, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1, padx=6, pady=6,
        )
        vp_card.pack(fill="both", expand=True)

        # Quick Camera & Demo Preset Strip above Viewport (minimal & uncluttered)
        top_strip = tk.Frame(vp_card, bg="#FFFFFF")
        top_strip.pack(fill="x", pady=(0, 5))
        tk.Label(
            top_strip, text="视角：", bg="#FFFFFF", fg="#475569", font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left")
        for label, pose in (
            ("默认俯瞰", (0.36, 0.19)),
            ("正视图", (0.0, 0.04)),
            ("仰视拱底", (0.34, -0.20)),
        ):
            tk.Button(
                top_strip,
                text=label,
                font=("Microsoft YaHei UI", 8),
                bg="#F1F5F9",
                fg="#1E293B",
                activebackground="#E2E8F0",
                relief="flat",
                padx=8,
                pady=2,
                cursor="hand2",
                command=lambda y=pose[0], p=pose[1]: self._set_camera_pose(y, p),
            ).pack(side="left", padx=2)
        tk.Button(
            top_strip,
            text="复位",
            font=("Microsoft YaHei UI", 8),
            bg="#F1F5F9",
            fg="#1E293B",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            command=self._reset_camera,
        ).pack(side="left", padx=2)

        # Quick Load Presets on right of top_strip
        self.quick_load_bar = tk.Frame(top_strip, bg="#FFFFFF")
        self.quick_load_bar.pack(side="right")
        tk.Label(
            self.quick_load_bar,
            text="快捷工况：",
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="left")
        for label, mode in (
            ("均布荷载", "distributed"),
            ("右侧偏载", "right"),
            ("跨中集中", "center"),
        ):
            tk.Button(
                self.quick_load_bar,
                text=label,
                font=("Microsoft YaHei UI", 8, "bold"),
                bg="#ECFDF5",
                fg="#0F766E",
                activebackground="#D1FAE5",
                relief="flat",
                padx=8,
                pady=2,
                cursor="hand2",
                command=lambda m=mode: self._trigger_quick_load(m),
            ).pack(side="left", padx=2)

        self.vp_holder = tk.Frame(vp_card, bg="#F4F2EC")
        self.vp_holder.pack(fill="both", expand=True)
        self.vp_label = tk.Label(self.vp_holder, bg="#F4F2EC", bd=0, cursor="crosshair")
        self.vp_label.place(relx=0.5, rely=0.5, anchor="center")

        # Mouse & Keyboard bindings on 3D viewport
        self.vp_label.bind("<Motion>", self._on_vp_motion)
        self.vp_label.bind("<Leave>", self._on_vp_leave)
        self.vp_label.bind("<ButtonPress-1>", self._on_lmb_down)
        self.vp_label.bind("<B1-Motion>", self._on_lmb_drag)
        self.vp_label.bind("<ButtonRelease-1>", self._on_btn_up)
        self.vp_label.bind("<ButtonPress-3>", self._on_rmb_down)
        self.vp_label.bind("<B3-Motion>", self._on_rmb_drag)
        self.vp_label.bind("<ButtonRelease-3>", self._on_btn_up)
        self.vp_label.bind("<ButtonPress-2>", self._on_mmb_down)
        self.vp_label.bind("<B2-Motion>", self._on_mmb_drag)
        self.vp_label.bind("<ButtonRelease-2>", self._on_btn_up)
        self.vp_label.bind("<MouseWheel>", self._on_wheel)
        self.root.bind("<KeyPress-f>", lambda e: self._reset_camera())
        self.root.bind("<KeyPress-F>", lambda e: self._reset_camera())
        self.root.bind("<space>", self._on_space_key)

        # Bottom Status & Plain-Language Explanation Bar
        status_card = tk.Frame(
            left_col, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1, padx=10, pady=5,
        )
        status_card.pack(fill="x", pady=(6, 0))
        self.lbl_case_desc = tk.Label(
            status_card,
            text="",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        )
        self.lbl_case_desc.pack(side="left", fill="x", expand=True)
        self.lbl_notice = tk.Label(
            status_card,
            text="就绪 · 右键旋转 / 滚轮缩放 / 空格暂停",
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Microsoft YaHei UI", 8, "bold"),
            anchor="e",
        )
        self.lbl_notice.pack(side="right")

        # --- Card 1: 案例选择与收敛状态（精简合一） ---
        c1 = self._card(self.sidebar, "① 结构案例与生长状态")
        self.preset_var = tk.StringVar(self.root, PRESETS[0].title)
        self.combo_preset = ttk.Combobox(
            c1,
            textvariable=self.preset_var,
            values=[p.title for p in PRESETS],
            state="readonly",
            style="Studio.TCombobox",
        )
        self.combo_preset.pack(fill="x", pady=(0, 6))
        self.combo_preset.bind("<<ComboboxSelected>>", self._on_preset_selected)

        ctrl_row = tk.Frame(c1, bg="#FFFFFF")
        ctrl_row.pack(fill="x", pady=(0, 8))
        self.btn_pause = ttk.Button(
            ctrl_row, text="⏸ 暂停生长", style="Primary.TButton", command=self._toggle_pause,
        )
        self.btn_pause.pack(side="left", fill="x", expand=True, padx=(0, 5))
        ttk.Button(
            ctrl_row, text="↺ 重置", style="Action.TButton", command=self._reset_session,
        ).pack(side="left", fill="x", expand=True)

        grid_kpi = tk.Frame(c1, bg="#FFFFFF")
        grid_kpi.pack(fill="x", pady=(0, 6))
        for col in range(2):
            grid_kpi.columnconfigure(col, weight=1, uniform="kpi")

        self.kpi_iter = self._make_kpi_tile(grid_kpi, 0, 0, "迭代步数", "0 步", "实时求解中")
        self.kpi_comp = self._make_kpi_tile(grid_kpi, 0, 1, "结构柔度 C", "—", "越小越刚硬")
        # Hidden compatibility labels so internal KPI updates stay clean without cluttering UI
        _hidden_kpi = tk.Frame(c1)
        self.kpi_vol = (tk.Label(_hidden_kpi), tk.Label(_hidden_kpi))
        self.kpi_perf = (tk.Label(_hidden_kpi), tk.Label(_hidden_kpi))

        self.chart_canvas = tk.Canvas(
            c1, width=376, height=88, bg="#F8FAFC", bd=0, highlightbackground="#E2E8F0", highlightthickness=1,
        )
        self.chart_canvas.pack(fill="x")

        # --- Card 2: 鼠标交互编辑 ---
        c3 = self._card(self.sidebar, "② 鼠标交互编辑")
        mode_row = tk.Frame(c3, bg="#FFFFFF")
        mode_row.pack(fill="x", pady=(0, 5))
        self.tool_buttons: dict[str, tk.Button] = {}
        for key, text in (
            ("load", "⬇ 移外力"),
            ("obstacle", "🟣 放避障"),
            ("support", "⚓ 涂支座"),
            ("orbit", "👁 转视角"),
        ):
            btn = tk.Button(
                mode_row,
                text=text,
                font=("Microsoft YaHei UI", 9, "bold"),
                relief="flat",
                padx=4,
                pady=5,
                cursor="hand2",
                command=lambda k=key: self._set_tool_mode(k),
            )
            btn.pack(side="left", fill="x", expand=True, padx=2)
            self.tool_buttons[key] = btn

        self.lbl_tool_tip = tk.Label(
            c3,
            text="",
            bg="#F8FAFC",
            fg="#475569",
            font=("Microsoft YaHei UI", 8),
            anchor="w",
            justify="left",
            padx=8,
            pady=4,
            wraplength=365,
        )
        self.lbl_tool_tip.pack(fill="x", pady=(0, 6))

        obs_bar = tk.Frame(c3, bg="#FFFFFF")
        obs_bar.pack(fill="x", pady=(0, 6))
        tk.Button(
            obs_bar,
            text="🎯 一键穿洞避障演示",
            font=("Microsoft YaHei UI", 8, "bold"),
            bg="#F3E8FF",
            fg="#6B21A8",
            activebackground="#E9D5FF",
            activeforeground="#581C87",
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
            command=self._trigger_demo_obstacle,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(
            obs_bar,
            text="✕ 清除避障",
            font=("Microsoft YaHei UI", 8),
            bg="#F1F5F9",
            fg="#475569",
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
            command=self._clear_obstacles,
        ).pack(side="left")

        load_cfg = tk.Frame(c3, bg="#FFFFFF")
        load_cfg.pack(fill="x")
        mag_top = tk.Frame(load_cfg, bg="#FFFFFF")
        mag_top.pack(fill="x")
        self.lbl_mag_caption = tk.Label(
            mag_top, text="外力大小：", bg="#FFFFFF", fg="#334155", font=("Microsoft YaHei UI", 8),
        )
        self.lbl_mag_caption.pack(side="left")
        self.lbl_mag_val = tk.Label(
            mag_top, text="1.00", bg="#FFFFFF", fg="#0F766E", font=("Microsoft YaHei UI", 8, "bold"),
        )
        self.lbl_mag_val.pack(side="right")
        self.mag_var = tk.DoubleVar(self.root, 1.0)
        self.scale_mag = ttk.Scale(
            load_cfg, from_=0.2, to=3.0, orient="horizontal", variable=self.mag_var, command=self._on_mag_changed,
        )
        self.scale_mag.pack(fill="x", pady=(2, 0))
        self.dir_buttons: dict[str, tk.Button] = {}

        # --- Card 3: 视图显示与导出（清爽三合一） ---
        c4 = self._card(self.sidebar, "③ 显示模式与模型导出")
        vmode_row = tk.Frame(c4, bg="#FFFFFF")
        vmode_row.pack(fill="x", pady=(0, 6))
        self.view_buttons: dict[str, tk.Button] = {}
        for column in range(2):
            vmode_row.columnconfigure(column, weight=1, uniform="view_mode")
        for index, (vkey, vtext) in enumerate((
            ("smooth", "🎨 光顺曲面"),
            ("stress", "🔥 应力云图"),
            ("principal", "🧬 主应力脉络"),
            ("voxel", "🧊 离散体素"),
        )):
            vb = tk.Button(
                vmode_row,
                text=vtext,
                font=("Microsoft YaHei UI", 9, "bold"),
                relief="flat",
                padx=6,
                pady=5,
                cursor="hand2",
                command=lambda k=vkey: self._set_view_mode(k),
            )
            vb.grid(row=index // 2, column=index % 2, sticky="ew", padx=2, pady=2)
            self.view_buttons[vkey] = vb

        # Dedicated one-click toggle switch for Regularized Engineering Members!
        self.btn_regular_switch = tk.Button(
            c4,
            text="◯  规整杆件重构视图：关（点击开启）",
            font=("Microsoft YaHei UI", 9, "bold"),
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            relief="flat",
            padx=8,
            pady=6,
            cursor="hand2",
            command=self._toggle_regular_switch,
        )
        self.btn_regular_switch.pack(fill="x", padx=2, pady=(2, 8))

        chk_grid = tk.Frame(c4, bg="#FFFFFF")
        chk_grid.pack(fill="x", pady=(0, 8))
        self.var_void = tk.BooleanVar(self.root, True)
        self.var_domain = tk.BooleanVar(self.root, True)
        self.var_light = tk.BooleanVar(self.root, True)
        self.var_smooth = tk.BooleanVar(self.root, True)
        self.var_deform = tk.BooleanVar(self.root, False)
        self.var_slice = tk.BooleanVar(self.root, False)
        self.var_gmg = tk.BooleanVar(self.root, self.session.pcg.multigrid is not None)
        ttk.Checkbutton(
            chk_grid, text="显示禁空区框", variable=self.var_void, style="Studio.TCheckbutton",
            command=self._on_display_toggle,
        ).pack(side="left", padx=(2, 14))
        ttk.Checkbutton(
            chk_grid, text="夸张显示受力变形", variable=self.var_deform, style="Studio.TCheckbutton",
            command=self._on_smooth_toggle,
        ).pack(side="left")

        # Compact single-row Material Budget slider + Apply button
        bud_row = tk.Frame(c4, bg="#FFFFFF")
        bud_row.pack(fill="x", pady=(0, 10))
        tk.Label(
            bud_row, text="材料占比", bg="#FFFFFF", fg="#334155", font=("Microsoft YaHei UI", 8),
        ).pack(side="left")
        self.lbl_budget = tk.Label(
            bud_row, text="6%", width=4, bg="#FFFFFF", fg="#0F766E", font=("Microsoft YaHei UI", 8, "bold"),
        )
        self.lbl_budget.pack(side="left", padx=(2, 4))
        self.budget_var = tk.IntVar(self.root, 6)
        self.radius_var = tk.DoubleVar(self.root, 1.5)
        ttk.Button(
            bud_row, text="应用", style="Action.TButton", width=5, command=self._apply_design,
        ).pack(side="right", padx=(6, 0))
        ttk.Scale(
            bud_row, from_=5, to=25, orient="horizontal", variable=self.budget_var,
            command=lambda v: self.lbl_budget.configure(text=f"{int(round(float(v)))}%"),
        ).pack(side="left", fill="x", expand=True)

        exp_row = tk.Frame(c4, bg="#FFFFFF")
        exp_row.pack(fill="x")
        ttk.Button(
            exp_row, text="📸 保存截图", style="Primary.TButton", command=self._save_screenshot,
        ).pack(side="left", fill="x", expand=True, padx=(0, 5))
        ttk.Button(
            exp_row, text="💾 导出模型 (.OBJ)", style="Action.TButton", command=self._export_obj,
        ).pack(side="left", fill="x", expand=True)

    def _make_kpi_tile(
        self, parent: tk.Frame, row: int, col: int, title: str, value: str, sub: str,
    ) -> tuple[tk.Label, tk.Label]:
        box = tk.Frame(
            parent, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1, padx=8, pady=5,
        )
        box.grid(row=row, column=col, sticky="nsew", padx=2, pady=2)
        tk.Label(
            box, text=title, bg="#F8FAFC", fg="#64748B", font=("Microsoft YaHei UI", 8), anchor="w",
        ).pack(fill="x")
        val_lbl = tk.Label(
            box, text=value, bg="#F8FAFC", fg="#0F172A", font=("Microsoft YaHei UI", 12, "bold"), anchor="w",
        )
        val_lbl.pack(fill="x")
        sub_lbl = tk.Label(
            box, text=sub, bg="#F8FAFC", fg="#0F766E", font=("Microsoft YaHei UI", 7), anchor="w",
        )
        sub_lbl.pack(fill="x")
        return val_lbl, sub_lbl

    def _build_replay_tab(self) -> None:
        self.replay_frame = tk.Frame(self.body, bg="#EEF1F5")

        top_bar = tk.Frame(
            self.replay_frame, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1, padx=14, pady=10,
        )
        top_bar.pack(fill="x", pady=(0, 8))

        tk.Label(
            top_bar, text="实验对照预设：", bg="#FFFFFF", fg="#152232", font=("Microsoft YaHei UI", 10, "bold"),
        ).pack(side="left")

        self.replay_pairs = self._discover_replay_pairs()
        pair_names = [p[0] for p in self.replay_pairs] or ["未检测到离线历史目录（请手动选择）"]
        self.replay_pair_var = tk.StringVar(self.root, pair_names[0])
        self.combo_replay = ttk.Combobox(
            top_bar, textvariable=self.replay_pair_var, values=pair_names, state="readonly", width=42,
        )
        self.combo_replay.pack(side="left", padx=8)
        self.combo_replay.bind("<<ComboboxSelected>>", lambda _: self._load_selected_replay())

        ttk.Checkbutton(
            top_bar, text="叠加 Von Mises 等效应力云图", variable=self.replay_stress, style="Studio.TCheckbutton",
            command=self._load_selected_replay,
        ).pack(side="left", padx=10)

        ttk.Button(
            top_bar, text="📂 手动选择两组目录...", style="Action.TButton", command=self._browse_replay_dirs,
        ).pack(side="right")
        ttk.Button(
            top_bar, text="载入并生成对照帧", style="Primary.TButton", command=self._load_selected_replay,
        ).pack(side="right", padx=8)

        stage_card = tk.Frame(
            self.replay_frame, bg="#F5F3ED", highlightbackground="#CBD5E1", highlightthickness=1,
        )
        stage_card.pack(fill="both", expand=True)
        self.replay_view = tk.Label(
            stage_card,
            text="点击上方「载入并生成对照帧」即可并排回放两组结构从初始均匀块到最终承重骨架的完整演化过程",
            bg="#F5F3ED",
            fg="#475569",
            font=("Microsoft YaHei UI", 11),
        )
        self.replay_view.pack(fill="both", expand=True)

        ctrl_card = tk.Frame(
            self.replay_frame, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1, padx=16, pady=10,
        )
        ctrl_card.pack(fill="x", pady=(8, 0))
        self.btn_replay_play = ttk.Button(
            ctrl_card, text="▶ 播放演进", style="Primary.TButton", command=self._toggle_replay_play,
        )
        self.btn_replay_play.pack(side="left")
        ttk.Button(
            ctrl_card, text="⏮ 首帧", style="Action.TButton", command=lambda: self._show_replay_frame(0),
        ).pack(side="left", padx=(6, 2))
        ttk.Button(
            ctrl_card, text="◀ 上一步", style="Action.TButton",
            command=lambda: self._show_replay_frame(max(0, self.replay_index - 1)),
        ).pack(side="left", padx=2)
        ttk.Button(
            ctrl_card, text="下一步 ▶", style="Action.TButton",
            command=lambda: self._show_replay_frame(min(len(self.replay_frames) - 1, self.replay_index + 1)),
        ).pack(side="left", padx=2)
        ttk.Button(
            ctrl_card, text="末帧 ⏭", style="Action.TButton",
            command=lambda: self._show_replay_frame(max(0, len(self.replay_frames) - 1)),
        ).pack(side="left", padx=(2, 10))

        self.replay_pos_var = tk.IntVar(self.root, 0)
        self.replay_slider = ttk.Scale(
            ctrl_card, from_=0, to=1, orient="horizontal", variable=self.replay_pos_var,
            command=self._on_replay_scrub,
        )
        self.replay_slider.pack(side="left", fill="x", expand=True, padx=8)

        ttk.Checkbutton(
            ctrl_card, text="循环播放", variable=self.replay_loop, style="Studio.TCheckbutton",
        ).pack(side="right", padx=(8, 0))
        self.lbl_replay_step = tk.Label(
            ctrl_card, text="未载入", bg="#FFFFFF", fg="#1E293B", font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.lbl_replay_step.pack(side="right", padx=8)

    @staticmethod
    def _discover_replay_pairs() -> list[tuple[str, Path, Path]]:
        candidates = [
            (
                "上承式拱桥：无航道 vs 标准航道（R2 核心净空对照）",
                Path("results/review_r2/deck_a"),
                Path("results/review_r2/deck_b"),
            ),
            (
                "空间约束对照：自由上拱桥 vs 限高上承桥（R2 上下对比）",
                Path("results/review_r1/bridge_a"),
                Path("results/review_r2/deck_a"),
            ),
            (
                "航道宽度对照：无航道 vs 64格宽航道（早期对照）",
                Path("results/bridge_a_headless"),
                Path("results/bridge_b_wide_headless"),
            ),
            (
                "标准航道对照：无航道 vs 32格航道",
                Path("results/review_r1/bridge_a"),
                Path("results/review_r1/bridge_b"),
            ),
        ]
        found = []
        for title, pa, pb in candidates:
            if (pa / "history.npz").exists() and (pb / "history.npz").exists():
                found.append((title, pa, pb))
        return found

    def switch_tab(self, tab: str, *, auto_load: bool = True) -> None:
        if tab == self._active_tab:
            return
        self._active_tab = tab
        if tab == "live":
            self._pause_replay()
            self.replay_frame.pack_forget()
            self.live_frame.pack(fill="both", expand=True)
            self.scene_dirty = True
        else:
            self.live_frame.pack_forget()
            self.replay_frame.pack(fill="both", expand=True)
            if auto_load and not self.replay_frames and self.replay_pairs:
                self.root.after(60, self._load_selected_replay)
        self._refresh_tab_buttons()

    def _refresh_tab_buttons(self) -> None:
        if self._active_tab == "live":
            self.btn_tab_live.configure(bg="#0D9488", fg="#FFFFFF")
            self.btn_tab_replay.configure(bg="#253649", fg="#CBD5E1")
        else:
            self.btn_tab_live.configure(bg="#253649", fg="#CBD5E1")
            self.btn_tab_replay.configure(bg="#0D9488", fg="#FFFFFF")

    # ---------------- Controls & Interaction Handlers ----------------

    def _sync_controls_from_session(self) -> None:
        s = self.session
        self.lbl_case_desc.configure(text=f"【{s.spec.title}】 {s.spec.subtitle}")
        self.var_gmg.set(s.pcg.multigrid is not None)
        self.budget_var.set(int(round(s.budget_pct)))
        self.lbl_budget.configure(text=f"{int(round(s.budget_pct))}%")
        self.radius_var.set(s.radius if s.radius in (1.0, 1.5, 2.0) else 1.5)
        self.mag_var.set(float(s.load.magnitude))
        self.lbl_mag_val.configure(text=f"{s.load.magnitude:.2f}")
        self.btn_pause.configure(text="▶ 继续生长" if s.paused else "⏸ 暂停生长")
        self._refresh_tool_buttons()
        self._refresh_view_buttons()
        self._refresh_dir_buttons()
        self._draw_convergence_chart()
        self.geometry_dirty = True
        self.scene_dirty = True

    def _refresh_tool_buttons(self) -> None:
        self.lbl_mag_caption.configure(
            text="偏载强度：" if self.session.load.background_share else "外力大小：",
        )
        tips = {
            "load": "在模型表面左键点击/拖动改变外力位置",
            "obstacle": "左键点击打入避障禁区球（Shift+左键移除）",
            "support": "左键涂抹增加支座（Shift+左键擦除）",
            "orbit": "左键/右键旋转视角，滚轮缩放",
        }
        self.lbl_tool_tip.configure(text=tips[self.tool_mode])
        for k, btn in self.tool_buttons.items():
            active = k == self.tool_mode
            active_bg = "#7E22CE" if k == "obstacle" else "#0F766E"
            btn.configure(
                bg=active_bg if active else "#F1F5F9",
                fg="#FFFFFF" if active else "#334155",
            )

    def _refresh_view_buttons(self) -> None:
        is_reg = self.view_mode == "members"
        for k, btn in self.view_buttons.items():
            active = (not is_reg) and (k == self.view_mode)
            btn.configure(
                bg="#1D4ED8" if (active and k != "stress") else ("#B91C1C" if active else "#F1F5F9"),
                fg="#FFFFFF" if active else "#334155",
            )
        if hasattr(self, "btn_regular_switch"):
            if is_reg:
                self.btn_regular_switch.configure(
                    text="●  规整杆件重构视图：开（点击切回默认）",
                    bg="#0D9488",
                    fg="#FFFFFF",
                )
            else:
                self.btn_regular_switch.configure(
                    text="◯  规整杆件重构视图：关（点击开启）",
                    bg="#F1F5F9",
                    fg="#334155",
                )

    def _refresh_dir_buttons(self) -> None:
        cur = self.session.load.direction
        for k, btn in self.dir_buttons.items():
            active = k == cur
            btn.configure(
                bg="#DC2626" if active else "#F1F5F9",
                fg="#FFFFFF" if active else "#334155",
            )

    def _on_preset_selected(self, _event: object = None) -> None:
        title = self.preset_var.get()
        for spec in PRESETS:
            if spec.title == title:
                self.session = self._get_session(spec)
                self.hover_hit = None
                self._last_stress_token = None
                self._sync_controls_from_session()
                self.lbl_notice.configure(text=f"已切换至：{spec.title}")
                break

    def _toggle_pause(self) -> None:
        self.session.paused = not self.session.paused
        self.btn_pause.configure(text="▶ 继续生长" if self.session.paused else "⏸ 暂停生长")
        self.scene_dirty = True

    def _on_space_key(self, _event: object = None) -> None:
        if self._active_tab == "live":
            self._toggle_pause()
        else:
            self._toggle_replay_play()

    def _reset_session(self) -> None:
        self.session.reset()
        self._last_stress_token = None
        self._sync_controls_from_session()
        self.lbl_notice.configure(text="已重置为均匀初始密度与默认边界荷载")

    def _set_tool_mode(self, mode: str) -> None:
        self.tool_mode = mode
        self._refresh_tool_buttons()
        self.scene_dirty = True

    def _toggle_gmg(self) -> None:
        s = self.session
        if self.var_gmg.get() and s.gmg is None:
            s.gmg = GeometricMultigrid(s.grid)
        s.pcg.multigrid = s.gmg if self.var_gmg.get() else None
        s.start_needed = True

    def _set_view_mode(self, mode: str) -> None:
        if mode != "members":
            self._base_view_mode = mode
        self.view_mode = mode
        self._refresh_view_buttons()
        self.geometry_dirty = True
        self.scene_dirty = True

    def _toggle_regular_switch(self) -> None:
        if self.view_mode == "members":
            self._set_view_mode(self._base_view_mode or "smooth")
        else:
            self._set_view_mode("members")

    def _set_cmap(self, cmap: str) -> None:
        self.cmap_name = cmap
        self._last_stress_token = None
        if self.view_mode != "stress":
            self._set_view_mode("stress")
        else:
            self.geometry_dirty = True
            self.scene_dirty = True

    def _on_display_toggle(self) -> None:
        self.show_void = self.var_void.get()
        self.show_domain = self.var_domain.get()
        theme_changed = self.light_theme != self.var_light.get()
        self.light_theme = self.var_light.get()
        if theme_changed:
            self.vp_holder.configure(bg="#F4F2EC" if self.light_theme else "#111722")
            self.geometry_dirty = True
        self.scene_dirty = True

    def _on_smooth_toggle(self) -> None:
        self.smooth_live = self.var_smooth.get()
        self.deform_view = self.var_deform.get()
        self.slice_view = self.var_slice.get()
        self._last_stress_token = None
        self.geometry_dirty = True
        self.scene_dirty = True

    def _on_mag_changed(self, value: str) -> None:
        mag = float(value)
        self.lbl_mag_val.configure(text=f"{mag:.2f}")
        if self.session.load.configure(mag, self.session.load.direction):
            self.session.invalidate("调整力大小")
            self.scene_dirty = True

    def _set_force_dir(self, direction: str) -> None:
        if self.session.load.configure(self.session.load.magnitude, direction):
            self.session.invalidate(f"方向 {direction}")
        self._refresh_dir_buttons()
        self.scene_dirty = True

    def _apply_design(self) -> None:
        pct = float(self.budget_var.get())
        rad = float(self.radius_var.get())
        self.session.apply_design_params(pct, rad, self.session.pcg.emin)
        self._last_stress_token = None
        self.geometry_dirty = True
        self.scene_dirty = True
        self._draw_convergence_chart()
        self.lbl_notice.configure(text=f"已应用新设计参数：材料占比 {pct:.0f}%，滤波半径 {rad:g} 格")

    def _trigger_quick_load(self, mode: str) -> None:
        if not self.session.quick_load_preset(mode):
            self.lbl_notice.configure(text="该位置未选中实体，请先确认桥面已显示。")
            return
        self._set_tool_mode("load")
        mag = self.session.load.magnitude
        self.mag_var.set(mag)
        self.lbl_mag_val.configure(text=f"{mag:.2f}")
        self._refresh_tool_buttons()
        self._refresh_dir_buttons()
        self.scene_dirty = True
        labels = {
            "distributed": "均布桥面荷载",
            "right": "右侧偏载",
            "left": "左侧偏载",
            "center": "跨中集中压载",
        }
        description = labels.get(mode, mode)
        if self.session.load.background_share:
            description += " · 保留 75% 均布力，局部力按 25% × 倍率施加"
        self.lbl_notice.configure(text=f"已切换工况：{description}")

    def _trigger_demo_obstacle(self) -> None:
        msg = self.session.demo_obstacle_punch()
        self._set_tool_mode("obstacle")
        self.btn_pause.configure(text="⏸ 暂停生长")
        self._refresh_tool_buttons()
        self._last_stress_token = None
        self.geometry_dirty = True
        self.scene_dirty = True
        self._draw_convergence_chart()
        self.lbl_notice.configure(text=msg)

    def _clear_obstacles(self) -> None:
        if self.session.clear_obstacles():
            self._last_stress_token = None
            self.geometry_dirty = True
            self.scene_dirty = True
            self._draw_convergence_chart()
            self.lbl_notice.configure(text="已清除所有动态避障球，设计域已恢复")
        else:
            self.lbl_notice.configure(text="当前没有动态避障球")

    def _set_camera_pose(self, yaw: float, pitch: float) -> None:
        self.session.orbit.set_pose(yaw=yaw, pitch=pitch)
        self.scene_dirty = True

    def _reset_camera(self) -> None:
        self.session.orbit.reset()
        self.scene_dirty = True

    # ---------------- Viewport Mouse & Ray Picking ----------------

    def _cursor_ray(self, x_px: int, y_px: int) -> tuple[np.ndarray, np.ndarray]:
        cx = float(np.clip(x_px / max(1, self.VP_W), 0.0, 1.0))
        cy = float(np.clip(1.0 - y_px / max(1, self.VP_H), 0.0, 1.0))
        return self.session.orbit.screen_ray((cx, cy), (self.VP_W, self.VP_H))

    def _update_hover(self, x_px: int, y_px: int, shift: bool = False) -> None:
        self.hover_erase = shift
        if self.tool_mode == "orbit":
            if self.hover_hit is not None:
                self.hover_hit = None
                self.session.guides.update_hover(None)
                self.scene_dirty = True
            return
        origin, direction = self._cursor_ray(x_px, y_px)
        hit = pick(self.session.grid.rho_phys, self.session.grid.mask, origin, direction)
        if hit != self.hover_hit:
            self.hover_hit = hit
            self.session.guides.update_hover(hit)
            self.scene_dirty = True

    def _on_vp_motion(self, event: tk.Event) -> None:
        shift = bool(event.state & 0x0001)
        self._update_hover(event.x, event.y, shift=shift)

    def _on_vp_leave(self, _event: tk.Event) -> None:
        if self.hover_hit is not None:
            self.hover_hit = None
            self.session.guides.update_hover(None)
            self.scene_dirty = True

    def _on_lmb_down(self, event: tk.Event) -> None:
        self._drag_btn = 1
        self._prev_mouse = (event.x, event.y)
        if self.tool_mode == "orbit":
            return
        self._apply_tool_at(event.x, event.y, bool(event.state & 0x0001))

    def _on_lmb_drag(self, event: tk.Event) -> None:
        if self._prev_mouse is None:
            self._prev_mouse = (event.x, event.y)
        x0, y0 = self._prev_mouse
        if self.tool_mode == "orbit":
            dx = (event.x - x0) / self.VP_W
            dy = -(event.y - y0) / self.VP_H
            self.session.orbit.orbit_by(dx, dy)
            self.scene_dirty = True
        else:
            shift = bool(event.state & 0x0001)
            if self.tool_mode == "support":
                steps = max(1, ceil(hypot(event.x - x0, event.y - y0) / 6.0))
                for i in range(1, steps + 1):
                    px = round(x0 + (event.x - x0) * i / steps)
                    py = round(y0 + (event.y - y0) * i / steps)
                    self._apply_tool_at(px, py, shift)
            else:
                self._apply_tool_at(event.x, event.y, shift, drag_move=True)
        self._prev_mouse = (event.x, event.y)

    def _apply_tool_at(
        self, x_px: int, y_px: int, shift: bool, *, drag_move: bool = False,
    ) -> None:
        origin, direction = self._cursor_ray(x_px, y_px)
        hit = pick(self.session.grid.rho_phys, self.session.grid.mask, origin, direction)
        self.hover_hit = hit
        self.hover_erase = shift
        self.session.guides.update_hover(hit)
        if hit is None:
            return
        if self.tool_mode == "load":
            if self.session.load.move(hit.point, hit.normal):
                self.session.invalidate("拖动荷载")
        elif self.tool_mode == "obstacle":
            if self.session.place_obstacle(hit.point, erase=shift, drag_move=drag_move):
                self._last_stress_token = None
                self.geometry_dirty = True
                self._draw_convergence_chart()
        elif self.tool_mode == "support":
            if self.session.brush.stamp(hit.point, shift):
                self.session.invalidate("编辑支座")
        self.scene_dirty = True

    def _on_rmb_down(self, event: tk.Event) -> None:
        self._drag_btn = 3
        self._prev_mouse = (event.x, event.y)

    def _on_rmb_drag(self, event: tk.Event) -> None:
        if self._prev_mouse is not None:
            dx = (event.x - self._prev_mouse[0]) / self.VP_W
            dy = -(event.y - self._prev_mouse[1]) / self.VP_H
            self.session.orbit.orbit_by(dx, dy)
            self.scene_dirty = True
        self._prev_mouse = (event.x, event.y)

    def _on_mmb_down(self, event: tk.Event) -> None:
        self._drag_btn = 2
        self._prev_mouse = (event.x, event.y)

    def _on_mmb_drag(self, event: tk.Event) -> None:
        if self._prev_mouse is not None:
            dx = (event.x - self._prev_mouse[0]) / self.VP_W
            dy = -(event.y - self._prev_mouse[1]) / self.VP_H
            self.session.orbit.pan_by(dx, dy, self.VP_W / self.VP_H)
            self.scene_dirty = True
        self._prev_mouse = (event.x, event.y)

    def _on_btn_up(self, _event: tk.Event) -> None:
        self._drag_btn = None
        self._prev_mouse = None

    def _on_wheel(self, event: tk.Event) -> None:
        self.session.orbit.zoom_by(event.delta / 120.0)
        self.scene_dirty = True

    # ---------------- 3D Rendering & PIL HUD Overlay ----------------

    def _refresh_veins(self) -> None:
        """Keep one NumPy trace job in flight; upload only results for the active edit."""
        s = self.session
        group = (s, s.epoch)
        if self.vein_future is not None and self.vein_future.done():
            meshes = self.vein_future.result()
            if self.vein_job[:2] == group:
                for display, mesh, color in zip(self.vein_displays, meshes, ((0.12, 0.46, 0.95), (0.96, 0.26, 0.08))):
                    display.upload(mesh, np.broadcast_to(color, mesh.vertices.shape))
                self.vein_shown = self.vein_job
            self.vein_future = None
        tag = (*group, len(s.optimizer.history))
        snapshot = s.principal_snapshot
        if snapshot is not None and self.vein_future is None and self.vein_shown != tag:
            def trace() -> tuple:
                sigma = cauchy_stress_field(*snapshot)
                return stress_tubes(sigma, snapshot[0], seeds=28, steps=75)
            self.vein_job = tag
            self.vein_future = self.vein_worker.submit(trace)

    def _render_3d_viewport(self) -> Image.Image:
        s = self.session
        nx, ny, nz = s.case.res
        smooth_n = 3 if self.smooth_live else 0

        if self.light_theme:
            bg = (0.945, 0.948, 0.952) if self.view_mode == "members" else (0.955, 0.948, 0.930)
            active_col = (0.09, 0.53, 0.60)
            passive_col = (0.66, 0.69, 0.73)
            domain_col = (0.76, 0.78, 0.81)
            ambient = (0.60, 0.62, 0.65) if self.view_mode == "members" else (0.58, 0.60, 0.62)
        else:
            bg = (0.075, 0.098, 0.135)
            active_col = (0.18, 0.76, 0.78)
            passive_col = (0.44, 0.48, 0.54)
            domain_col = (0.22, 0.27, 0.34)
            ambient = (0.52, 0.56, 0.60) if self.view_mode == "members" else (0.48, 0.52, 0.56)

        clean_crumbs = self.smooth_live and len(s.optimizer.history) >= 6
        disp_arg = (
            (s.last_u, s.disp_ref_scale)
            if (self.deform_view and s.last_u is not None and s.disp_ref_scale is not None)
            else None
        )
        slice_arg = nz * 0.52 if self.slice_view else None
        count = 0
        if self.view_mode == "members":
            cad_token = (id(s), s.epoch, len(s.optimizer.history), self.deform_view, self.slice_view)
            if self.geometry_dirty or cad_token != self._last_cad_token:
                cad_mesh, _cad_n, cad_cols, cad_edges = reconstruct_cad_frame(
                    s.grid.rho_phys.to_numpy(),
                    s.grid.mask.to_numpy(),
                    s.case,
                    free_nodal=s.grid.free.to_numpy(),
                    force_nodal=s.grid.f.to_numpy(),
                )
                if slice_arg is not None and len(cad_mesh.faces):
                    tri_z = cad_mesh.vertices[cad_mesh.faces, 2].mean(axis=1)
                    kept = tri_z <= slice_arg
                    if np.any(kept):
                        cad_mesh = type(cad_mesh)(cad_mesh.vertices, cad_mesh.faces[kept])
                    if len(cad_edges):
                        seg_z = cad_edges.reshape(-1, 2, 3)[:, :, 2].mean(axis=1)
                        cad_edges = cad_edges.reshape(-1, 2, 3)[seg_z <= slice_arg].reshape(-1, 3)
                if disp_arg is not None and len(cad_mesh.vertices):
                    u_nodal, d_scale = disp_arg
                    if d_scale > 0:
                        warped_v = cad_mesh.vertices + d_scale * _interpolate_nodal_displacement(cad_mesh.vertices, u_nodal)
                        cad_mesh = type(cad_mesh)(warped_v, cad_mesh.faces)
                        if len(cad_edges):
                            cad_edges = cad_edges + d_scale * _interpolate_nodal_displacement(cad_edges, u_nodal)
                self.member_display.upload(cad_mesh, cad_cols)
                self.cad_edge_count = len(cad_edges)
                if self.cad_edge_count > 0:
                    if self.cad_edge_count > self.cad_edge_cap:
                        self.cad_edge_cap = max(64, 1 << (self.cad_edge_count - 1).bit_length())
                        self.cad_edge_lines = ti.Vector.field(3, ti.f32, shape=self.cad_edge_cap)
                    ebuf = np.zeros((self.cad_edge_cap, 3), dtype=np.float32)
                    ebuf[: self.cad_edge_count] = cad_edges
                    self.cad_edge_lines.from_numpy(ebuf)
                self._last_cad_token = cad_token
            count = self.member_display.count
        elif self.view_mode == "principal":
            self._refresh_veins()
        elif self.view_mode == "stress":
            if s.stress_frame is not None:
                token = (
                    id(s.stress_frame), self.cmap_name, smooth_n, self.light_theme,
                    clean_crumbs, self.deform_view, self.slice_view,
                )
                if token != self._last_stress_token:
                    rho, vm, upper = s.stress_frame
                    field = ti.field(ti.f32, shape=s.case.res)
                    field.from_numpy(rho)
                    self.stress_display.update(
                        s.mc.from_density(field, iso=0.36),
                        s.case.solid,
                        (vm, upper),
                        density=rho,
                        smooth_iters=smooth_n,
                        drop_crumbs=clean_crumbs,
                        displacement=disp_arg,
                        slice_z=slice_arg,
                        cmap=self.cmap_name,
                        passive_color=passive_col,
                    )
                    self._last_stress_token = token
                count = self.stress_display.count
            else:
                if self.geometry_dirty:
                    self.mesh_display.update(
                        s.mc.from_density(s.grid.rho_phys, iso=0.36),
                        s.case.solid,
                        smooth_iters=smooth_n,
                        drop_crumbs=clean_crumbs,
                        displacement=disp_arg,
                        slice_z=slice_arg,
                        active_color=active_col,
                        passive_color=passive_col,
                    )
                count = self.mesh_display.count
        elif self.view_mode == "voxel":
            if s.voxels is None:
                s.voxels = VoxelSurface(s.case.res)
                self.geometry_dirty = True
            if self.geometry_dirty:
                s.voxel_count = s.voxels.update(s.grid.rho_phys)
            count = s.voxel_count
        else:
            if self.geometry_dirty:
                self.mesh_display.update(
                    s.mc.from_density(s.grid.rho_phys, iso=0.36),
                    s.case.solid,
                    smooth_iters=smooth_n,
                    drop_crumbs=clean_crumbs,
                    displacement=disp_arg,
                    slice_z=slice_arg,
                    active_color=active_col,
                    passive_color=passive_col,
                )
            count = self.mesh_display.count

        self.geometry_dirty = False

        s.orbit.apply(self.vk_camera)
        self.vk_scene.set_camera(self.vk_camera)
        self.vk_scene.ambient_light(ambient)
        self.vk_scene.point_light(pos=(nx * 0.2, ny * 2.6, nz * 3.2), color=(0.82, 0.80, 0.76))
        self.vk_scene.point_light(pos=(nx * 0.85, -ny * 1.4, nz * 2.4), color=(0.52, 0.58, 0.65))
        self.vk_scene.point_light(pos=(-nx * 0.4, ny * 0.9, -nz * 2.0), color=(0.35, 0.38, 0.42))

        if self.show_domain:
            self.vk_scene.lines(s.guides.domain_lines, width=1.2, color=domain_col, vertex_count=s.guides.domain_count)
        if self.show_void and s.guides.void_lines is not None:
            self.vk_scene.lines(s.guides.void_lines, width=2.2, color=(0.90, 0.45, 0.12), vertex_count=s.guides.void_count)
        if s.guides.obstacle_count:
            self.vk_scene.lines(
                s.guides.obstacle_lines,
                width=2.8,
                color=(0.66, 0.16, 0.88),
                vertex_count=s.guides.obstacle_count,
            )

        if count:
            if self.view_mode == "members":
                self.member_display.draw(self.vk_scene)
                if self.cad_edge_count > 0 and self.cad_edge_lines is not None:
                    edge_col = (0.13, 0.22, 0.30) if self.light_theme else (0.78, 0.86, 0.94)
                    self.vk_scene.lines(
                        self.cad_edge_lines, width=1.45, color=edge_col, vertex_count=self.cad_edge_count,
                    )
            elif self.view_mode == "stress" and s.stress_frame is not None:
                self.stress_display.draw(self.vk_scene)
            elif self.view_mode == "voxel" and s.voxels is not None:
                self.vk_scene.mesh(
                    s.voxels.vertices, normals=s.voxels.normals, vertex_count=count, color=active_col,
                )
            else:
                self.mesh_display.draw(self.vk_scene)

        if self.view_mode == 'principal' and self.vein_shown and self.vein_shown[:2] == (s, s.epoch):
            for display in self.vein_displays:
                display.draw(self.vk_scene)

        if s.brush.count:
            self.vk_scene.particles(
                s.brush.positions, radius=0.25, color=(0.94, 0.52, 0.08), index_count=s.brush.count,
            )
        self.vk_scene.lines(
            s.load.multi_arrows, width=3.8, color=(0.88, 0.18, 0.18), vertex_count=s.load.multi_arrow_count,
        )
        if s.guides.hover_active and self.tool_mode != "orbit":
            if self.tool_mode == "obstacle":
                h_col = (0.66, 0.16, 0.88)
            elif self.tool_mode == "load" or self.hover_erase:
                h_col = (0.90, 0.18, 0.18)
            else:
                h_col = (0.08, 0.68, 0.42)
            self.vk_scene.lines(s.guides.hover_lines, width=2.8, color=h_col)

        self.vk_canvas.set_background_color(bg)
        self.vk_canvas.scene(self.vk_scene)
        buf = self.vk_win.get_image_buffer_as_numpy()
        rgb = (np.clip(np.swapaxes(buf[:, :, :3], 0, 1)[::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
        return self._composite_hud(Image.fromarray(rgb))

    def _composite_hud(self, base: Image.Image) -> Image.Image:
        img = base.convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        s = self.session
        nx, ny, nz = s.case.res

        card_bg = (255, 255, 255, 218) if self.light_theme else (18, 26, 38, 218)
        card_border = (203, 213, 225, 235) if self.light_theme else (51, 65, 85, 235)
        ink = (21, 34, 50, 255) if self.light_theme else (241, 245, 249, 255)
        muted = (90, 108, 126, 255) if self.light_theme else (148, 163, 184, 255)

        # 1. Top-Left Case & Live Status Pill
        if not s.brush.stable:
            badge_col, badge_txt = (220, 38, 38, 255), "⚠ 支座共线或不足，请涂抹固定点"
        elif s.paused:
            badge_col, badge_txt = (100, 116, 139, 255), "⏸ 已暂停演化"
        elif s.dirty:
            badge_col, badge_txt = (217, 119, 6, 255), "⚡ 边界/荷载已更新 · 热启动重算中"
        else:
            badge_col, badge_txt = (13, 148, 136, 255), "● GPU 正在实时优化生长"
        sub_line = f"{badge_txt}   |   网格 {nx}×{ny}×{nz}"
        if self.view_mode == "members":
            sub_line = f"{badge_txt}   |   连续样条拱肋与笔直拉索重构"
        pill_w = max(
            int(draw.textlength(s.spec.title, font=self.fonts["title"])),
            int(draw.textlength(sub_line, font=self.fonts["small"])),
        ) + 36
        draw.rounded_rectangle((14, 14, 14 + pill_w, 78), radius=10, fill=card_bg, outline=card_border, width=1)
        draw.text((28, 21), s.spec.title, font=self.fonts["title"], fill=ink)
        draw.text((28, 49), sub_line, font=self.fonts["small"], fill=badge_col)

        # 2. Top-Right Hover Coordinate Pill (when pointing at structure)
        if self.hover_hit is not None and self.tool_mode != "orbit":
            cx, cy, cz = self.hover_hit.cell
            if self.tool_mode == "load":
                action = "点击/拖动移至此处施力"
            elif self.tool_mode == "obstacle":
                action = "Shift+点击移除避障球" if self.hover_erase else "点击打入紫色避障球(自动分叉绕行)"
            else:
                action = "释放擦除支座" if self.hover_erase else "点击涂抹固定支座"
            txt = f"命中单元 ({cx}, {cy}, {cz}) · {action}"
            tw = int(draw.textlength(txt, font=self.fonts["small"]))
            x0 = self.VP_W - tw - 38
            draw.rounded_rectangle(
                (x0, 14, self.VP_W - 14, 48), radius=8, fill=card_bg, outline=card_border, width=1,
            )
            draw.text((x0 + 12, 22), txt, font=self.fonts["small"], fill=ink)

        # 3. Bottom-Left Visual Element Legend
        leg_y0 = self.VP_H - 46
        items = [
            ((23, 135, 153, 255), "拓扑生长骨架"),
            ((160, 168, 178, 255), "保留功能面(桥面/板)"),
            ((240, 133, 20, 255), "固定支座节点"),
            ((224, 46, 46, 255), "外力荷载箭头"),
            ((230, 115, 30, 255), "禁空净空区"),
        ]
        if self.view_mode == "members":
            items = [
                ((28, 140, 161, 255), "连续光顺主拱/撑杆"),
                ((61, 110, 143, 255), "笔直受拉吊杆/拉索"),
                ((173, 184, 194, 255), "平整桥面板/支承座"),
                ((240, 133, 20, 255), "支座"),
                ((224, 46, 46, 255), "外力"),
            ]
        if self.view_mode == "principal":
            step = self.vein_shown[2] if self.vein_shown and self.vein_shown[:2] == (s, s.epoch) else None
            items = [((35, 105, 235, 255), "主压应力"), ((240, 74, 25, 255), "主拉应力"),
                     ((90, 90, 90, 255), f"管径随幅值变化 · 第 {step} 步" if step else "等待平衡解与迹线")]
        if s.obstacles:
            items.append(((168, 41, 224, 255), f"动态避障球×{len(s.obstacles)}"))
        total_leg_w = sum(int(draw.textlength(lbl, font=self.fonts["tiny"])) + 32 for _, lbl in items) + 14
        draw.rounded_rectangle(
            (14, leg_y0, 14 + total_leg_w, self.VP_H - 12), radius=8, fill=card_bg, outline=card_border, width=1,
        )
        lx = 24
        for swatch, label in items:
            draw.rounded_rectangle((lx, leg_y0 + 11, lx + 12, leg_y0 + 23), radius=3, fill=swatch)
            draw.text((lx + 17, leg_y0 + 8), label, font=self.fonts["tiny"], fill=muted)
            lx += int(draw.textlength(label, font=self.fonts["tiny"])) + 32

        # 4. Bottom-Right Calibrated Von Mises Stress Colorbar (when Stress View active)
        if self.view_mode == "stress" and s.stress_frame is not None:
            p95 = s.stress_frame[2]
            cb_w, cb_h = 300, 14
            bx0, by0 = self.VP_W - cb_w - 30, self.VP_H - 80
            draw.rounded_rectangle(
                (bx0 - 12, by0 - 9, self.VP_W - 14, self.VP_H - 12),
                radius=9,
                fill=card_bg,
                outline=card_border,
                width=1,
            )
            draw.text(
                (bx0 - 2, by0 - 4),
                "Von Mises 等效应力 (高应力集中区更亮)",
                font=self.fonts["tiny"],
                fill=ink,
            )
            cache_key = f"{self.cmap_name}_{cb_w}_{cb_h}"
            if cache_key not in self._colorbar_cache:
                strip = colorbar_strip(cb_w, cb_h, self.cmap_name)
                self._colorbar_cache[cache_key] = Image.fromarray(strip).convert("RGBA")
            overlay.paste(self._colorbar_cache[cache_key], (bx0 - 2, by0 + 18))
            draw.rectangle((bx0 - 2, by0 + 18, bx0 - 2 + cb_w, by0 + 18 + cb_h), outline=muted, width=1)
            draw.text((bx0 - 2, by0 + 36), "0 (低应力)", font=self.fonts["tiny"], fill=muted)
            hi_txt = f"峰值 ≥ {p95:.3g} (P95)"
            hw = int(draw.textlength(hi_txt, font=self.fonts["tiny"]))
            draw.text((bx0 - 2 + cb_w - hw, by0 + 36), hi_txt, font=self.fonts["tiny"], fill=ink)

        return Image.alpha_composite(img, overlay).convert("RGB")

    # ---------------- Real-Time Convergence Sparkline & KPIs ----------------

    def _update_kpi_cards(self) -> None:
        s = self.session
        hist = s.optimizer.history
        n_steps = len(hist)
        self.kpi_iter[0].configure(text=f"{n_steps} 步")
        load_desc = "均布荷载" if s.load.distributed else "局部受载"
        if s.load.background_share:
            load_desc = "跨内偏载"
        self.kpi_iter[1].configure(text=f"{self._fps_ema:.0f} FPS · {load_desc}")

        if hist:
            cur_c = hist[-1].c
            self.kpi_comp[0].configure(text=f"{cur_c:.3f}")
            first_c = hist[0].c
            if first_c > cur_c and first_c > 1e-9:
                drop = 100.0 * (first_c - cur_c) / first_c
                self.kpi_comp[1].configure(text=f"较首步降低 {drop:.1f}% (越低越刚)")
            else:
                self.kpi_comp[1].configure(text="数值越低代表结构越刚硬")
            if s.event_markers:
                index, label = s.event_markers[-1]
                if index and len(hist) > index and hist[index - 1].c > 0:
                    delta = 100 * (cur_c / hist[index - 1].c - 1)
                    self.kpi_comp[1].configure(text=f"{label}前后 {delta:+.1f}%")
                else:
                    self.kpi_comp[1].configure(text=f"{label} · 等待前后配对数据")
            res_txt = f"PCG 残差: {hist[-1].pcg_residual:.1e}"
        else:
            self.kpi_comp[0].configure(text="求解中...")
            self.kpi_comp[1].configure(text="数值越低代表结构越刚硬")
            res_txt = f"PCG 迭代: {s.pcg.iterations}"

        self.kpi_vol[0].configure(text=f"{s.budget_pct:.1f}%")
        self.kpi_vol[1].configure(text=f"固定支座节点: {s.brush.count} 个")

        now = perf_counter()
        self._oc_times = [t for t in self._oc_times if now - t <= 3.0]
        oc_rate = len(self._oc_times) / 3.0
        self.kpi_perf[0].configure(text=f"{self._fps_ema:.0f} FPS · {oc_rate:.1f} 步/s")
        self.kpi_perf[1].configure(text=s.solve_error or res_txt)

    def _draw_convergence_chart(self) -> None:
        cv = self.chart_canvas
        cv.delete("all")
        w = int(cv.winfo_width() or 376)
        h = int(cv.winfo_height() or 108)
        pad_l, pad_r, pad_t, pad_b = 42, 12, 12, 20
        pw, ph = max(20, w - pad_l - pad_r), max(20, h - pad_t - pad_b)

        cv.create_line(pad_l, pad_t, pad_l, h - pad_b, fill="#CBD5E1")
        cv.create_line(pad_l, h - pad_b, w - pad_r, h - pad_b, fill="#CBD5E1")

        vals = self.session.compliance_trace
        if not vals:
            cv.create_text(
                w // 2, h // 2, text="等待首步有限元平衡求解完成...", fill="#94A3B8", font=("Microsoft YaHei UI", 8),
            )
            return

        window_vals = vals[-120:]
        offset = max(0, len(vals) - len(window_vals))
        vmin, vmax = min(window_vals), max(window_vals)
        if vmax - vmin < 1e-4:
            vmax = vmin + 1.0
        # Clamp extreme transient spikes when load moves so converged region stays readable
        p90 = float(np.percentile(window_vals, 92)) if len(window_vals) > 6 else vmax
        hi = max(vmin + 1e-3, min(vmax, p90 * 1.45))

        cv.create_text(pad_l - 4, pad_t + 3, text=f"{hi:.2f}", anchor="e", fill="#64748B", font=("Segoe UI", 7))
        cv.create_text(pad_l - 4, h - pad_b - 2, text=f"{vmin:.2f}", anchor="e", fill="#64748B", font=("Segoe UI", 7))
        cv.create_text(pad_l, h - 4, text=f"{offset + 1}", anchor="sw", fill="#64748B", font=("Segoe UI", 7))
        cv.create_text(w - pad_r, h - 4, text=f"第 {len(vals)} 步", anchor="se", fill="#64748B", font=("Segoe UI", 7))

        # Event markers (when user dragged load / edited supports)
        n = len(window_vals)
        for step_idx, label in self.session.event_markers:
            rel = step_idx - offset
            if 0 <= rel < n:
                x = pad_l + (rel / max(1, n - 1)) * pw
                cv.create_line(x, pad_t, x, h - pad_b, fill="#F59E0B", dash=(3, 2))
                cv.create_text(x + 2, pad_t + 2, text=label, anchor="nw", fill="#D97706", font=("Microsoft YaHei UI", 7))

        pts: list[float] = []
        for i, val in enumerate(window_vals):
            x = pad_l + (i / max(1, n - 1)) * pw if n > 1 else pad_l + pw * 0.5
            clamped = min(val, hi)
            y = (h - pad_b) - ((clamped - vmin) / max(1e-6, hi - vmin)) * ph
            pts.extend([x, y])
        if len(pts) >= 4:
            poly = [pad_l, h - pad_b, *pts, pts[-2], h - pad_b]
            cv.create_polygon(poly, fill="#CCFBF1", outline="")
            cv.create_line(*pts, fill="#0F766E", width=2, smooth=True)
        cv.create_oval(pts[-2] - 3, pts[-1] - 3, pts[-2] + 3, pts[-1] + 3, fill="#0F766E", outline="#FFFFFF")

    # ---------------- Export & Screenshot ----------------

    def _save_screenshot(self) -> None:
        out_dir = Path("results/interactive_exports")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"studio_{self.session.case.name}_{stamp}.png"
        img = self._last_composited or self._render_3d_viewport()
        img.save(path)
        self.lbl_notice.configure(text=f"已保存高清演示截图：{path}")

    def _export_obj(self) -> None:
        out_dir = Path("results/interactive_exports")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"{self.session.case.name}_{stamp}.obj"
        try:
            mesh = export_surface(self.session.mc.from_density(self.session.grid.rho_phys), self.session.case.solid)
            write_obj(mesh, path, mm_per_cell=self.session.case.mm_per_cell)
            self.lbl_notice.configure(text=f"已导出水密光顺网格：{path.name} ({len(mesh.faces)} 面)")
        except ValueError as exc:
            self.lbl_notice.configure(text=f"导出失败：{exc}")

    # ---------------- Tab 2: Dual-Case Replay Player ----------------

    def _browse_replay_dirs(self) -> None:
        left = filedialog.askdirectory(title="选择左侧方案（A）结果目录（含 history.npz）")
        if not left:
            return
        right = filedialog.askdirectory(title="选择右侧方案（B）结果目录（含 history.npz）")
        if not right:
            return
        self._load_replay_paths(Path(left), Path(right))

    def _load_selected_replay(self) -> None:
        title = self.replay_pair_var.get()
        for t, pa, pb in self.replay_pairs:
            if t == title:
                self._load_replay_paths(pa, pb)
                return

    def _load_replay_paths(self, left: Path, right: Path) -> None:
        from scripts.replay_compare import History, render_frames

        self._pause_replay()
        self.lbl_replay_step.configure(text="正在生成高清对比帧，请稍候...")
        self.root.update_idletasks()
        try:
            use_stress = self.replay_stress.get()
            ha = History.load(left, stress=use_stress)
            hb = History.load(right, stress=use_stress)
            self.replay_timeline, self.replay_frames = render_frames(ha, hb)
            self.replay_slider.configure(to=max(0, len(self.replay_frames) - 1))
            self.replay_index = -1
            self._show_replay_frame(len(self.replay_frames) - 1)
        except Exception as exc:
            self.lbl_replay_step.configure(text=f"载入失败: {exc}")

    def _show_replay_frame(self, idx: int) -> None:
        if not self.replay_frames:
            return
        idx = int(np.clip(idx, 0, len(self.replay_frames) - 1))
        if idx == self.replay_index:
            return
        self.replay_index = idx
        from scripts.replay_compare import HEIGHT, WIDTH

        img = Image.frombytes("RGB", (WIDTH, HEIGHT), self.replay_frames[idx])
        avail_w = max(WIDTH, self.replay_view.winfo_width() - 16)
        avail_h = max(HEIGHT, self.replay_view.winfo_height() - 16)
        scale = min(avail_w / WIDTH, avail_h / HEIGHT)
        if scale > 1.04:
            img = img.resize((round(WIDTH * scale), round(HEIGHT * scale)), Image.Resampling.BILINEAR)
        self._replay_photo = ImageTk.PhotoImage(img)
        self.replay_view.configure(image=self._replay_photo, text="")
        self.replay_pos_var.set(idx)
        step = int(self.replay_timeline[idx])
        last = int(self.replay_timeline[-1])
        self.lbl_replay_step.configure(text=f"迭代 {step:03d} / {last:03d}")

    def _on_replay_scrub(self, val: str) -> None:
        if self.replay_playing:
            self._pause_replay()
        self._show_replay_frame(int(round(float(val))))

    def _pause_replay(self) -> None:
        if self.replay_after_id is not None:
            self.root.after_cancel(self.replay_after_id)
            self.replay_after_id = None
        self.replay_playing = False
        self.replay_started = None
        self.btn_replay_play.configure(text="▶ 播放演进")

    def _toggle_replay_play(self) -> None:
        if not self.replay_frames:
            return
        if self.replay_playing:
            self._pause_replay()
            return
        if self.replay_index >= len(self.replay_frames) - 1:
            self._show_replay_frame(0)
        self.replay_playing = True
        duration = 16.0
        frac = self.replay_index / max(1, len(self.replay_frames) - 1)
        self.replay_started = perf_counter() - frac * duration
        self.btn_replay_play.configure(text="⏸ 暂停回放")
        self._tick_replay()

    def _tick_replay(self) -> None:
        if not self.replay_playing or self.replay_started is None:
            return
        duration = 16.0
        elapsed = perf_counter() - self.replay_started
        idx = int(round(np.clip(elapsed / duration, 0.0, 1.0) * (len(self.replay_frames) - 1)))
        self._show_replay_frame(idx)
        if elapsed >= duration:
            if self.replay_loop.get():
                self.replay_started = perf_counter()
                self._show_replay_frame(0)
            else:
                self._pause_replay()
                return
        self.replay_after_id = self.root.after(30, self._tick_replay)

    # ---------------- Main Frame Loop & Automated Demo Capture ----------------

    def _grab_full_window(self, path: Path) -> None:
        """Capture the full Tkinter studio window via Win32 PrintWindow (works headless too)."""
        try:
            self.root.update_idletasks()
            self.root.update()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            rect = ctypes.wintypes.RECT()
            ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
            w, h = rect.right - rect.left, rect.bottom - rect.top
            if w <= 100 or h <= 100:
                return
            hdc_win = ctypes.windll.user32.GetWindowDC(hwnd)
            hdc_mem = ctypes.windll.gdi32.CreateCompatibleDC(hdc_win)
            hbmp = ctypes.windll.gdi32.CreateCompatibleBitmap(hdc_win, w, h)
            ctypes.windll.gdi32.SelectObject(hdc_mem, hbmp)
            # PW_RENDERFULLCONTENT = 2 renders DWM/child widgets even without interactive desktop lock
            ok = ctypes.windll.user32.PrintWindow(hwnd, hdc_mem, 2)
            if ok:
                class BITMAPINFOHEADER(ctypes.Structure):
                    _fields_ = [
                        ("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                        ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                        ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                        ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                        ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                        ("biClrImportant", ctypes.c_uint32),
                    ]
                bmi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
                buf = ctypes.create_string_buffer(w * h * 4)
                ctypes.windll.gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), 0)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[..., [2, 1, 0]]
                Image.fromarray(arr).save(path)
            ctypes.windll.gdi32.DeleteObject(hbmp)
            ctypes.windll.gdi32.DeleteDC(hdc_mem)
            ctypes.windll.user32.ReleaseDC(hwnd, hdc_win)
        except Exception:
            try:
                x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
                w, h = self.root.winfo_width(), self.root.winfo_height()
                if w > 100 and h > 100:
                    ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(path)
            except Exception:
                pass

    def _run_demo_capture_step(self) -> bool:
        """Optional scripted capture mode (--demo-capture DIR) to verify studio visuals."""
        if self.demo_capture is None:
            return False
        self.demo_capture.mkdir(parents=True, exist_ok=True)
        n = len(self.session.optimizer.history)
        if self._demo_step == 0 and n >= 26:
            # Show hover ring on bridge deck for realistic interactive screenshot
            nx, ny, nz = self.session.case.res
            hit = pick(
                self.session.grid.rho_phys,
                self.session.grid.mask,
                np.array([nx * 0.62, ny + 4.0, nz * 0.5]),
                np.array([0.0, -1.0, 0.0]),
            )
            self.hover_hit = hit
            self.session.guides.update_hover(hit)
            img = self._render_3d_viewport()
            self._last_composited = img
            self._vp_photo = ImageTk.PhotoImage(img)
            self.vp_label.configure(image=self._vp_photo)
            img.save(self.demo_capture / "studio_viewport_smooth.png")
            self._grab_full_window(self.demo_capture / "studio_full_live.png")
            self._set_view_mode("stress")
            self._demo_step = 1
        elif self._demo_step == 1 and n >= 28:
            img = self._render_3d_viewport()
            self._last_composited = img
            self._vp_photo = ImageTk.PhotoImage(img)
            self.vp_label.configure(image=self._vp_photo)
            img.save(self.demo_capture / "studio_viewport_stress.png")
            self._grab_full_window(self.demo_capture / "studio_full_stress.png")
            self._trigger_quick_load("right")
            self._set_view_mode("smooth")
            self._demo_step = 2
        elif self._demo_step == 2 and n >= 44:
            self._last_composited.save(self.demo_capture / "studio_viewport_asymmetric.png")
            self._grab_full_window(self.demo_capture / "studio_full_asymmetric.png")
            if self.replay_pairs:
                self.switch_tab("replay", auto_load=False)
                self._load_selected_replay()
                self.root.update()
                self._grab_full_window(self.demo_capture / "studio_full_replay.png")
            self.close()
            return True
        return False

    def _tick(self) -> None:
        now = perf_counter()
        dt = max(1e-4, now - self._last_tick)
        self._last_tick = now
        self._fps_ema = 0.88 * self._fps_ema + 0.12 * min(120.0, 1.0 / dt)

        if self._active_tab == "live":
            updated = self.session.advance(budget_sec=0.022)
            if updated:
                self._oc_times.append(perf_counter())
                self.geometry_dirty = True
                self.scene_dirty = True
                self._draw_convergence_chart()

            if self.view_mode == 'principal' and self.vein_future and self.vein_future.done():
                self.scene_dirty = True
            if self.scene_dirty or self.geometry_dirty:
                img = self._render_3d_viewport()
                self._last_composited = img
                self._vp_photo = ImageTk.PhotoImage(img)
                self.vp_label.configure(image=self._vp_photo)
                self.scene_dirty = False

            self._update_kpi_cards()
            if self._run_demo_capture_step():
                return

        self._loop_id = self.root.after(12, self._tick)

    def close(self) -> None:
        self.vein_worker.shutdown(wait=False, cancel_futures=True)
        self._pause_replay()
        if getattr(self, "_loop_id", None) is not None:
            try:
                self.root.after_cancel(self._loop_id)
            except tk.TclError:
                pass
            self._loop_id = None
        if getattr(self, "vk_win", None) is not None:
            try:
                self.vk_win.destroy()
            except Exception:
                pass
            self.vk_win = None
        self.root.destroy()


def run_studio(*, demo_capture: Path | None = None) -> None:
    """Initialize DPI-aware Chinese presentation studio and enter mainloop."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    config.init()
    ti.set_logging_level(ti.WARN)
    root = tk.Tk()
    ForceGrowStudio(root, demo_capture=demo_capture)
    root.mainloop()


if __name__ == "__main__":
    run_studio()
