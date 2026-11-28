"""Replay two ForceGrow histories side by side with clear annotations or record an MP4."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import tkinter as tk
from tkinter import ttk

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
import numpy as np
import taichi as ti

from cases import bridge, bridge_deck, cantilever, shelf_bracket, stool
from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes, TriangleSoup
from forcegrow.geom.mesh_post import fixed_vertex_mask, taubin_smooth, vertex_normals, weld
from forcegrow.geom.sdf import SDF
from forcegrow.viz.colormap import colorbar_strip, stress_colors

WIDTH, HEIGHT = 1280, 560
FPS, SECONDS = 30, 20
_LABELS = {
    "bridge_a": "自由空间 · 无航道约束",
    "bridge_b": "自由空间 · 标准通航道",
    "bridge_b_wide": "自由空间 · 加宽通航道",
    "bridge_c": "偏心荷载对照桥",
    "cantilever": "三维悬臂梁",
    "deck_a": "上承式限高桥 · 无航道",
    "deck_b": "上承式限高桥 · 含通航道",
    "shelf_bracket": "墙面书架托架",
    "stool": "四足仿生方凳",
}
_CASE_BUILDERS = {
    "bridge_a": bridge.build_a,
    "bridge_b": bridge.build_b,
    "bridge_b_wide": bridge.build_wide,
    "bridge_c": bridge.build_c,
    "cantilever": cantilever.build,
    "deck_a": bridge_deck.build_a,
    "deck_b": bridge_deck.build_b,
    "shelf_bracket": shelf_bracket.build,
    "stool": stool.build,
}


@dataclass
class History:
    """Saved iteration values and extracted smooth surfaces of every saved state."""

    label: str
    shape: tuple[int, int, int]
    it: np.ndarray
    compliance: np.ndarray
    material: np.ndarray
    surfaces: list[TriangleSoup]
    densities: np.ndarray | None = None
    stress: np.ndarray | None = None
    p95: np.ndarray | None = None
    solid_sdfs: list[SDF] = field(default_factory=list)
    channel_box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None

    @classmethod
    def load(cls, directory: Path, stress: bool = False) -> "History":
        """Extract each saved density once before opening the player."""
        info = json.loads((directory / "case.json").read_text(encoding="utf-8"))
        with np.load(directory / "history.npz", allow_pickle=False) as data:
            frames = data["frames"].copy()
            it, c, vol = (data[key].copy() for key in ("frames", "it", "c", "vol")[1:])
            if stress and not {"stress", "stress_p95"} <= set(data.files):
                raise ValueError(f"{directory}: rerun scripts.run_case to record stress for --stress.")
            vm, p95 = (data["stress"].copy(), data["stress_p95"].copy()) if stress else (None, None)
        shape = tuple(info["res"])
        if (frames.shape != (len(it), *shape) or frames.dtype != np.uint8 or not len(it)
                or it.ndim != 1 or it[0] != 0 or np.any(np.diff(it) <= 0)
                or c.shape != it.shape or vol.shape != it.shape):
            raise ValueError(f"Inconsistent replay history in {directory}")
        if "final_material_volume" in info:
            fixed = round(info["final_material_volume"] - info["final_design_volume"])
        elif info["name"] == "cantilever":
            fixed = 0
        else:
            raise ValueError(f"Missing material total in {directory / 'case.json'}")

        name = info["name"]
        scale = float(info.get("scale", 1.0))
        solid_sdfs: list[SDF] = []
        if name in _CASE_BUILDERS:
            try:
                built = _CASE_BUILDERS[name](scale)
                if built.res == shape:
                    solid_sdfs = list(built.solid)
            except Exception:
                solid_sdfs = []

        channel_box = None
        if name in ("bridge_b", "bridge_b_wide", "deck_b"):
            left, right = (16, 80) if name == "bridge_b_wide" else (32, 64)
            x0, x1 = round(left * scale), round(right * scale)
            y1 = round(12 * scale)
            channel_box = ((float(x0), 0.0, 0.0), (float(x1), float(y1), float(shape[2])))

        field_ti = ti.field(ti.f32, shape=shape)
        extractor = MarchingCubes(shape)
        surfaces = []
        for raw_frame in frames:
            field_ti.from_numpy(raw_frame.astype(np.float32) / 255.0)
            surfaces.append(extractor.from_density(field_ti))

        label = _LABELS.get(name, name)
        if channel_box is not None:
            width = int(round(channel_box[1][0] - channel_box[0][0]))
            label += f"（禁空宽 {width} 格）"
        return cls(
            label, shape, it, c, vol + fixed, surfaces, frames, vm, p95, solid_sdfs, channel_box,
        )

    def frame_at(self, iteration: int) -> int:
        """Hold the most recent saved state when the other case advances."""
        return int(np.searchsorted(self.it, iteration, side="right") - 1)


def _project_points(
    pts: np.ndarray, offset: float, *, yaw_degrees: float = 13.0, pitch_degrees: float = 14.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = pts[..., 0] + offset
    y = pts[..., 1]
    z = pts[..., 2]
    yaw, pitch = np.radians([yaw_degrees, pitch_degrees])
    side = x * np.cos(yaw) - z * np.sin(yaw)
    towards = x * np.sin(yaw) + z * np.cos(yaw)
    up = y * np.cos(pitch) - towards * np.sin(pitch)
    depth = y * np.sin(pitch) + towards * np.cos(pitch)
    return side, up, depth


def _draw_channel_wireframe(
    ax: mpl.axes.Axes,
    box_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    offset: float,
) -> list[mpl.artist.Artist]:
    """Project the 3D forbidden navigation channel box onto the orthographic axes."""
    (x0, y0, z0), (x1, y1, z1) = box_bounds
    corners = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float32)
    sx, sy, _ = _project_points(corners, offset)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    artists: list[mpl.artist.Artist] = []
    # Front face shaded tint
    poly = ax.fill(
        [sx[4], sx[5], sx[6], sx[7]],
        [sy[4], sy[5], sy[6], sy[7]],
        facecolor="#F59E0B",
        alpha=0.10,
        edgecolor="none",
        zorder=1,
    )
    artists.extend(poly)
    for a_idx, b_idx in edges:
        line, = ax.plot(
            [sx[a_idx], sx[b_idx]],
            [sy[a_idx], sy[b_idx]],
            color="#D97706",
            linestyle="--",
            linewidth=0.95,
            alpha=0.78,
            zorder=4,
        )
        artists.append(line)
    cx = float(0.5 * (sx[4] + sx[5]))
    cy = float(0.5 * (sy[4] + sy[6]))
    txt = ax.text(
        cx, cy, "通航禁空区", color="#B45309", fontsize=8.5, weight="bold",
        ha="center", va="center",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FEF3C7", "edgecolor": "#F59E0B", "alpha": 0.88},
        zorder=5,
    )
    artists.append(txt)
    return artists


def _draw_surface(
    surface: TriangleSoup,
    offset: float,
    base_color: tuple[float, float, float],
    *,
    solid_sdfs: list[SDF] | None = None,
    stress_data: tuple[np.ndarray, float, np.ndarray | None] | None = None,
) -> PolyCollection:
    """Fast vectorized orthographic projection with passive-deck & smooth stress coloring."""
    if not len(surface.vertices):
        return PolyCollection([], facecolors=[], edgecolors="none")
    yaw, pitch = np.radians([13.0, 14.0])
    view_vec = np.array(
        [np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], dtype=np.float32,
    )
    front = (surface.normals @ view_vec) >= -0.08
    verts = surface.vertices[front] if np.any(front) else surface.vertices
    norms = surface.normals[front] if np.any(front) else surface.normals
    centers = verts.mean(axis=1)
    locked = fixed_vertex_mask(centers, solid_sdfs or (), h=1.05)

    if stress_data is not None:
        vm, upper, rho_u8 = stress_data
        rho_f = rho_u8.astype(np.float32) / 255.0 if rho_u8 is not None else None
        face_base = stress_colors(centers, vm, upper, smooth=True, density=rho_f, cmap="turbo")
    else:
        face_base = np.broadcast_to(base_color, (len(centers), 3)).astype(np.float32).copy()
    if np.any(locked):
        face_base[locked] = (0.64, 0.67, 0.71)

    side, up, depth = _project_points(verts, offset)
    order = np.argsort(depth.mean(axis=1))
    key_light = np.array([-0.34, 0.76, 0.55], dtype=np.float32)
    fill_light = np.array([0.45, -0.25, 0.85], dtype=np.float32)
    shade = (
        0.48
        + 0.42 * np.maximum(norms @ key_light, 0.0)
        + 0.12 * np.maximum(norms @ fill_light, 0.0)
    )
    shaded = np.clip(shade[:, None] * face_base, 0.0, 1.0)
    return PolyCollection(
        np.stack((side, up), axis=2)[order],
        facecolors=shaded[order],
        edgecolors=shaded[order],
        linewidths=0.18,
        antialiaseds=True,
        zorder=3,
    )


def render_frames(a: History, b: History) -> tuple[np.ndarray, list[bytes]]:
    """Cache display-ready RGB frames with channel guides, colorbar, and dual convergence curve."""
    timeline = np.union1d(a.it, b.it)
    mpl.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    background, ink, muted = "#F5F3ED", "#152232", "#475569"
    fig = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=background)
    canvas = FigureCanvasAgg(fig)

    has_stress = a.stress is not None or b.stress is not None
    fig.text(0.038, 0.915, "ForceGrow  ·  三维结构拓扑生长双方案对照", fontsize=20, color=ink, weight="bold")
    fig.text(
        0.038, 0.872,
        "灰色部件：不可侵蚀保留桥面   |   彩色部件：等材料预算下自动演化的承重骨架（柔度 C 越小代表整体刚度越高）",
        fontsize=9.5, color=muted,
    )
    step_text = fig.text(0.962, 0.915, "", fontsize=13.5, ha="right", color="#0F766E", weight="bold")

    if has_stress:
        cb_ax = fig.add_axes((0.66, 0.865, 0.18, 0.022))
        cb_ax.imshow(colorbar_strip(220, 14, "turbo"), aspect="auto")
        cb_ax.set_xticks([])
        cb_ax.set_yticks([])
        fig.text(0.655, 0.876, "低应力 0", fontsize=8.5, color=muted, ha="right", va="center")
        fig.text(0.845, 0.876, "高应力峰值 (≥P95)", fontsize=8.5, color="#B91C1C", ha="left", va="center", weight="bold")

    colors = [(0.09, 0.53, 0.60), (0.83, 0.42, 0.16)]
    width = max(a.shape[0], b.shape[0])
    shift = width * 1.15
    planes, metric_boxes = [], []

    for i, h in enumerate((a, b)):
        left = 0.038 + 0.485 * i
        badge_col = "#0F766E" if i == 0 else "#C2410C"
        fig.text(left, 0.805, f"方案 {'AB'[i]}  ·  {h.label}", size=14, color=badge_col, weight="bold")
        metric_boxes.append(
            fig.text(
                left, 0.215, "", size=11.5, color=ink, weight="bold",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1"},
            )
        )
        ax = fig.add_axes((0.025 + 0.485 * i, 0.285, 0.455, 0.49))
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        xoffset = i * shift * np.cos(np.radians(13.0))
        yoffset = -i * shift * np.sin(np.radians(13.0)) * np.sin(np.radians(14.0))
        depth = max(a.shape[2], b.shape[2])
        left_margin = max(0.08 * width, depth * np.sin(np.radians(13.0)) + 0.02 * width)
        bottom_margin = max(
            0.13 * width, (depth + width * np.sin(np.radians(13.0))) * np.sin(np.radians(14.0)) + 0.02 * width,
        )
        ax.set_xlim(xoffset - left_margin, xoffset + 1.04 * width)
        ax.set_ylim(yoffset - bottom_margin, yoffset + max(a.shape[1], b.shape[1]) + 0.04 * width)
        if h.channel_box is not None:
            _draw_channel_wireframe(ax, h.channel_box, i * shift)
        planes.append(ax)

    # Dual compliance convergence mini-chart along bottom
    curve_ax = fig.add_axes((0.065, 0.065, 0.895, 0.105), facecolor="#FFFFFF")
    for spine in ("top", "right"):
        curve_ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        curve_ax.spines[spine].set_color("#CBD5E1")
    curve_ax.tick_params(colors=muted, labelsize=8)
    max_step = max(1, int(timeline[-1]))
    curve_ax.set_xlim(0, max_step)
    all_c = np.concatenate([a.compliance, b.compliance])
    c_min = float(np.min(all_c))
    c_hi = float(np.percentile(all_c, 92)) * 1.48 if len(all_c) > 4 else float(np.max(all_c)) * 1.25
    c_hi = max(c_min + 0.5, c_hi)
    curve_ax.set_ylim(c_min * 0.92, c_hi)
    curve_ax.set_ylabel("柔度 C", fontsize=8.5, color=muted)
    curve_ax.plot(a.it, np.minimum(a.compliance, c_hi), color="#0F766E", lw=1.6, label=f"A: {a.label}")
    curve_ax.plot(b.it, np.minimum(b.compliance, c_hi), color="#C2410C", lw=1.6, label=f"B: {b.label}")
    cursor_line = curve_ax.axvline(0, color="#1E293B", linestyle="--", lw=1.1)
    dot_a, = curve_ax.plot([0], [min(float(a.compliance[0]), c_hi)], "o", color="#0F766E", ms=5)
    dot_b, = curve_ax.plot([0], [min(float(b.compliance[0]), c_hi)], "o", color="#C2410C", ms=5)
    curve_ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=2)

    images = []
    for step in timeline:
        artists = []
        for i, h in enumerate((a, b)):
            j = h.frame_at(step)
            s_tuple = None
            if h.stress is not None and h.p95 is not None:
                rho_u8 = h.densities[j] if h.densities is not None else None
                s_tuple = (h.stress[j], float(h.p95[j]), rho_u8)
                planes[i].set_title(
                    f"等效应力云图  ·  95%分位阈值 P95 = {h.p95[j]:.3g}",
                    color="#B91C1C", fontsize=9.5, pad=2,
                )
            coll = _draw_surface(
                h.surfaces[j], i * shift, colors[i], solid_sdfs=h.solid_sdfs, stress_data=s_tuple,
            )
            artists.append(planes[i].add_collection(coll))
            metric_boxes[i].set_text(
                f"结构柔度 C = {h.compliance[j]:.3f}     |     总材料体积 = {h.material[j]:.1f} 格"
            )
        ja, jb = a.frame_at(step), b.frame_at(step)
        cursor_line.set_xdata([step, step])
        dot_a.set_data([a.it[ja]], [min(float(a.compliance[ja]), c_hi)])
        dot_b.set_data([b.it[jb]], [min(float(b.compliance[jb]), c_hi)])
        step_text.set_text(f"演化进度：第 {int(step):03d} / {int(timeline[-1]):03d} 步")
        canvas.draw()
        images.append(np.asarray(canvas.buffer_rgba())[:, :, :3].tobytes())
        for artist in artists:
            artist.remove()
    return timeline, images


def _sample_index(elapsed: float, count: int) -> int:
    return round(np.clip(elapsed / (SECONDS - 1.5), 0, 1) * (count - 1))


class Player:
    """Native seek slider and playback controls for cached comparison frames."""

    def __init__(self, root: tk.Tk, timeline: np.ndarray, images: list[bytes]) -> None:
        self.root, self.timeline, self.images = root, timeline, images
        self.index = -1
        self.started = None
        self.pending = None
        self.header = f"P6\n{WIDTH} {HEIGHT}\n255\n".encode()
        root.title("ForceGrow · 双方案拓扑生长对照回放器")
        root.configure(bg="#EEF1F5")
        self.view = ttk.Label(root)
        self.view.pack(padx=8, pady=(8, 4))
        controls = ttk.Frame(root, padding=(18, 6, 18, 12))
        controls.pack(fill="x")
        self.button = ttk.Button(controls, text="▶ 播放", command=self.toggle)
        self.button.pack(side="left")
        ttk.Button(
            controls, text="⏮ 首帧", command=lambda: self._step_to(0),
        ).pack(side="left", padx=(6, 2))
        ttk.Button(
            controls, text="◀", width=3, command=lambda: self._step_to(self.index - 1),
        ).pack(side="left", padx=2)
        ttk.Button(
            controls, text="▶", width=3, command=lambda: self._step_to(self.index + 1),
        ).pack(side="left", padx=2)
        ttk.Button(
            controls, text="末帧 ⏭", command=lambda: self._step_to(len(images) - 1),
        ).pack(side="left", padx=(2, 8))
        self.position = tk.IntVar(root, 0)
        self.slider = tk.Scale(
            controls, from_=0, to=len(images) - 1, orient="horizontal",
            showvalue=False, variable=self.position, command=self._seek,
            bg="#EEF1F5", highlightthickness=0,
        )
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.slider.bind("<ButtonPress-1>", lambda event: self.pause(), add="+")
        self.step_label = ttk.Label(controls, text="")
        self.step_label.pack(side="right", padx=(6, 0))
        root.bind("<space>", lambda event: self.toggle())
        self.show(0)

    def _step_to(self, idx: int) -> None:
        self.pause()
        self.show(int(np.clip(idx, 0, len(self.images) - 1)))

    def show(self, index: int) -> None:
        """Present one cached frame and synchronize the slider."""
        if index != self.index:
            self.index = index
            self.photo = tk.PhotoImage(data=self.header + self.images[index], format="PPM")
            self.view.configure(image=self.photo)
            self.position.set(index)
            if len(self.timeline):
                self.step_label.configure(
                    text=f"第 {int(self.timeline[index]):03d} / {int(self.timeline[-1]):03d} 步",
                )

    def _seek(self, value: str) -> None:
        self.show(int(float(value)))

    def pause(self) -> None:
        """Stop advancing and retain the displayed frame."""
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        self.started = None
        self.button.configure(text="▶ 播放")

    def toggle(self) -> None:
        """Toggle playback from the current position, restarting after the end."""
        if self.started is not None:
            self.pause()
            return
        if self.index == len(self.images) - 1:
            self.show(0)
        self.started = perf_counter() - self.index * (SECONDS - 1.5) / max(1, len(self.images) - 1)
        self.button.configure(text="⏸ 暂停")
        self._tick()

    def _tick(self) -> None:
        self.pending = None
        elapsed = perf_counter() - self.started
        self.show(_sample_index(elapsed, len(self.images)))
        if elapsed >= SECONDS:
            self.pause()
        else:
            self.pending = self.root.after(30, self._tick)


def record(images: list[bytes], output: Path, ffmpeg: str) -> None:
    """Encode the same cached frames shown by the player as a 20-second H.264 clip."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        clip = Path(tmp) / "sample.mp4"
        command = [ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for n in range(FPS * SECONDS):
                    stream.write(images[_sample_index(n / FPS, len(images))])
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the replay.")
        clip.replace(output)


def main() -> None:
    """Open a replay or export the presentation with --record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--record", type=Path, metavar="MP4")
    parser.add_argument("--stress", action="store_true", help="Color by each saved state's von Mises stress.")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable for --record.")
    args = parser.parse_args()
    if args.record and not shutil.which(args.ffmpeg):
        parser.error("Recording needs FFmpeg on PATH or --ffmpeg PATH.")
    config.init()
    started = perf_counter()
    timeline, images = render_frames(History.load(args.left, args.stress), History.load(args.right, args.stress))
    print(f"Cached {len(images)} display frames in {perf_counter() - started:.2f} s.", flush=True)
    if args.record:
        record(images, args.record, args.ffmpeg)
    else:
        root = tk.Tk()
        Player(root, timeline, images)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        root.mainloop()


if __name__ == "__main__":
    main()
