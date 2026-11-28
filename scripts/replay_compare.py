"""Replay two ForceGrow histories side by side or record a 20-second MP4."""

import argparse
from dataclasses import dataclass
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

from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes, TriangleSoup
from forcegrow.viz.colormap import stress_colors

WIDTH, HEIGHT = 1280, 520
FPS, SECONDS = 30, 20
_LABELS = {"bridge_a": "无航道约束", "bridge_b": "标准航道",
           "bridge_b_wide": "加宽航道", "cantilever": "悬臂梁",
           "deck_a": "上承式 · 无航道", "deck_b": "上承式 · 标准航道",
           "shelf_bracket": "书架托架", "stool": "凳子"}


@dataclass
class History:
    """Saved iteration values and the extracted surface of every saved state."""

    label: str
    shape: tuple[int, int, int]
    it: np.ndarray
    compliance: np.ndarray
    material: np.ndarray
    surfaces: list[TriangleSoup]
    stress: np.ndarray | None = None
    p95: np.ndarray | None = None

    @classmethod
    def load(cls, directory: Path, stress: bool = False) -> "History":
        """Extract each saved density once before opening the player."""
        info = json.loads((directory / "case.json").read_text(encoding="utf-8"))
        with np.load(directory / "history.npz", allow_pickle=False) as data:
            frames, it, c, vol = (data[key] for key in ("frames", "it", "c", "vol"))
            if stress and not {"stress", "stress_p95"} <= set(data.files):
                raise ValueError(f"{directory}: rerun scripts.run_case to record stress for --stress.")
            vm, p95 = (data["stress"], data["stress_p95"]) if stress else (None, None)
        shape = tuple(info["res"])
        if (frames.shape != (len(it), *shape) or frames.dtype != np.uint8 or not len(it)
                or it.ndim != 1 or it[0] != 0 or np.any(np.diff(it) <= 0)
                or c.shape != it.shape or vol.shape != it.shape):
            raise ValueError(f"Inconsistent replay history in {directory}")
        # Fixed solids contribute one unit per cell to every state. The final
        # design-volume reduction is f32, so recover the integral fixed count.
        if "final_material_volume" in info:
            fixed = round(info["final_material_volume"] - info["final_design_volume"])
        elif info["name"] == "cantilever":
            fixed = 0  # Original T3.6 files predate the material total.
        else:
            raise ValueError(f"Missing material total in {directory / 'case.json'}")
        field = ti.field(ti.f32, shape=shape)
        extractor = MarchingCubes(shape)
        surfaces = []
        for frame in frames:
            field.from_numpy(frame.astype(np.float32) / 255)
            surfaces.append(extractor.from_density(field))
        name = info["name"]
        label = _LABELS.get(name, name)
        if name in ("bridge_b", "bridge_b_wide", "deck_b"):
            left, right = (16, 80) if name == "bridge_b_wide" else (32, 64)
            width = round(right * info["scale"]) - round(left * info["scale"])
            label += f" · 宽 {width} 格"
        return cls(label, shape, it, c, vol + fixed, surfaces, vm, p95)

    def frame_at(self, iteration: int) -> int:
        """Hold the most recent saved state when the other case advances."""
        return int(np.searchsorted(self.it, iteration, side="right") - 1)


def _draw_surface(
    surface: TriangleSoup, offset: float, color: tuple, *,
    yaw_degrees: float = 12, pitch_degrees: float = 14,
) -> PolyCollection:
    # Shared orthographic view, with depth sorting for opaque triangle faces.
    x, y, z = surface.vertices.transpose(2, 0, 1)
    x = x + offset
    yaw, pitch = np.radians([yaw_degrees, pitch_degrees])
    side = x * np.cos(yaw) - z * np.sin(yaw)
    towards = x * np.sin(yaw) + z * np.cos(yaw)
    up = y * np.cos(pitch) - towards * np.sin(pitch)
    depth = y * np.sin(pitch) + towards * np.cos(pitch)
    order = np.argsort(depth.mean(axis=1))
    light = np.array([-0.32, 0.76, 0.57])
    shade = 0.52 + 0.48 * np.maximum(surface.normals @ light, 0)
    return PolyCollection(
        np.stack((side, up), axis=2)[order],
        facecolors=(shade[:, None] * color)[order], edgecolors="face",
        linewidths=0.22, antialiaseds=True,
    )


def render_frames(a: History, b: History) -> tuple[np.ndarray, list[bytes]]:
    """Cache display-ready frames so slider input never triggers a mesh draw."""
    timeline = np.union1d(a.it, b.it)
    mpl.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    background, ink, muted = "#f5f3ed", "#182b35", "#435e65"
    fig = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=background)
    canvas = FigureCanvasAgg(fig)
    fig.text(.045, .89, "ForceGrow   /   结构生长对照", fontsize=23, color=ink, weight="bold")
    step_text = fig.text(.955, .90, "", fontsize=14, ha="right", color=muted)
    colors = [(0.13, .55, .58), (.83, .44, .20)]
    width = max(a.shape[0], b.shape[0])
    shift = width * 1.15
    planes, costs, materials = [], [], []
    for i, h in enumerate((a, b)):
        left = .045 + .50 * i
        fig.text(left, .74, f"{'AB'[i]}   /   {h.label}", size=16, color=colors[i], weight="bold")
        costs.append(fig.text(left, .13, "", size=15, color=ink))
        materials.append(fig.text(left + .219, .13, "", size=15, color=ink))
        # Two equally sized crops of one world, with B translated along x.
        ax = fig.add_axes((.02 + .50 * i, .24, .46, .44))
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        xoffset = i * shift * np.cos(np.radians(12))
        yoffset = -i * shift * np.sin(np.radians(12)) * np.sin(np.radians(14))
        depth = max(a.shape[2], b.shape[2])
        left_margin = max(.08 * width, depth * np.sin(np.radians(12)) + .02 * width)
        bottom_margin = max(.13 * width, (depth + width * np.sin(np.radians(12)))
                            * np.sin(np.radians(14)) + .02 * width)
        ax.set_xlim(xoffset - left_margin, xoffset + 1.04 * width)
        ax.set_ylim(yoffset - bottom_margin, yoffset + max(a.shape[1], b.shape[1]) + .02 * width)
        planes.append(ax)
    track = fig.add_axes((.045, .057, .91, .007))
    track.set_xlim(0, 1)
    track.set_ylim(0, 1)
    track.set_axis_off()
    track.axhspan(0, 1, color="#d5dcd9")
    bar = track.barh(.5, 0, height=1, color="#216b70")[0]
    images = []
    for step in timeline:
        artists = []
        for i, h in enumerate((a, b)):
            j = h.frame_at(step)
            color = colors[i]
            if h.stress is not None:
                color = stress_colors(h.surfaces[j].vertices, h.stress[j], h.p95[j]).mean(axis=1)
                planes[i].set_title(f"Von Mises   ·   P95 {h.p95[j]:.3g}", color=muted, fontsize=10)
            artists.append(planes[i].add_collection(_draw_surface(h.surfaces[j], i * shift, color)))
            costs[i].set_text(f"柔度  {h.compliance[j]:.3f}")
            materials[i].set_text(f"总材料量  {h.material[j]:.2f}")
        step_text.set_text(f"迭代  {step:03d} / {timeline[-1]:03d}")
        bar.set_width(step / max(1, timeline[-1]))
        canvas.draw()
        images.append(np.asarray(canvas.buffer_rgba())[:, :, :3].tobytes())
        for artist in artists:
            artist.remove()
    return timeline, images


def _sample_index(elapsed: float, count: int) -> int:
    # Hold the final structure for the last 1.5 seconds of each pass.
    return round(np.clip(elapsed / (SECONDS - 1.5), 0, 1) * (count - 1))


class Player:
    """A native seek slider and timed play/pause control for cached RGB frames."""

    def __init__(self, root: tk.Tk, timeline: np.ndarray, images: list[bytes]) -> None:
        self.root, self.timeline, self.images = root, timeline, images
        self.index = -1
        self.started = None
        self.pending = None
        self.header = f"P6\n{WIDTH} {HEIGHT}\n255\n".encode()
        root.title("ForceGrow · 结构对照回放")
        self.view = ttk.Label(root)
        self.view.pack()
        controls = ttk.Frame(root, padding=(22, 8, 22, 14))
        controls.pack(fill="x")
        self.button = ttk.Button(controls, text="播放", command=self.toggle)
        self.button.pack(side="left")
        self.position = tk.IntVar(root, 0)
        self.slider = tk.Scale(controls, from_=0, to=len(images) - 1, orient="horizontal",
                               showvalue=False, variable=self.position, command=self._seek)
        self.slider.pack(side="left", fill="x", expand=True, padx=12)
        self.slider.bind("<ButtonPress-1>", lambda event: self.pause(), add="+")
        root.bind("<space>", lambda event: self.toggle())
        self.show(0)

    def show(self, index: int) -> None:
        """Present one cached frame and synchronize the slider."""
        if index != self.index:
            self.index = index
            self.photo = tk.PhotoImage(data=self.header + self.images[index], format="PPM")
            self.view.configure(image=self.photo)
            self.position.set(index)

    def _seek(self, value: str) -> None:
        self.show(int(float(value)))

    def pause(self) -> None:
        """Stop advancing and retain the displayed frame."""
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        self.started = None
        self.button.configure(text="播放")

    def toggle(self) -> None:
        """Toggle playback from the current position, restarting after the end."""
        if self.started is not None:
            self.pause()
            return
        if self.index == len(self.images) - 1:
            self.show(0)
        self.started = perf_counter() - self.index * (SECONDS - 1.5) / max(1, len(self.images) - 1)
        self.button.configure(text="暂停")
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
        player = Player(root, timeline, images)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        root.mainloop()


if __name__ == "__main__":
    main()
