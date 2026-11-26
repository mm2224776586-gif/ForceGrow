"""Inspect orbit controls and screen rays on a known 48 by 32 cell plane."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from matplotlib.image import imread
import numpy as np
import taichi as ti

from forcegrow import config
from forcegrow.ui.camera_ray import OrbitCamera


def _plane_hit(ray: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    origin, direction = ray
    if abs(direction[1]) < 1e-10:
        return None
    t = -origin[1] / direction[1]
    point = origin + t * direction
    if t <= 0 or abs(point[0]) > 24 or abs(point[2]) > 16:
        return None
    return point


class _CalibrationScene:
    def __init__(self, window: ti.ui.Window) -> None:
        self.window = window
        self.canvas = window.get_canvas()
        self.scene = window.get_scene()
        self.camera = ti.ui.Camera()
        segments = [((x, 0, -16), (x, 0, 16)) for x in range(-24, 25, 2)]
        segments += [((-24, 0, z), (24, 0, z)) for z in range(-16, 17, 2)]
        self.grid = ti.Vector.field(3, ti.f32, shape=len(segments) * 2)
        self.grid.from_numpy(np.array(segments, np.float32).reshape(-1, 3))
        self.marker = ti.Vector.field(3, ti.f32, shape=1)

    def draw(self, orbit: OrbitCamera, point: np.ndarray | None) -> None:
        orbit.apply(self.camera)
        self.scene.set_camera(self.camera)
        self.scene.ambient_light((1, 1, 1))
        self.scene.lines(self.grid, width=1, color=(0.25, 0.45, 0.50))
        if point is not None:
            self.marker[0] = point
            self.scene.particles(self.marker, radius=0.32, color=(1, 0.23, 0.07))
        self.canvas.set_background_color((0.055, 0.085, 0.105))
        self.canvas.scene(self.scene)


def _marker_pixel(window: ti.ui.Window, path: Path) -> np.ndarray:
    window.save_image(str(path))
    image = imread(path)
    red = (image[:, :, 0] > 0.6) & (image[:, :, 1] < 0.45)
    rows, cols = np.nonzero(red)
    if not len(rows):
        raise AssertionError("Expected a visible calibration marker.")
    # PNG rows start at the top. Use the centers of the covered pixels.
    return np.array([cols.mean() + 0.5, image.shape[0] - rows.mean() - 0.5])


def _verify(scene: _CalibrationScene, shape: tuple[int, int], out: Path) -> None:
    max_cells, max_pixels = 0.0, 0.0
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        image = Path(temp) / "marker.png"
        for orbit in (OrbitCamera((0, 0, 0), 64, pitch=0.8),
                      OrbitCamera((3, 0, -1), 60, yaw=-0.6, pitch=1.05, fov_deg=52)):
            for x in (-14, 0, 16):
                for z in (-9, 0, 8):
                    target = np.array([x, 0, z], dtype=float)
                    scene.draw(orbit, target)
                    pixel = _marker_pixel(scene.window, image)
                    hit = _plane_hit(orbit.screen_ray(pixel / shape, shape))
                    if hit is None:
                        raise AssertionError(f"Ray missed calibration point {target}.")
                    scene.draw(orbit, hit)
                    actual = _marker_pixel(scene.window, image)
                    max_cells = max(max_cells, float(np.linalg.norm(hit - target)))
                    max_pixels = max(max_pixels, float(np.linalg.norm(actual - pixel)))
        (out / f"camera_{shape[0]}x{shape[1]}.png").write_bytes(image.read_bytes())
    print(f"{shape}: 18 rendered picks, max world error {max_cells:.4f} cells, "
          f"max marker error {max_pixels:.3f} px.", flush=True)
    if max_cells > 1:
        raise AssertionError("Picking exceeded one grid cell.")


def main() -> None:
    """Run the mouse-driven plane demo or verify known points by PNG readback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Run render checks and save sample frames.")
    args = parser.parse_args()
    config.init()
    for shape in ([(960, 540), (600, 720)] if args.verify else [(960, 540)]):
        window = ti.ui.Window("ForceGrow camera | RMB orbit, Z/X zoom, F reset",
                              shape, show_window=args.verify is None, vsync=args.verify is None)
        try:
            scene = _CalibrationScene(window)
            if args.verify:
                _verify(scene, shape, args.verify)
                continue
            orbit = OrbitCamera((0, 0, 0), 64, pitch=0.8)
            previous = perf_counter()
            while window.running:
                now = perf_counter()
                orbit.update(window, now - previous)
                previous = now
                ray = orbit.screen_ray(window.get_cursor_pos(), window.get_window_shape())
                scene.draw(orbit, _plane_hit(ray))
                window.show()
        finally:
            window.destroy()


if __name__ == "__main__":
    main()
