"""A y-up perspective orbit camera and world-space rays for GGUI cursor input."""

from math import cos, exp, isfinite, pi, radians, sin, tan

import numpy as np
import taichi as ti


class OrbitCamera:
    """Orbit a world-space target using angles in radians and distance in grid units."""

    def __init__(
        self, target: tuple[float, float, float], dist: float, *, yaw: float = 0.35,
        pitch: float = 0.55, fov_deg: float = 45,
    ) -> None:
        center = tuple(map(float, target))
        if len(center) != 3 or not all(map(isfinite, (*center, yaw, pitch, dist, fov_deg))):
            raise ValueError("Camera parameters must be finite, with a three-dimensional target.")
        if dist <= 0 or not 0 < fov_deg < 180 or not -pi / 2 < pitch < pi / 2:
            raise ValueError("Invalid perspective camera distance, field of view, or pitch.")
        self._initial = (center, yaw, pitch, dist, fov_deg)
        self.reset()

    def reset(self) -> None:
        """Restore the construction pose and discard any unfinished drag."""
        self.target, self.yaw, self.pitch, self.dist, self.fov_deg = self._initial
        self._previous_cursor: tuple[float, float] | None = None

    def set_pose(
        self,
        *,
        yaw: float | None = None,
        pitch: float | None = None,
        dist: float | None = None,
        target: tuple[float, float, float] | None = None,
    ) -> None:
        """Jump to a preset camera orientation while respecting pitch and distance bounds."""
        limit = radians(89.5)
        if yaw is not None:
            self.yaw = float(yaw)
        if pitch is not None:
            self.pitch = float(np.clip(pitch, -limit, limit))
        if dist is not None and dist > 0:
            initial_distance = self._initial[3]
            self.dist = float(np.clip(dist, initial_distance / 20, initial_distance * 20))
        if target is not None and len(target) == 3:
            self.target = tuple(map(float, target))

    def orbit_by(self, dx: float, dy: float) -> None:
        """Rotate camera by normalized viewport deltas (dx right, dy up)."""
        limit = radians(89.5)
        self.yaw -= 2 * pi * dx
        self.pitch = float(np.clip(self.pitch - pi * dy, -limit, limit))

    def pan_by(self, dx: float, dy: float, aspect: float = 16 / 9) -> None:
        """Translate the look-at target parallel to the image plane."""
        _, right, up = self._basis()
        scale = 2.0 * self.dist * tan(radians(self.fov_deg) / 2)
        shift = -dx * scale * aspect * right - dy * scale * up
        self.target = tuple(np.asarray(self.target, dtype=float) + shift)

    def zoom_by(self, steps: float) -> None:
        """Zoom smoothly by wheel steps (>0 zooms in, <0 zooms out)."""
        initial_distance = self._initial[3]
        self.dist = float(
            np.clip(self.dist * exp(-steps * 0.12), initial_distance / 20, initial_distance * 20)
        )

    def update(self, window: ti.ui.Window, dt: float) -> None:
        """Read RMB to orbit, Z/X to zoom, and F to reset."""
        if window.is_pressed("f"):
            self.reset()
            return
        cursor = window.get_cursor_pos() if window.is_pressed(ti.ui.RMB) else None
        if cursor is not None and self._previous_cursor is not None:
            dx = cursor[0] - self._previous_cursor[0]
            dy = cursor[1] - self._previous_cursor[1]
            self.yaw -= 2 * pi * dx
            limit = radians(89.5)
            self.pitch = float(np.clip(self.pitch - pi * dy, -limit, limit))
        self._previous_cursor = cursor
        zoom = int(window.is_pressed("x")) - int(window.is_pressed("z"))
        initial_distance = self._initial[3]
        self.dist = float(np.clip(self.dist * exp(zoom * max(0, min(dt, 0.1)) * 1.8),
                                  initial_distance / 20, initial_distance * 20))

    def _basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        forward = -np.array([sin(self.yaw) * cos(self.pitch), sin(self.pitch),
                             cos(self.yaw) * cos(self.pitch)])
        right = np.array([cos(self.yaw), 0.0, -sin(self.yaw)])
        return forward, right, np.cross(right, forward)

    def apply(self, camera: ti.ui.Camera) -> None:
        """Set the GGUI view and vertical field of view for this frame."""
        forward, _, _ = self._basis()
        camera.position(*(self.target - self.dist * forward))
        camera.lookat(*self.target)
        camera.up(0, 1, 0)
        camera.fov(self.fov_deg)
        camera.z_near(self.dist * 0.001)
        camera.z_far(self.dist + 10 * self._initial[3])

    def screen_ray(
        self, cursor: tuple[float, float], viewport: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the eye and unit direction for normalized lower-left GGUI coordinates."""
        width, height = viewport
        x, y = cursor
        if min(width, height) <= 0 or not (isfinite(x) and isfinite(y)):
            raise ValueError("A ray needs finite cursor coordinates and a positive viewport.")
        forward, right, up = self._basis()
        half_height = tan(radians(self.fov_deg) / 2)
        direction = forward + half_height * ((2 * x - 1) * width / height * right + (2 * y - 1) * up)
        return self.target - self.dist * forward, direction / np.linalg.norm(direction)
