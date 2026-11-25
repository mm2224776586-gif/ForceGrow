"""Render a minimal GGUI scene with a cube and a ring of particles."""

import argparse
import math
from pathlib import Path

import numpy as np
import taichi as ti

from forcegrow import config


def _cube_triangles() -> np.ndarray:
    corners = 0.6 * np.array(
        [
            (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
            (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
        ],
        dtype=np.float32,
    )
    triangles = np.array(
        [
            (0, 2, 1), (0, 3, 2),  # -Z
            (4, 5, 6), (4, 6, 7),  # +Z
            (0, 4, 7), (0, 7, 3),  # -X
            (1, 2, 6), (1, 6, 5),  # +X
            (0, 1, 5), (0, 5, 4),  # -Y
            (3, 7, 6), (3, 6, 2),  # +Y
        ]
    )
    return corners[triangles.ravel()]


def _orbit_camera(
    camera: ti.ui.Camera, yaw: float, radius: float = 3.2, height: float = 1.75
) -> None:
    camera.position(radius * math.sin(yaw), height, radius * math.cos(yaw))
    camera.lookat(0.0, 0.0, 0.0)


def main() -> None:
    """Open the demo window or save one frame with the screenshot option."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", type=Path, help="Save one frame without opening a visible window.")
    args = parser.parse_args()

    config.init()
    vertex_positions = _cube_triangles()
    cube = ti.Vector.field(3, dtype=config.real, shape=len(vertex_positions))
    cube.from_numpy(vertex_positions)
    triangles = vertex_positions.reshape(-1, 3, 3)
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    normals = ti.Vector.field(3, dtype=config.real, shape=cube.shape)
    normals.from_numpy(np.repeat(face_normals, 3, axis=0))
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    particle_positions = np.column_stack(
        (1.05 * np.cos(angles), np.full_like(angles, 0.18), 1.05 * np.sin(angles))
    ).astype(np.float32)
    particles = ti.Vector.field(3, dtype=config.real, shape=len(particle_positions))
    particles.from_numpy(particle_positions)

    window = ti.ui.Window(
        "ForceGrow GGUI - Left/Right to orbit",
        (960, 640),
        vsync=True,
        show_window=args.screenshot is None,
    )
    canvas = window.get_canvas()
    scene = window.get_scene()
    camera = ti.ui.Camera()
    camera.up(0.0, 1.0, 0.0)
    yaw = math.radians(35)

    while window.running:
        if window.is_pressed(ti.ui.LEFT):
            yaw -= 0.025
        if window.is_pressed(ti.ui.RIGHT):
            yaw += 0.025
        _orbit_camera(camera, yaw)

        scene.set_camera(camera)
        scene.ambient_light((0.40, 0.44, 0.52))
        scene.point_light(pos=(2.4, 3.0, 2.8), color=(0.80, 0.78, 0.70))
        scene.mesh(cube, normals=normals, color=(0.22, 0.57, 0.82), vertex_count=cube.shape[0])
        scene.particles(particles, radius=0.075, color=(0.98, 0.57, 0.22))
        canvas.set_background_color((0.09, 0.12, 0.17))
        canvas.scene(scene)

        if args.screenshot is not None:
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            window.save_image(str(args.screenshot))
            break
        window.show()


if __name__ == "__main__":
    main()
