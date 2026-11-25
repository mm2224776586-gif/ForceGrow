"""Show a cantilever growing in GGUI while CUDA solves it in batches."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import taichi as ti

from cases.cantilever import create_optimizer
from forcegrow import config
from scripts.ggui_demo import _orbit_camera


@ti.kernel
def _pack_particles(
    density: ti.template(), positions: ti.template(), count: ti.template(),
    center: ti.types.vector(3, ti.f32), scale: ti.f32,
):
    count[None] = 0
    for cell in ti.grouped(density):
        if density[cell] > 0.5:
            index = ti.atomic_add(count[None], 1)
            positions[index] = (ti.cast(cell, ti.f32) + 0.5 - center) * scale


def _box_edges(extent: np.ndarray) -> np.ndarray:
    corners = np.array(list(product((-0.5, 0.5), repeat=3)), dtype=np.float32)
    edges = [(node, node ^ bit) for node in range(8) for bit in (1, 2, 4) if node & bit == 0]
    return (corners[np.asarray(edges).ravel()] * extent).astype(np.float32)


def main() -> None:
    """Run the demonstration or capture representative frames offscreen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="Save milestone frames from an offscreen run.")
    args = parser.parse_args()
    if args.capture is not None:
        args.capture.mkdir(parents=True, exist_ok=True)

    config.init()
    optimizer = create_optimizer()
    grid = optimizer.grid
    extent = np.array(grid.element_shape, dtype=np.float32)
    scale = 1.0 / max(grid.element_shape)
    wire_vertices = _box_edges(extent * scale)
    wire = ti.Vector.field(3, dtype=ti.f32, shape=len(wire_vertices))
    wire.from_numpy(wire_vertices)
    centers = ti.Vector.field(3, dtype=ti.f32, shape=int(extent.prod()))
    count = ti.field(dtype=ti.i32, shape=())
    center = extent * 0.5

    window = ti.ui.Window(
        "ForceGrow Cantilever - Left/Right to orbit", (960, 540),
        vsync=args.capture is None, show_window=args.capture is None,
    )
    canvas = window.get_canvas()
    scene = window.get_scene()
    gui = window.get_gui()
    camera = ti.ui.Camera()
    camera.up(0, 1, 0)
    camera.fov(38)
    yaw = 0.22
    particle_count = 0
    stats = None
    pending = None
    frames = 0
    started = perf_counter()

    try:
        while window.running:
            if window.is_pressed(ti.ui.LEFT):
                yaw -= 0.025
            if window.is_pressed(ti.ui.RIGHT):
                yaw += 0.025
            _orbit_camera(camera, yaw, radius=1.34, height=0.33)

            accepted = None
            if not optimizer.done and frames > 0:
                if pending is None:
                    pending = optimizer.step_in_batches(20)
                accepted = next(pending)
                if accepted is not None:
                    stats = accepted
                    pending = None
                    _pack_particles(grid.rho_phys, centers, count, center, scale)
                    particle_count = count[None]

            iteration = 0 if stats is None else stats.it
            running_fps = frames / max(perf_counter() - started, 1e-9)
            scene.set_camera(camera)
            scene.ambient_light((0.43, 0.49, 0.58))
            scene.point_light((0.4, 0.8, 0.7), (0.65, 0.77, 0.9))
            scene.lines(wire, width=1.25, color=(0.31, 0.39, 0.52))
            if particle_count:
                scene.particles(
                    centers, radius=0.52 * scale, color=(0.31, 0.73, 0.99),
                    index_count=particle_count,
                )
            canvas.set_background_color((0.06, 0.085, 0.12))
            canvas.scene(scene)
            with gui.sub_window("Cantilever", 0.025, 0.045, 0.25, 0.18) as status:
                status.text(f"Iteration {iteration} / {optimizer.max_iter}")
                status.text(f"Visible cells: {particle_count}")
                status.text(f"Average FPS: {running_fps:.1f}")

            if args.capture is None:
                window.show()
            elif frames == 0 or (accepted is not None and (iteration in (5, 25) or optimizer.done)):
                picture = args.capture / f"step_{iteration:03d}.png"
                window.save_image(str(picture))
                print(f"Saved {picture}: {particle_count} visible cells", flush=True)
            else:
                window.get_image_buffer_as_numpy()
            frames += 1

            if accepted is not None and optimizer.done:
                elapsed = perf_counter() - started
                print(
                    f"Completed {iteration} iterations in {elapsed:.2f} s; "
                    f"{frames} frames, {frames / elapsed:.2f} FPS, "
                    f"{iteration / elapsed:.2f} optimization steps/s.",
                    flush=True,
                )
                if args.capture is not None:
                    break
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
