"""Interactive bridge optimization with bounded PCG batches and live surface display."""

import argparse
from enum import Enum, auto
from math import ceil, hypot
from pathlib import Path
from time import perf_counter

import numpy as np
import taichi as ti

from cases.bridge import interactive_bridge
from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes
from forcegrow.opt.simp import Optimizer
from forcegrow.ui.camera_ray import OrbitCamera
from forcegrow.ui.picking import pick
from forcegrow.ui.tools import DraggableLoad, SupportBrush

_PANEL = (.02, .03, .29, .38)
_LOAD_PANEL = (.66, .03, .32, .23)


class State(Enum):
    """Whether the current equilibrium system is suspended, stale, or active."""

    PAUSED = auto()
    DIRTY = auto()
    SOLVING = auto()


class BridgeSession:
    """Own the interactive solve and retain its partial PCG state while paused."""

    def __init__(self) -> None:
        self.case = interactive_bridge()
        self.optimizer = Optimizer.from_case(self.case)
        self.grid = self.optimizer.grid
        self.initial_density = self.grid.rho.to_numpy()
        self.initial_free = self.grid.free.to_numpy()
        self.brush = SupportBrush(self.grid)
        self.load = DraggableLoad(self.grid)
        self.pcg = self.optimizer.pcg
        self.pcg.emin, self.pcg.tol, self.pcg.max_iter = 1e-4, 1e-3, 300
        self.state = State.DIRTY
        self.resume_state = State.DIRTY
        self.elapsed_fem = 0.0
        self.start_needed = True

    def toggle(self) -> None:
        """Suspend or resume the same iteration."""
        if self.state == State.PAUSED:
            self.state = self.resume_state
        else:
            self.resume_state, self.state = self.state, State.PAUSED

    def reset(self) -> None:
        """Restore uniform design and displacement and restart from the case boundaries."""
        self.grid.rho.from_numpy(self.initial_density)
        self.optimizer.density_filter.apply()
        self.grid.u.fill(0)
        self.grid.free.from_numpy(self.initial_free)
        self.brush.count = self.brush.refresh()
        self.brush.stable = True
        self.load.reset()
        self.optimizer.history.clear()
        self.state = State.DIRTY

    def brush_ray(self, origin: np.ndarray, direction: np.ndarray, *, erase: bool = False) -> int:
        """Apply one picked stamp, invalidating only a changed equilibrium system."""
        hit = pick(self.grid.rho_phys, self.grid.mask, origin, direction)
        if hit is None:
            return 0
        changed = self.brush.stamp(hit.point, erase)
        if changed:
            self._invalidate()
        return changed

    def _invalidate(self) -> None:
        if self.state == State.PAUSED:
            self.resume_state = State.DIRTY
        else:
            self.state = State.DIRTY

    def load_ray(self, origin: np.ndarray, direction: np.ndarray) -> None:
        """Move the load to a picked surface, retaining the current design and displacement."""
        hit = pick(self.grid.rho_phys, self.grid.mask, origin, direction)
        if hit is not None and self.load.move(hit.point, hit.normal):
            self._invalidate()

    def configure_load(self, magnitude: float, direction: str) -> None:
        """Restart equilibrium if the load vector changed."""
        if self.load.configure(magnitude, direction):
            self._invalidate()

    def advance(self) -> bool:
        """Spend up to a 25 ms batch budget and report whether the surface changed."""
        if self.state == State.PAUSED or not self.brush.stable:
            return False
        start = perf_counter()
        if self.state == State.DIRTY:
            self.optimizer.move = 0.2
            self.start_needed = True
            self.state = State.SOLVING
        if self.start_needed:
            self.pcg.start()
            self.elapsed_fem = 0.0
            self.start_needed = False
        while not self.pcg.converged and self.pcg.iterations < self.pcg.max_iter:
            if perf_counter() - start >= 0.025:
                self.elapsed_fem += perf_counter() - start
                return False
            self.pcg.iterate(10)
        self.elapsed_fem += perf_counter() - start
        # The plan permits interactive updates at the cap. Keep the actual
        # iteration count and recomputed residual visible for that case.
        self.optimizer.finish_update(self.elapsed_fem)
        self.start_needed = True
        return True


def main() -> None:
    """Open the bridge window and optionally measure its live presentation rate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, help="Save a screenshot and measure 12 seconds.")
    args = parser.parse_args()
    config.init()
    session = BridgeSession()
    mc = MarchingCubes(session.case.res)
    mesh = mc.display_geometry(session.grid.rho_phys, None)
    window = ti.ui.Window("ForceGrow | Interactive bridge", (960, 540),
                          vsync=False)
    canvas, scene, gui = window.get_canvas(), window.get_scene(), window.get_gui()
    camera = ti.ui.Camera()
    orbit = OrbitCamera((24, 6, 6), 52, yaw=0.24, pitch=0.27)
    previous = perf_counter()
    frames = steps = 0
    started = previous
    warmed = False
    previous_cursor = None
    blocked_drag = False
    load_tool = False
    try:
        while window.running:
            now = perf_counter()
            orbit.update(window, now - previous)
            previous = now
            cursor = window.get_cursor_pos()
            x, y = cursor
            panels = (_PANEL, _LOAD_PANEL) if load_tool else (_PANEL,)
            over_panel = any(left <= x <= left + width and top <= 1 - y <= top + height
                             for left, top, width, height in panels)
            if not window.is_pressed(ti.ui.LMB):
                previous_cursor = None
                blocked_drag = False
            elif over_panel or window.is_pressed(ti.ui.RMB):
                blocked_drag = True
            elif not blocked_drag and load_tool:
                session.load_ray(*orbit.screen_ray(cursor, window.get_window_shape()))
            elif not blocked_drag:
                viewport = window.get_window_shape()
                x0, y0 = previous_cursor or cursor
                dx, dy = x - x0, y - y0
                samples = max(1, ceil(hypot(dx * viewport[0], dy * viewport[1]) / 6))
                erase = window.is_pressed(ti.ui.SHIFT)
                for i in range(1, samples + 1):
                    pos = (x0 + dx * i / samples, y0 + dy * i / samples)
                    session.brush_ray(*orbit.screen_ray(pos, viewport), erase=erase)
                previous_cursor = cursor
            with gui.sub_window("Bridge", *_PANEL) as panel:
                if panel.button("Resume" if session.state == State.PAUSED else "Pause"):
                    session.toggle()
                if panel.button("Reset"):
                    session.reset()
                    mesh = mc.display_geometry(session.grid.rho_phys, mesh)
                panel.text(session.state.name)
                load_tool = panel.checkbox("Drag load", load_tool)
                if not load_tool:
                    panel.text("LMB: fix   Shift+LMB: erase")
                panel.text(f"Support nodes: {session.brush.count}")
                if not session.brush.stable:
                    panel.text("Add non-collinear supports to solve")
                history = session.optimizer.history
                panel.text(f"OC updates: {len(history)}")
                if history:
                    panel.text(f"C {history[-1].c:.3f}   residual {history[-1].pcg_residual:.2e}")
                panel.text(f"FPS {frames / max(now - started, 1e-6):.1f}")
            if load_tool:
                with gui.sub_window("Load", *_LOAD_PANEL) as panel:
                    panel.text("LMB: place / drag load")
                    magnitude = panel.slider_float("Magnitude", session.load.magnitude, 0.1, 3.0)
                    direction = session.load.direction
                    if panel.button(f"Direction: {direction}##direction"):
                        axes = tuple(session.load.directions)
                        direction = axes[(axes.index(direction) + 1) % len(axes)]
                    session.configure_load(magnitude, direction)
                    panel.text("Distributed" if session.load.distributed else
                               f"Local load: {len(session.load.nodes)} nodes")
            if session.advance():
                mesh = mc.display_geometry(session.grid.rho_phys, mesh)
                steps += 1
            vertices, normals, count = mesh
            orbit.apply(camera)
            scene.set_camera(camera)
            scene.ambient_light((.5, .55, .58))
            scene.point_light(pos=(15, 60, 65), color=(.82, .84, .80))
            if count:
                scene.mesh(vertices, normals=normals, vertex_count=count, color=(.23, .70, .76))
            if session.brush.count:
                scene.particles(session.brush.positions, radius=.23, color=(1.0, .55, .14),
                                index_count=session.brush.count)
            scene.lines(session.load.arrow, width=3.5, color=(1.0, .25, .23))
            canvas.set_background_color((.06, .09, .12))
            canvas.scene(scene)
            finishing = args.benchmark and warmed and perf_counter() - started >= 12
            if finishing:
                args.benchmark.mkdir(parents=True, exist_ok=True)
                window.save_image(str(args.benchmark / "bridge.png"))
            window.show()
            frames += 1
            if not warmed and steps >= 3:
                warmed = True
                frames = steps = 0
                started = perf_counter()
            elapsed = perf_counter() - started
            if finishing:
                measured = history[-steps:] if steps else []
                capped = sum(s.pcg_residual > session.pcg.tol for s in measured)
                print(f"{elapsed:.3f}s, {frames} frames, {steps} OC, {frames/elapsed:.2f} FPS, "
                      f"{steps/elapsed:.2f} OC/s, {capped} above tolerance, {count//3} triangles")
                if frames / elapsed < 20 or steps / elapsed < 3:
                    raise RuntimeError("Interactive throughput below the planned limits.")
                break
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
