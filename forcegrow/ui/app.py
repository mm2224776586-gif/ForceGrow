"""Interactive bridge optimization with bounded PCG batches and live surface display."""

import argparse
from enum import Enum, auto
from datetime import datetime
from math import ceil, hypot
from pathlib import Path
from time import perf_counter

import numpy as np
import taichi as ti

from cases.bridge import interactive_bridge
from forcegrow import config
from forcegrow.geom.marching_cubes import MarchingCubes
from forcegrow.geom.mesh_post import export_surface
from forcegrow.geom.export import write_obj
from forcegrow.opt.filter import DensityFilter
from forcegrow.opt.simp import OCUpdater, Optimizer
from forcegrow.fem.grid import DESIGN
from forcegrow.ui.voxel_surface import VoxelSurface
from forcegrow.viz.stress import solved_stress
from forcegrow.viz.colormap import stress_colors
from forcegrow.ui.camera_ray import OrbitCamera
from forcegrow.ui.picking import pick
from forcegrow.ui.tools import DraggableLoad, SupportBrush

_PANEL = (.02, .03, .29, .38)
_LOAD_PANEL = (.66, .03, .32, .23)
_SETTINGS = (.02, .69, .51, .30)
_OUTPUT = (.58, .72, .40, .27)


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
        self.box_fraction = self.case.vol_box_frac
        self.radius = self.case.rmin
        self.filters = {self.radius: (self.optimizer.density_filter, self.optimizer.oc)}
        self.stress_frame = None

    def configure_design(self, fraction: float, radius: float, emin: float) -> None:
        """Apply a new budget/filter from uniform density while preserving boundary edits."""
        if not .06 <= fraction <= .25 or radius not in (1.0, 1.5, 2.0) or not 1e-6 <= emin <= .001:
            raise ValueError("Design parameters outside the interactive range.")
        if (fraction, radius) != (self.box_fraction, self.radius):
            if radius not in self.filters:
                filt = DensityFilter(self.grid, radius)
                self.filters[radius] = filt, OCUpdater(filt)
            self.optimizer.density_filter, self.optimizer.oc = self.filters[radius]
            design = self.grid.mask.to_numpy() == DESIGN
            self.optimizer.target_volume = fraction * design.size
            self.initial_density[design] = self.optimizer.target_volume / design.sum()
            self.grid.rho.from_numpy(self.initial_density)
            self.optimizer.density_filter.apply()
            self.grid.u.fill(0)
            self.optimizer.history.clear()
            self.box_fraction, self.radius = fraction, radius
        self.pcg.emin = emin
        self._invalidate()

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
        self.stress_frame = None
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
        self.stress_frame = None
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
        density = self.grid.rho_phys.to_numpy()
        self.stress_frame = (density, *solved_stress(self.optimizer, density))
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
    budget, radius_index, emin_power = 6, 1, -4
    voxel = False
    stress_view = False
    last_stress = stress_mesh = color_field = None
    stress_density = ti.field(ti.f32, shape=session.case.res)
    voxels = None
    voxel_count = 0
    output = Path("results/interactive_exports")
    notice = "results/interactive_exports"
    try:
        while window.running:
            now = perf_counter()
            orbit.update(window, now - previous)
            previous = now
            cursor = window.get_cursor_pos()
            x, y = cursor
            panels = (_PANEL, _SETTINGS, _OUTPUT) + ((_LOAD_PANEL,) if load_tool else ())
            geometry_changed = False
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
                    geometry_changed = True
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
            with gui.sub_window("Design", *_SETTINGS) as panel:
                budget = panel.slider_int("Material (% box)", budget, 6, 25)
                radii = (1.0, 1.5, 2.0)
                if panel.button(f"Filter radius: {radii[radius_index]}##radius"):
                    radius_index = (radius_index + 1) % len(radii)
                emin_power = panel.slider_int("log10 Emin", emin_power, -6, -3)
                if panel.button("Apply (budget/filter restart density)"):
                    session.configure_design(budget / 100, radii[radius_index], 10.0**emin_power)
                    mesh = mc.display_geometry(session.grid.rho_phys, mesh)
                    geometry_changed = True
                panel.text(f"Active: {session.box_fraction:.0%} box  R {session.radius:g}  Emin {session.pcg.emin:g}")
            with gui.sub_window("View and files", *_OUTPUT) as panel:
                new_voxel = panel.checkbox("Voxel view", voxel)
                if new_voxel and not voxel:
                    stress_view = False
                stress_view = panel.checkbox("Von Mises stress", stress_view)
                if stress_view:
                    new_voxel = False
                    if session.stress_frame is None:
                        panel.text("Waiting for solved state")
                    else:
                        panel.text(f"Low: purple  High: yellow  P95 {session.stress_frame[2]:.3g}")
                geometry_changed |= new_voxel != voxel
                voxel = new_voxel
                export = panel.button("Export smooth OBJ")
                capture = panel.button("Screenshot PNG")
                panel.text(f"PCG iterations: {session.pcg.iterations}")
                panel.text(notice)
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
            if not (export or capture) and session.advance():
                mesh = mc.display_geometry(session.grid.rho_phys, mesh)
                geometry_changed = True
                steps += 1
            vertices, normals, count = mesh
            colors = None
            if stress_view:
                frame = session.stress_frame
                count = 0
                if frame is not None:
                    if frame is not last_stress:
                        rho, vm, upper = frame
                        stress_density.from_numpy(rho)
                        stress_mesh = mc.display_geometry(stress_density, stress_mesh)
                        points = stress_mesh[0]
                        if color_field is None or color_field.shape != points.shape:
                            color_field = ti.Vector.field(3, ti.f32, shape=points.shape)
                        color_field.from_numpy(stress_colors(points.to_numpy(), vm, upper))
                        last_stress = frame
                    vertices, normals, count = stress_mesh
                    colors = color_field
            if voxel:
                if voxels is None:
                    voxels = VoxelSurface(session.case.res)
                if geometry_changed:
                    voxel_count = voxels.update(session.grid.rho_phys)
                vertices, normals, count = voxels.vertices, voxels.normals, voxel_count
            orbit.apply(camera)
            scene.set_camera(camera)
            scene.ambient_light((.5, .55, .58))
            scene.point_light(pos=(15, 60, 65), color=(.82, .84, .80))
            if count:
                scene.mesh(vertices, normals=normals, vertex_count=count, color=(.23, .70, .76),
                           per_vertex_color=colors)
            if session.brush.count:
                scene.particles(session.brush.positions, radius=.23, color=(1.0, .55, .14),
                                index_count=session.brush.count)
            scene.lines(session.load.arrow, width=3.5, color=(1.0, .25, .23))
            canvas.set_background_color((.06, .09, .12))
            canvas.scene(scene)
            if export or capture:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                try:
                    output.mkdir(parents=True, exist_ok=True)
                    if export:
                        path = output / f"bridge_{stamp}.obj"
                        if stress_view and session.stress_frame is None:
                            raise ValueError("Wait for the first solved stress frame.")
                        source = stress_density if stress_view else session.grid.rho_phys
                        write_obj(export_surface(mc.from_density(source), session.case.solid), path)
                    if capture:
                        path = output / f"bridge_{stamp}.png"
                        window.save_image(str(path))
                    notice = path.name
                except (OSError, ValueError, RuntimeError) as error:
                    notice = str(error)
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
