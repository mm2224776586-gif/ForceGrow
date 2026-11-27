"""Interactive bridge optimization with bounded PCG batches and live surface display."""

import argparse
from enum import Enum, auto
from pathlib import Path
from time import perf_counter

import taichi as ti

from cases.bridge import interactive_bridge
from forcegrow import config
from forcegrow.geom.case import rasterize
from forcegrow.geom.marching_cubes import MarchingCubes
from forcegrow.opt.simp import Optimizer
from forcegrow.ui.camera_ray import OrbitCamera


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
        self.optimizer.history.clear()
        self.state = State.DIRTY

    def advance(self) -> bool:
        """Spend up to a 25 ms batch budget and report whether the surface changed."""
        if self.state == State.PAUSED:
            return False
        start = perf_counter()
        if self.state == State.DIRTY:
            _, free, force = rasterize(self.case)
            self.grid.free.from_numpy(free)
            self.grid.f.from_numpy(force)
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
    try:
        while window.running:
            now = perf_counter()
            orbit.update(window, now - previous)
            previous = now
            with gui.sub_window("Bridge", .02, .03, .28, .31) as panel:
                if panel.button("Resume" if session.state == State.PAUSED else "Pause"):
                    session.toggle()
                if panel.button("Reset"):
                    session.reset()
                    mesh = mc.display_geometry(session.grid.rho_phys, mesh)
                panel.text(session.state.name)
                history = session.optimizer.history
                panel.text(f"OC updates: {len(history)}")
                if history:
                    panel.text(f"C {history[-1].c:.3f}   residual {history[-1].pcg_residual:.2e}")
                panel.text(f"FPS {frames / max(now - started, 1e-6):.1f}")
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
