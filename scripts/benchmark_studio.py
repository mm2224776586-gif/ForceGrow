"""Time new 3D images separately from UI ticks on the same live bridge."""

import argparse
import json
from statistics import median
from time import perf_counter, sleep
import tkinter as tk

from forcegrow import config
from forcegrow.ui.studio import ForceGrowStudio


def main() -> None:
    """Exercise the normal Tk tick, OC solve, surface rendering and image upload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("gmg", "jacobi"))
    args = parser.parse_args()
    config.init()
    root = tk.Tk()
    app = ForceGrowStudio(root)
    session = app.session
    app.var_gmg.set(args.method == "gmg")
    app._toggle_gmg()
    root.after_cancel(app._loop_id)
    root.update()

    def tick() -> None:
        app._tick()
        root.after_cancel(app._loop_id)
        app._loop_id = None
        root.update()
        if session.paused:
            raise RuntimeError(session.solve_error or "Studio paused.")
        sleep(0.012)  # Production Tk timer interval.

    try:
        while len(session.optimizer.history) < 3:
            tick()
        start = perf_counter()
        frames = redraws = 0
        while len(session.optimizer.history) < 25:
            before = app._last_composited
            tick()
            redraws += app._last_composited is not before
            frames += 1
        elapsed = perf_counter() - start
        history = session.optimizer.history[3:25]
        print(json.dumps(dict(method=args.method, shape=session.case.res, seconds=elapsed,
                              ui_ticks_per_s=frames / elapsed, new_images_per_s=redraws / elapsed,
                              oc_per_s=len(history) / elapsed, median_fem_s=median(s.t_fem for s in history),
                              max_residual=max(s.pcg_residual for s in history))))
    finally:
        app.close()


if __name__ == "__main__":
    main()
