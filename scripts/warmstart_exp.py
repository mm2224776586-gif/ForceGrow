"""Measure both startup modes after the same interactive bridge load edit."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from forcegrow import config
from forcegrow.fem.grid import DESIGN
from forcegrow.opt.simp import compliance_and_sensitivities
from forcegrow.ui.app import BridgeSession


@dataclass
class Run:
    """One restart history and a separately solved final state."""

    rows: list[dict]
    final_compliance: float
    final_seconds: float
    final_residual: float
    reset_flip: float

    def objective_history(self) -> list[tuple[int, float, float]]:
        """Return (completed updates, observed time, compliance) for every state."""
        states = [(r["step"] - 1, r["objective_seconds"], r["compliance_before_update"])
                  for r in self.rows]
        return states + [(len(self.rows), self.final_seconds, self.final_compliance)]


def measure(session: BridgeSession, label: str, limit: int, prior: np.ndarray) -> Run:
    """Measure OC change and solid-cell flips relative to the immediately prior field."""
    rows = []
    design = session.grid.mask.to_numpy() == DESIGN
    previous = session.grid.rho_phys.to_numpy()[design] > .5
    reset_flip = float(np.mean(previous != prior))
    readback = 0.0
    start = perf_counter()
    while len(rows) < limit:
        if session.advance():
            now = perf_counter()
            elapsed = now - start - readback
            stats = session.optimizer.history[-1]
            solid = session.grid.rho_phys.to_numpy()[design] > .5
            flips = float(np.mean(solid != previous))
            previous = solid
            readback += perf_counter() - now
            rows.append(dict(start=label, step=len(rows) + 1, seconds=elapsed,
                             objective_seconds=elapsed - (stats.t_total - stats.t_fem),
                             change=stats.change, compliance_before_update=stats.c,
                             design_volume=stats.vol, pcg_iters=stats.pcg_iters,
                             residual=stats.pcg_residual, flip_fraction=flips))
            if stats.change < 0.01:
                break
    pcg = session.pcg
    pcg.solve()
    compliance = compliance_and_sensitivities(
        session.grid, emin=pcg.emin, penal=pcg.penal, correction=pcg.displacement_correction,
    )
    return Run(rows, compliance, perf_counter() - start - readback, pcg.relative_residual, reset_flip)


def _save_plot(warm: Run, cold: Run, target: float, output: Path) -> None:
    plt.switch_backend("Agg")
    fig, ((objective, flips), (iters, change)) = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for run, label, color in ((warm, "Warm", "#126e72"), (cold, "Cold", "#a84e21")):
        rows = run.rows
        step = [r["step"] for r in rows]
        _, times, compliance = zip(*run.objective_history(), strict=True)
        objective.semilogy(times, compliance, color=color, label=label)
        flips.plot([0, *step], [100 * run.reset_flip, *(100 * r["flip_fraction"] for r in rows)],
                   color=color, label=label)
        iters.plot(step, [r["pcg_iters"] for r in rows], color=color, alpha=.55, label=label)
        iters.axhline(mean(r["pcg_iters"] for r in rows), color=color, ls="--", lw=1)
        change.semilogy(step, [r["change"] for r in rows], color=color, label=label)
    objective.axhline(target, color="gray", ls="--", lw=1, label="105% of cold final")
    change.axhline(.01, color="gray", ls="--", lw=1, label="Stop threshold")
    for ax, ylabel in ((objective, "Compliance"), (flips, "Design cells that flipped (%)"),
                       (iters, "PCG iterations (dashed = mean)"), (change, "Max. density change")):
        ax.set_xlabel("Elapsed time (s)" if ax is objective else "OC updates after load change")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Bridge load moved from x = 24 to x = 36")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    """Save the restart histories, metrics and comparison plot for the T4.5 motion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/review_r3"))
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    config.init()
    session = BridgeSession()
    down = np.array([0., -1., 0.])
    session.load_ray(np.array([24., 15., 6.]), down)
    while len(session.optimizer.history) < 15:
        session.advance()
    design = session.grid.mask.to_numpy() == DESIGN
    prior = session.grid.rho_phys.to_numpy()[design] > .5
    session.load_ray(np.array([36., 15., 6.]), down)
    force = session.grid.f.to_numpy()
    np.testing.assert_allclose(force.sum(axis=(0, 1, 2), dtype=float), down, atol=1e-6)
    if not np.isclose(session.load.center[0], 36):
        raise RuntimeError("Offset load missed the intended surface.")
    warm = measure(session, "warm", args.limit, prior)
    # Reuse the compiled solver and the exact nodal force, irrespective of the
    # topology on which the cold restart would pick.
    session.reset()
    session.grid.f.from_numpy(force)
    cold = measure(session, "cold", args.limit, prior)
    target_compliance = 1.05 * cold.final_compliance
    summaries = []
    for label, run in (("warm", warm), ("cold", cold)):
        reached = next(((step, t) for step, t, c in run.objective_history()
                        if c <= target_compliance), (None, None))
        summaries.append(dict(
            start=label, target_compliance=target_compliance,
            steps_to_target=reached[0], seconds_to_target=reached[1],
            mean_pcg_iters=mean(r["pcg_iters"] for r in run.rows),
            mean_flip_fraction=mean(r["flip_fraction"] for r in run.rows),
            reset_flip_fraction=run.reset_flip,
            stop_step=run.rows[-1]["step"], stop_seconds=run.rows[-1]["seconds"],
            final_compliance=run.final_compliance, final_residual=run.final_residual,
        ))
        print(summaries[-1], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (("warmstart", warm.rows + cold.rows), ("warmstart_summary", summaries)):
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    _save_plot(warm, cold, target_compliance, args.out / "warmstart.png")
    if max(warm.rows[-1]["change"], cold.rows[-1]["change"]) >= .01:
        raise RuntimeError("Step limit reached. Censored histories were saved.")


if __name__ == "__main__":
    main()
