"""Compare warm and uniform restarts after the same interactive bridge load edit."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from forcegrow import config
from forcegrow.ui.app import BridgeSession


def measure(session: BridgeSession, label: str, limit: int) -> list[dict]:
    """Time accepted OC steps until the first design change below 0.01."""
    rows = []
    start = perf_counter()
    while len(rows) < limit:
        if session.advance():
            stats = session.optimizer.history[-1]
            rows.append(dict(start=label, step=len(rows) + 1, seconds=perf_counter() - start,
                             change=stats.change, compliance_before_update=stats.c,
                             design_volume=stats.vol, pcg_iters=stats.pcg_iters,
                             residual=stats.pcg_residual))
            if stats.change < 0.01:
                break
    print(f"{label}: {rows[-1]}", flush=True)
    return rows


def main() -> None:
    """Save the two OC histories and comparison figure for the T4.5 load motion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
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
    session.load_ray(np.array([36., 15., 6.]), down)
    target = session.grid.f.to_numpy()
    np.testing.assert_allclose(target.sum(axis=(0, 1, 2), dtype=float), down, atol=1e-6)
    if not np.isclose(session.load.center[0], 36):
        raise RuntimeError("Offset load missed the intended surface.")
    warm = measure(session, "warm", args.limit)
    # Reuse the same compiled solver. Copy the exact nodal footprint: a second
    # pick on the cold geometry might select different nodes.
    session.reset()
    session.grid.f.from_numpy(target)
    cold = measure(session, "cold", args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "warmstart.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(warm[0]))
        writer.writeheader()
        writer.writerows(warm + cold)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for rows, label, color in ((warm, "Warm", "#126e72"), (cold, "Cold", "#a84e21")):
        step = [r["step"] for r in rows]
        axes[0].semilogy(step, [r["change"] for r in rows], color=color, label=label)
        axes[1].plot(step, [r["seconds"] for r in rows], color=color, label=label)
    axes[0].axhline(.01, color="gray", ls="--", lw=1, label="Stop threshold")
    for ax, ylabel in zip(axes, ("Max. density change", "Elapsed solver time (s)"), strict=True):
        ax.set_xlabel("OC updates after load change")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Bridge load moved from x = 24 to x = 36")
    fig.savefig(args.out / "warmstart.png", dpi=170)
    plt.close(fig)
    if max(warm[-1]["change"], cold[-1]["change"]) >= .01:
        raise RuntimeError("Step limit reached. Censored histories were saved.")


if __name__ == "__main__":
    main()
