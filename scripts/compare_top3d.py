"""Compare the recorded ForceGrow cantilever with the MATLAB Top3d reference."""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from scipy.io import loadmat

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    """Make a common-view density comparison and check the compliance tolerance."""
    root = Path(__file__).resolve().parents[1]
    ours = root / "results/cantilever"
    reference = loadmat(root / "results/top3d/final.mat", squeeze_me=True)
    with np.load(ours / "final.npz") as result:
        density = result["rho_phys"]
        compliance = float(result["compliance"])
    with (ours / "log.csv").open(encoding="utf-8", newline="") as stream:
        cost_history = [float(row["c"]) for row in csv.DictReader(stream)]

    # Top3d's rows run top-to-bottom and come before the span coordinate.
    ref_density = reference["xPhys"].transpose(1, 0, 2)[:, ::-1, :]
    ref_compliance = float(reference["finalCompliance"])
    ref_history = np.asarray(reference["complianceHistory"])
    relative_error = abs(compliance - ref_compliance) / ref_compliance
    projected = density.max(axis=2)
    ref_projected = ref_density.max(axis=2)
    foreground = projected > 0.5
    ref_foreground = ref_projected > 0.5
    overlap = np.count_nonzero(foreground & ref_foreground) / np.count_nonzero(
        foreground | ref_foreground
    )

    fig = plt.figure(figsize=(11, 5.8), layout="constrained")
    axes = fig.add_gridspec(2, 2)
    for col, (label, image, cost) in enumerate(
        (("ForceGrow", projected, compliance), ("Top3d", ref_projected, ref_compliance))
    ):
        panel = fig.add_subplot(axes[0, col])
        panel.imshow(image.T, origin="lower", cmap="Blues", vmin=0, vmax=1)
        panel.set_title(f"{label}   |   final compliance {cost:,.2f}")
        panel.set_xlabel("Span x")
        if col == 0:
            panel.set_ylabel("Height y")

    curve = fig.add_subplot(axes[1, :])
    curve.semilogy(np.arange(1, len(cost_history) + 1), cost_history, label="ForceGrow")
    curve.semilogy(
        np.arange(1, len(ref_history) + 1), ref_history, linestyle="--", label="Top3d"
    )
    curve.set(xlabel="Optimization iteration", ylabel="Compliance (log scale)")
    curve.grid(alpha=0.2)
    curve.legend(frameon=False)
    fig.suptitle("60 × 20 × 4 cantilever · density projected through thickness")

    path = root / "docs/figures/cantilever_top3d.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Final compliance: ForceGrow={compliance:.6f}, Top3d={ref_compliance:.6f}")
    print(f"Relative error={relative_error:.4%}; XY mask IoU={overlap:.4%}")
    print(f"Steps: ForceGrow={len(cost_history)}, Top3d={len(ref_history)}")
    if relative_error > 0.05:
        raise RuntimeError("The final compliance difference exceeds the 5% acceptance limit.")


if __name__ == "__main__":
    main()
