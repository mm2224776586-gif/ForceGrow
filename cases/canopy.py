"""Architectural dendriform tree canopy (inspired by Stuttgart Airport / organic pavilions)."""

from forcegrow.geom.case import Case, Load, Support
from forcegrow.geom.sdf import box, cylinder, subtract


def build(scale: float = 1.0) -> Case:
    """Build a square roof pavilion supported by a central trunk that branches into an arboreal crown."""
    span = max(16, round(52 * scale))
    height = max(12, round(36 * scale))
    roof = max(1, round(2 * scale))
    trunk_half = max(2, round(4.5 * scale))
    clear_h = max(4, round(11 * scale))
    mid = span / 2.0

    # Keep ground-level pedestrian promenade open around the central column plinth
    outer_ground = box((0, 0, 0), (span, clear_h, span))
    trunk_core = cylinder((mid, clear_h * 0.5, mid), trunk_half * 1.45, clear_h + 2.0, "y")
    promenade_void = subtract(outer_ground, trunk_core)

    return Case(
        name="canopy",
        res=(span, height, span),
        solid=[box((0, height - roof, 0), (span, height, span))],
        void=[promenade_void],
        supports=[
            Support(box((mid - trunk_half, 0, mid - trunk_half), (mid + trunk_half, 0, mid + trunk_half)))
        ],
        loads=[Load(box((0, height, 0), (span, height, span)), (0, -2.0, 0))],
        volfrac=0.072,
        rmin=max(1.35, 1.55 * scale),
        max_iter=190,
        continuation=True,
        heaviside_beta=6.0,
        symmetry=(True, False, True),
    )


def interactive_canopy() -> Case:
    """Fast 36×24×36 interactive variant for real-time studio exploration."""
    case = build(scale=0.68)
    case.name = "canopy_interactive"
    case.continuation = False
    case.heaviside_beta = 0.0
    case.max_iter = 120
    return case
