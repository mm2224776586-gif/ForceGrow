"""Matched bridge cases with all design material confined below the deck."""

from cases import bridge
from forcegrow.geom.case import Case
from forcegrow.geom.sdf import box


def build_a(scale: float = 1.0) -> Case:
    """Keep the vehicle clearance above the deck, without a navigation channel."""
    case = bridge.build_a(scale)
    case.name = "deck_a"
    nx, ny, nz = case.res
    case.void.append(box((0, round(14 * scale), 0), (nx, ny, nz)))
    return case


def build_b(scale: float = 1.0) -> Case:
    """Add the standard 32-cell navigation channel below the deck."""
    case = build_a(scale)
    case.name = "deck_b"
    case.void.append(box((round(32 * scale), 0, 0), (round(64 * scale), round(12 * scale), case.res[2])))
    return case
