"""Matched bridge cases for the navigation-channel experiment."""

from forcegrow.geom.case import Case, Load, Support
from forcegrow.geom.sdf import box


def _build(scale: float, name: str, channel: tuple[int, int] | None, depth: int | None = None) -> Case:
    nx, ny, nz = (max(1, round(size * scale)) for size in (96, 32, 16))
    if depth is not None:
        nz = depth
    bottom, top = round(12 * scale), round(14 * scale)
    if bottom >= top:
        raise ValueError("Scale must resolve at least one cell through the bridge deck.")
    margin = round(4 * scale)
    return Case(
        name=name,
        res=(nx, ny, nz),
        solid=[box((0, bottom, 0), (nx, top, nz))],
        void=[box((round(channel[0] * scale), 0, 0),
                  (round(channel[1] * scale), bottom, nz))] if channel else [],
        supports=[
            Support(box((0, 0, 0), (0, bottom, nz))),
            Support(box((nx, 0, 0), (nx, bottom, nz))),
        ],
        loads=[Load(box((margin, top, 0), (nx - margin, top, nz)), (0, -1, 0))],
        volfrac=None,
        vol_box_frac=0.06,
        rmin=1.5 * scale,
    )


def build_a(scale: float = 1.0) -> Case:
    """Build the reference bridge with an unrestricted under-deck design region."""
    return _build(scale, "bridge_a", None)


def build_b(scale: float = 1.0) -> Case:
    """Build the same bridge with the middle third kept clear below the deck."""
    return _build(scale, "bridge_b", (32, 64))


def interactive_bridge() -> Case:
    """Build the 48×16×12 channel bridge used for interactive acceptance."""
    case = _build(0.5, "bridge_interactive", (32, 64), depth=12)
    case.rmin = 1.5
    case.max_iter = 120
    case.continuation = False
    return case


def build_wide(scale: float = 1.0) -> Case:
    """Widen only the navigation channel for a separate sensitivity comparison."""
    return _build(scale, "bridge_b_wide", (16, 80))
