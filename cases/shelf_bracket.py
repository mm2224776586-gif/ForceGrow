"""Wall-mounted shelf bracket with two mounting patches and a tip load."""

from forcegrow.geom.case import Case, Load, Support
from forcegrow.geom.sdf import box


def build(scale: float = 1.0) -> Case:
    """Build the bracket and preserve its nominal 120 mm span on export."""
    span = round(40 * scale)
    depth = round(8 * scale)
    plate = round(2 * scale)
    if plate < 1:
        raise ValueError("Scale must resolve the bracket plates.")
    return Case(
        name="shelf_bracket", res=(span, span, depth),
        solid=[box((0, span - plate, 0), (span, span, depth)),
               box((0, 0, 0), (plate, span, depth))],
        supports=[
            Support(box((0, round(low * scale), round(2 * scale)),
                        (0, round(high * scale), round(6 * scale))))
            for low, high in ((4, 10), (30, 36))
        ],
        loads=[Load(box((round(30 * scale), span, 0), (span, span, depth)), (0, -1, 0))],
        volfrac=0.15, rmin=1.5 * scale, mm_per_cell=120 / span,
    )


def build_showcase(scale: float = 1.0) -> Case:
    """High-resolution multi-ribbed aerospace/furniture bracket under combined shelf + tip loads."""
    span = round(76 * scale)
    depth = round(14 * scale)
    plate = max(2, round(3 * scale))
    return Case(
        name="bracket_showcase",
        res=(span, span, depth),
        solid=[
            box((0, span - plate, 0), (span, span, depth)),
            box((0, 0, 0), (plate, span, depth)),
        ],
        supports=[
            Support(box((0, round(low * scale), round(2 * scale)),
                        (0, round(high * scale), depth - round(2 * scale))))
            for low, high in ((6, 16), (56, 68))
        ],
        loads=[
            Load(box((round(24 * scale), span, 0), (round(32 * scale), span, depth)), (0, -0.30, 0)),
            Load(box((round(46 * scale), span, 0), (round(54 * scale), span, depth)), (0, -0.35, 0)),
            Load(box((round(66 * scale), span, 0), (span, span, depth)), (0, -0.55, 0)),
        ],
        volfrac=0.082,
        rmin=1.55 * scale,
        max_iter=190,
        mm_per_cell=120 / span,
        continuation=True,
        heaviside_beta=6.0,
        symmetry=(False, False, True),
    )
