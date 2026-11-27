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
