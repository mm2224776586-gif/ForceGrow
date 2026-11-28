"""Square stool with four foot supports and a uniformly loaded seat."""

from forcegrow.geom.case import Case, Load, Support
from forcegrow.geom.sdf import box


def build(scale: float = 1.0) -> Case:
    """Build the four-foot stool at the requested grid resolution."""
    width, height = round(40 * scale), round(36 * scale)
    seat, foot = round(2 * scale), round(4 * scale)
    if seat < 1:
        raise ValueError("Scale must resolve the stool seat.")
    return Case(
        name="stool", res=(width, height, width),
        solid=[box((0, height - seat, 0), (width, height, width))],
        supports=[Support(box((x, 0, z), (x + foot, 0, z + foot)))
                  for x in (0, width - foot) for z in (0, width - foot)],
        loads=[Load(box((0, height, 0), (width, height, width)), (0, -1, 0))],
        volfrac=0.08, rmin=2.0 * scale,
    )
