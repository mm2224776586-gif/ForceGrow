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


def build_showcase(scale: float = 1.0) -> Case:
    """Sculptural four-legged bionic stool with Heaviside-sharpened branching struts."""
    width, height = round(48 * scale), round(44 * scale)
    seat = max(2, round(2.5 * scale))
    foot = max(3, round(4.5 * scale))
    inset = round(3 * scale)
    return Case(
        name="stool_showcase",
        res=(width, height, width),
        solid=[box((0, height - seat, 0), (width, height, width))],
        void=[box((round(15 * scale), 0, round(15 * scale)),
                  (width - round(15 * scale), round(22 * scale), width - round(15 * scale)))],
        supports=[
            Support(box((x, 0, z), (x + foot, 0, z + foot)))
            for x in (inset, width - inset - foot)
            for z in (inset, width - inset - foot)
        ],
        loads=[Load(box((round(4 * scale), height, round(4 * scale)),
                        (width - round(4 * scale), height, width - round(4 * scale))), (0, -1.0, 0))],
        volfrac=0.072,
        rmin=1.65 * scale,
        max_iter=190,
        continuation=True,
        heaviside_beta=6.0,
        symmetry=(True, False, True),
    )
