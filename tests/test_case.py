"""Check rasterized masks, selected nodes and load conservation."""

from math import fsum

import numpy as np
import pytest

from cases import bridge
from forcegrow.fem.grid import DESIGN, SOLID, VOID
from forcegrow.geom.case import Case, Load, Support, make_case, rasterize
from forcegrow.geom.sdf import box


@pytest.mark.parametrize("channel", [False, True])
def test_bridge_geometry_rasterization(channel: bool) -> None:
    """Use the planned bridge dimensions to verify exact cell and node counts."""
    case = bridge.build_b() if channel else bridge.build_a()
    mask, free, force = rasterize(case)

    counts = np.bincount(mask.ravel(), minlength=3)
    np.testing.assert_array_equal(counts, [39936, 3072, 6144] if channel else [46080, 3072, 0])
    assert case.vol_box_frac == 0.06
    assert np.all(mask[:, 12:14, :] == SOLID)
    assert np.all(mask[32:64, :12, :] == (VOID if channel else DESIGN))
    assert np.count_nonzero(free[..., 0] == 0) == 442
    assert np.count_nonzero(force[..., 1]) == 1513
    total = tuple(fsum(force[..., component].ravel()) for component in range(3))
    assert total == (0.0, -1.0, 0.0)
    print(f"Bridge: {counts} cells [design/solid/void], 442 support nodes, total force {total}")


def test_case_precedence_and_dof_union() -> None:
    """Allow solid outside the design and apply void priority and partial supports."""
    surface = box((0.5, 0, 0), (0.5, 1, 1))
    case = make_case(
        lambda scale: Case(
            "precedence",
            (int(4 * scale), 1, 1),
            design=box((0, 0, 0), (1, 1, 1)),
            solid=[box((1, 0, 0), (3, 1, 1))],
            void=[box((2, 0, 0), (3, 1, 1))],
            supports=[Support(surface, (True, False, False)), Support(surface, (False, True, False))],
        )
    )
    mask, free, _ = rasterize(case)
    np.testing.assert_array_equal(mask[:, 0, 0], [DESIGN, SOLID, VOID, VOID])
    np.testing.assert_array_equal(free[:, 0, 0, :], [[0, 0, 1], [0, 0, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]])


@pytest.mark.parametrize("kind", ["support", "load"])
def test_empty_boundary_region_raises(kind: str) -> None:
    """Detect configuration mistakes that select no support or load nodes."""
    outside = box((5, 5, 5), (6, 6, 6))
    case = Case("empty", (2, 2, 2))
    if kind == "support":
        case.supports.append(Support(outside))
    else:
        case.loads.append(Load(outside, (0, -1, 0)))
    with pytest.raises(ValueError, match="selected no nodes"):
        rasterize(case)
