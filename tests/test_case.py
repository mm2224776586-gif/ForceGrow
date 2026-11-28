"""Check rasterized masks, selected nodes and load conservation."""

from math import fsum

import numpy as np
import pytest

from cases import bridge, bridge_deck, shelf_bracket, stool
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


def test_above_deck_clearance_changes_only_the_design_region() -> None:
    """Verify both clearance masks and preserve material, loads and fixed DOFs."""
    for build, reference in ((bridge_deck.build_a, bridge.build_a),
                             (bridge_deck.build_b, bridge.build_b)):
        deck, open_deck = build(), reference()
        mask, free, force = rasterize(deck)
        expected, open_free, open_force = rasterize(open_deck)
        expected[:, 14:, :] = VOID
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(free, open_free)
        np.testing.assert_array_equal(force, open_force)
        assert deck.vol_box_frac == open_deck.vol_box_frac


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


@pytest.mark.parametrize("name", ["shelf_bracket", "stool"])
def test_furniture_boundaries(name: str) -> None:
    """Check all fixed nodes, passive cells and loaded nodes against the specification."""
    case = shelf_bracket.build() if name == "shelf_bracket" else stool.build()
    mask, free, force = rasterize(case)
    fixed = np.zeros(free.shape[:-1], dtype=bool)
    loaded = np.zeros_like(fixed)
    solid = np.zeros(case.res, dtype=bool)
    if name == "shelf_bracket":
        assert case.res == (40, 40, 8) and case.mm_per_cell == 3
        fixed[0, 4:11, 2:7] = fixed[0, 30:37, 2:7] = True
        loaded[30:, 40, :] = True
        solid[:2, :, :] = solid[:, 38:, :] = True
    else:
        assert case.res == (40, 36, 40)
        for x in (0, 36):
            for z in (0, 36):
                fixed[x:x + 5, 0, z:z + 5] = True
        loaded[:, 36, :] = True
        solid[:, 34:, :] = True
    np.testing.assert_array_equal(mask, np.where(solid, SOLID, DESIGN))
    np.testing.assert_array_equal(free, np.broadcast_to(~fixed[..., None], free.shape))
    np.testing.assert_allclose(force[..., 1], -loaded.astype(float) / loaded.sum(), atol=1e-15)
    assert not np.any(force[..., [0, 2]])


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
