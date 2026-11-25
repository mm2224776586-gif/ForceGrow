"""Analytic distance samples for primitives and CSG regions."""

import numpy as np
import pytest

from forcegrow.geom.sdf import box, cylinder, intersect, sphere, subtract, translate, union


def test_box_and_sphere_distances() -> None:
    """Check inside, surface, exterior, and diagonal box distances."""
    points = np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 2, 0)])
    np.testing.assert_allclose(
        box((-1, -1, -1), (1, 1, 1))(points), [-1, 0, 1, np.sqrt(2)],
    )
    np.testing.assert_allclose(
        sphere((0, 0, 0), 1)(points), [-1, 0, 1, np.sqrt(8) - 1],
    )
    np.testing.assert_allclose(box((0, 0, 0), (0, 1, 1))(points), [0, 1, 2, np.sqrt(5)])


@pytest.mark.parametrize("axis,index", [("x", 0), ("y", 1), ("z", 2)])
def test_capped_cylinder_distances(axis: str, index: int) -> None:
    """Verify wall, cap and diagonal distances along each axis."""
    points = np.zeros((6, 3))
    radial = (index + 1) % 3
    points[1:4, index] = (2, 3, 3)
    points[3:, radial] = (2, 1, 2)
    np.testing.assert_allclose(
        cylinder((0, 0, 0), 1, 4, axis)(points), [-1, 0, 1, np.sqrt(2), 0, 1],
    )


def test_csg_and_translation() -> None:
    """Exercise the signs of union, intersection and a hole."""
    a = sphere((0, 0, 0), 2)
    b = translate(a, (2, 0, 0))
    points = np.array([(-1, 0, 0), (1, 0, 0), (3, 0, 0), (5, 0, 0)])
    np.testing.assert_allclose(b(points), [1, -1, -1, 1])
    np.testing.assert_allclose(union(a, b)(points), [-1, -1, -1, 1])
    np.testing.assert_allclose(intersect(a, b)(points), [1, -1, 1, 3])
    np.testing.assert_allclose(subtract(a, b)(points), [-1, 1, 1, 3])
