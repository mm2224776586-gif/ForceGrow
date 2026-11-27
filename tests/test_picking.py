"""Verify entry faces, first occupied cells, and grazing rays."""

import numpy as np
import taichi as ti

from forcegrow import config
from forcegrow.ui.picking import pick


def test_picking() -> None:
    """Check six face directions and edge conventions on a known volume."""
    config.init()
    rho = ti.field(ti.f32, shape=(5, 5, 5))
    mask = ti.field(ti.i32, shape=rho.shape)
    rho[2, 2, 2] = 0.8
    center = np.array([2.5] * 3)
    for axis in np.eye(3):
        for direction in (axis, -axis):
            hit = pick(rho, mask, center - direction * 5, direction)
            assert hit.cell == (2, 2, 2)
            np.testing.assert_equal(hit.normal, -direction)
            np.testing.assert_allclose(hit.point, center - direction / 2)
    assert pick(rho, mask, center, (1, 0, 0)).normal == (0, 0, 0)
    rho[0, 2, 2] = 0.5
    mask[1, 2, 2] = 1
    assert pick(rho, mask, (-1, 2.5, 2.5), (1, 0, 0)).cell == (1, 2, 2)
    mask[1, 0, 0] = 1
    assert pick(rho, mask, (-1, -1, -1), (1, 1, 1)).cell == (2, 2, 2)
    mask[4, 2, 2] = 1
    assert pick(rho, mask, (5, 2.5, 2.5), (-1, 0, 0)).normal == (1, 0, 0)
    assert pick(rho, mask, (5, 2.5, 2.5), (1, 0, 0)) is None
    assert pick(rho, mask, (5, 0, 0), (0, 1, 0)) is None
