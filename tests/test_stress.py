"""Analytic Hex8 patch tests for the displayed equivalent stress."""

import numpy as np

from forcegrow import config
from forcegrow.viz.stress import von_mises
from forcegrow.viz.colormap import stress_colors


def test_affine_center_stress() -> None:
    """Check hydrostatic strain and engineering shear including SIMP scaling."""
    rho = np.array([.5, 1.], np.float32).reshape(2, 1, 1)
    xyz = np.moveaxis(np.indices((3, 2, 2), dtype=np.float32), 0, -1)
    np.testing.assert_allclose(von_mises(rho, xyz, None, .001, 3), 0, atol=1e-6)
    u = np.zeros_like(xyz)
    u[..., 0] = .25 * xyz[..., 1]
    expected = np.sqrt(3) * .25 / (2 * (1 + config.NU)) * (.001 + .999 * rho**3)
    actual = von_mises(rho, u * .75, u * .25, .001, 3)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    colors = stress_colors(np.array([[-1, 0, 0], [2, 0, 0], [1, 1, 1]]), actual, actual.max())
    np.testing.assert_array_equal(colors[1], colors[2])
    assert np.linalg.norm(colors[0] - colors[1]) > .5
