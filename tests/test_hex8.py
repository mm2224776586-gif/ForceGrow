"""Acceptance tests for the eight-node finite element."""

import numpy as np

from forcegrow.fem.hex8 import hex8_B, hex8_k0

_NODES = np.array(
    [(n % 2, n // 2 % 2, n // 4) for n in range(8)],
    dtype=np.float64,
)


def test_stiffness_is_symmetric_and_has_six_near_zero_eigenvalues() -> None:
    """Check symmetry and the dimensions of the nullspace and elastic space."""
    K = hex8_k0()
    assert K.shape == (24, 24)
    assert K.dtype == np.float64
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-12)

    eigenvalues = np.linalg.eigvalsh(K)
    near_zero = np.abs(eigenvalues) < 1e-10 * eigenvalues.max()
    assert np.count_nonzero(near_zero) == 6
    assert np.all(eigenvalues[~near_zero] > 0)


def test_stiffness_annihilates_translations_and_rotations() -> None:
    """Test each of the six prescribed rigid body displacements."""
    K = hex8_k0()
    for axis in np.eye(3):
        translation = np.broadcast_to(axis, _NODES.shape).ravel()
        rotation = np.cross(axis, _NODES - 0.5).ravel()
        assert np.linalg.norm(K @ translation) < 1e-12
        assert np.linalg.norm(K @ rotation) < 1e-12


def test_strain_matrix_recovers_affine_engineering_strain() -> None:
    """Distinguish the three engineering shear components on a scaled cell."""
    h = 2.5
    gradient = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    displacement = (h * _NODES @ gradient.T).ravel()
    strain = hex8_B(0.2, -0.4, 0.6, h) @ displacement
    np.testing.assert_allclose(strain, [1, 5, 9, 6, 14, 10], rtol=0, atol=1e-12)
