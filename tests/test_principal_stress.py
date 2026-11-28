"""Unit tests for 3D Cauchy stress eigendecomposition and streamline tube generation."""

import numpy as np

from forcegrow.viz.principal_stress import (
    principal_stress_directions,
    streamlines_to_tubes,
    trace_principal_streamlines,
)


def test_principal_stress_uniaxial_tension_and_compression() -> None:
    """Verify principal magnitudes and eigenvector alignment under pure +X tension and -Y compression."""
    rho = np.ones((6, 6, 6), dtype=np.float32)
    sigma = np.zeros((6, 6, 6, 6), dtype=np.float32)
    # Upper half: pure tension along X (+12.0); lower half: pure compression along Y (-8.5)
    sigma[:, 3:, :, 0] = 12.0
    sigma[:, :3, :, 1] = -8.5

    comp_mag, comp_dir, tens_mag, tens_dir = principal_stress_directions(sigma, rho, min_rho=0.5)

    assert np.allclose(tens_mag[:, 3:, :], 12.0, atol=1e-5)
    assert np.allclose(comp_mag[:, 3:, :], 0.0, atol=1e-5)
    # Eigenvectors are sign-indeterminate (+/-1, 0, 0)
    assert np.allclose(np.abs(tens_dir[:, 3:, :, 0]), 1.0, atol=1e-5)

    assert np.allclose(comp_mag[:, :3, :], 8.5, atol=1e-5)
    assert np.allclose(tens_mag[:, :3, :], 0.0, atol=1e-5)
    assert np.allclose(np.abs(comp_dir[:, :3, :, 1]), 1.0, atol=1e-5)


def test_trace_streamlines_and_extrude_tubes() -> None:
    """Verify uniform +X principal field traces smooth trajectories and extrudes valid tube triangles."""
    rho = np.ones((20, 8, 8), dtype=np.float32)
    mag = np.full((20, 8, 8), 5.0, dtype=np.float32)
    dirs = np.zeros((20, 8, 8, 3), dtype=np.float32)
    dirs[..., 0] = 1.0
    # Flip half the signs to verify sign-consistent eigenvector tracing
    dirs[::2, :, :, 0] = -1.0

    lines = trace_principal_streamlines(mag, dirs, rho, num_seeds=6, min_length=8)
    assert len(lines) >= 1
    mesh = streamlines_to_tubes(lines, radius=0.25, sides=6)
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0
    assert mesh.faces.min() >= 0
    assert mesh.faces.max() < len(mesh.vertices)
