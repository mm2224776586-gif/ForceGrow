"""Strain and stiffness matrices for an eight-node cubic element."""

from itertools import product
from math import sqrt

import numpy as np

from forcegrow.config import E0, NU

# Reference corners in the local node order n = i + 2j + 4k.
_CORNER_SIGNS = np.array(
    [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)],
    dtype=np.float64,
)


def iso_D(E: float = E0, nu: float = NU) -> np.ndarray:
    """Return the float64 isotropic elasticity matrix for engineering shear."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    normal = lam + 2.0 * mu
    return np.array(
        [
            [normal, lam, lam, 0, 0, 0],
            [lam, normal, lam, 0, 0, 0],
            [lam, lam, normal, 0, 0, 0],
            [0, 0, 0, mu, 0, 0],
            [0, 0, 0, 0, mu, 0],
            [0, 0, 0, 0, 0, mu],
        ],
        dtype=np.float64,
    )


def hex8_B(xi: float, eta: float, zeta: float, h: float = 1.0) -> np.ndarray:
    """Return the strain matrix in [xx, yy, zz, xy, yz, zx] order."""
    sx, sy, sz = _CORNER_SIGNS.T
    fx = 1.0 + sx * xi
    fy = 1.0 + sy * eta
    fz = 1.0 + sz * zeta
    # Shape function derivatives include 1/8, then the inverse Jacobian 2/h.
    scale = 1.0 / (4.0 * h)
    dx = scale * sx * fy * fz
    dy = scale * fx * sy * fz
    dz = scale * fx * fy * sz

    B = np.zeros((6, 24), dtype=np.float64)
    B[0, 0::3] = dx
    B[1, 1::3] = dy
    B[2, 2::3] = dz
    B[3, 0::3] = dy
    B[3, 1::3] = dx
    B[4, 1::3] = dz
    B[4, 2::3] = dy
    B[5, 0::3] = dz
    B[5, 2::3] = dx
    return B


def hex8_k0(E: float = E0, nu: float = NU, h: float = 1.0) -> np.ndarray:
    """Integrate the float64 element stiffness by 2×2×2 Gauss quadrature."""
    D = iso_D(E, nu)
    K = np.zeros((24, 24), dtype=np.float64)
    g = 1.0 / sqrt(3.0)
    det_jacobian = (h / 2.0) ** 3
    for xi, eta, zeta in product((-g, g), repeat=3):
        B = hex8_B(xi, eta, zeta, h)
        K += (B.T @ D @ B) * det_jacobian
    return K
