"""Cell-center equivalent stress for the small-strain SIMP model."""

import numpy as np

from forcegrow import config
from forcegrow.fem.grid import OFFSET
from forcegrow.fem.hex8 import hex8_B, iso_D
from forcegrow.opt.simp import Optimizer

_DB = (iso_D() @ hex8_B(0, 0, 0)).astype(np.float32)


def von_mises(rho: np.ndarray, u: np.ndarray, correction: np.ndarray | None,
              emin: float, penal: float) -> np.ndarray:
    """Evaluate the Hex8 center stress, retaining the displacement correction in differences."""
    nx, ny, nz = rho.shape
    anchor = u[:nx, :ny, :nz]
    sigma = np.zeros((*rho.shape, 6), dtype=np.float32)
    for n, (i, j, k) in enumerate(OFFSET[1:], 1):
        corner = np.s_[i:i+nx, j:j+ny, k:k+nz]
        delta = u[corner] - anchor
        if correction is not None:
            delta += correction[corner] - correction[:nx, :ny, :nz]
        sigma += delta @ _DB[:, 3*n:3*n+3].T
    xx, yy, zz, xy, yz, zx = np.moveaxis(sigma, -1, 0)
    vm = np.sqrt(.5*((xx-yy)**2 + (yy-zz)**2 + (zz-xx)**2) + 3*(xy**2 + yz**2 + zx**2))
    return vm * (emin + rho**penal * (config.E0 - emin))


def solved_stress(
    opt: Optimizer, rho: np.ndarray, *, region: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Pair solved displacement with its density and compute P95 in the selected region."""
    low = opt.pcg.displacement_correction
    vm = von_mises(rho, opt.grid.u.to_numpy(), low.to_numpy() if low is not None else None,
                   opt.pcg.emin, opt.pcg.penal)
    solid = rho > .5
    if region is not None:
        solid &= region
    material = vm[solid]
    return vm, float(np.percentile(material, 95)) if material.size else 0.0
