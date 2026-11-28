"""Scientific colormaps and solid-aware trilinear vertex stress sampling."""

import matplotlib as mpl
import numpy as np

_X = np.linspace(0, 1, 256)
_COEFFS = {
    name: np.polynomial.polynomial.polyfit(_X, mpl.colormaps[name](_X)[:, :3], 8)
    for name in ("viridis", "turbo", "inferno", "plasma")
}


def map_normalized(values: np.ndarray, cmap: str = "viridis") -> np.ndarray:
    """Map normalized [0, 1] scalars to float32 RGB in [0, 1]."""
    coeff = _COEFFS.get(cmap, _COEFFS["viridis"])
    clamped = np.clip(values, 0.0, 1.0)
    rgb = np.polynomial.polynomial.polyval(clamped, coeff)
    return np.clip(np.moveaxis(rgb, 0, -1), 0.0, 1.0).astype(np.float32)


def colorbar_strip(width: int = 240, height: int = 14, cmap: str = "turbo") -> np.ndarray:
    """Generate a horizontal uint8 RGB colorbar image of shape (height, width, 3)."""
    grad = np.linspace(0.0, 1.0, width, dtype=np.float32)
    row = (map_normalized(grad, cmap) * 255.0).astype(np.uint8)
    return np.broadcast_to(row[None, :, :], (height, width, 3)).copy()


def _trilinear_solid_stress(
    vertices: np.ndarray, stress: np.ndarray, density: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate cell-center stress while excluding zero-stiffness air cells."""
    shape = np.asarray(stress.shape, dtype=np.intp)
    limit = np.maximum(shape - 1, 0).astype(np.float32)
    pos = np.clip(vertices.astype(np.float32) - 0.5, 0.0, limit)
    base = np.minimum(np.floor(pos).astype(np.intp), shape - 1)
    nxt = np.minimum(base + 1, shape - 1)
    frac = pos - base
    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]

    solid_weight = None
    if density is not None and density.shape == stress.shape:
        solid_weight = np.where(density > 0.30, np.clip(density, 0.0, 1.0) ** 2, 0.0).astype(np.float32)
    else:
        positive = stress > 1e-7
        if np.any(positive):
            solid_weight = positive.astype(np.float32)

    weighted_sum = np.zeros(len(vertices), dtype=np.float32)
    total_weight = np.zeros(len(vertices), dtype=np.float32)
    pure_sum = np.zeros(len(vertices), dtype=np.float32)

    for dx, wx in ((0, 1.0 - fx), (1, fx)):
        ix = nxt[:, 0] if dx else base[:, 0]
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            iy = nxt[:, 1] if dy else base[:, 1]
            wxy = wx * wy
            for dz, wz in ((0, 1.0 - fz), (1, fz)):
                iz = nxt[:, 2] if dz else base[:, 2]
                w = wxy * wz
                val = stress[ix, iy, iz]
                pure_sum += w * val
                if solid_weight is not None:
                    sw = w * solid_weight[ix, iy, iz]
                    weighted_sum += sw * val
                    total_weight += sw

    if solid_weight is None:
        return pure_sum
    return np.where(total_weight > 1e-6, weighted_sum / np.maximum(total_weight, 1e-6), pure_sum)


def stress_colors(
    vertices: np.ndarray,
    stress: np.ndarray,
    upper: float,
    *,
    smooth: bool = False,
    density: np.ndarray | None = None,
    cmap: str = "viridis",
) -> np.ndarray:
    """Sample equivalent stress at vertices, clamp to P95, and map to RGB."""
    if smooth and len(vertices):
        value = _trilinear_solid_stress(vertices, stress, density)
    else:
        cells = np.clip(np.floor(vertices).astype(np.intp), 0, np.asarray(stress.shape) - 1)
        value = stress[tuple(np.moveaxis(cells, -1, 0))]
    normalized = np.clip(value / upper, 0, 1) if upper > 0 else np.zeros_like(value)
    return map_normalized(normalized, cmap)
