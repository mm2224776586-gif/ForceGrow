"""Polynomial approximation of Matplotlib viridis for mesh stress colors."""

import matplotlib as mpl
import numpy as np

_x = np.linspace(0, 1, 256)
_coeff = np.polynomial.polynomial.polyfit(_x, mpl.colormaps["viridis"](_x)[:, :3], 6)


def stress_colors(vertices: np.ndarray, stress: np.ndarray, upper: float) -> np.ndarray:
    """Sample the containing cell at each vertex, clamp to P95, and map to RGB."""
    cells = np.clip(np.floor(vertices).astype(np.intp), 0, np.asarray(stress.shape) - 1)
    value = stress[tuple(np.moveaxis(cells, -1, 0))]
    normalized = np.clip(value / upper, 0, 1) if upper > 0 else np.zeros_like(value)
    rgb = np.polynomial.polynomial.polyval(normalized, _coeff)
    return np.clip(np.moveaxis(rgb, 0, -1), 0, 1).astype(np.float32)
