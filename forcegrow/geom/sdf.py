"""Vectorized signed distance fields in grid units."""

from collections.abc import Callable
from math import isfinite
from typing import Literal

import numpy as np

SDF = Callable[[np.ndarray], np.ndarray]
Vec3 = tuple[float, float, float]


def box(minimum: Vec3, maximum: Vec3) -> SDF:
    """Return the distance to an axis-aligned box, including thin regions."""
    lo = np.asarray(minimum, dtype=np.float64)
    hi = np.asarray(maximum, dtype=np.float64)
    if np.any(lo > hi):
        raise ValueError("Each box minimum must be at most its maximum.")
    center = (lo + hi) * 0.5
    half_size = (hi - lo) * 0.5

    def distance(points: np.ndarray) -> np.ndarray:
        delta = np.abs(points - center) - half_size
        return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(
            np.max(delta, axis=-1), 0
        )

    distance.bounds = (lo, hi)
    return distance


def sphere(center: Vec3, radius: float) -> SDF:
    """Return the signed distance to a sphere."""
    if not isfinite(radius) or radius < 0:
        raise ValueError("Sphere radius must be finite and nonnegative.")
    origin = np.asarray(center, dtype=np.float64)

    def distance(points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(points - origin, axis=-1) - radius

    return distance


def cylinder(
    center: Vec3, radius: float, height: float, axis: Literal["x", "y", "z"] = "y",
) -> SDF:
    """Return the distance to a capped cylinder of the given full height."""
    if not isfinite(radius) or not isfinite(height) or min(radius, height) < 0:
        raise ValueError("Cylinder radius and height must be finite and nonnegative.")
    axes = {"x": 0, "y": 1, "z": 2}
    if axis not in axes:
        raise ValueError("Cylinder axis must be x, y, or z.")
    index = axes[axis]
    radial_axes = [(index + 1) % 3, (index + 2) % 3]
    origin = np.asarray(center, dtype=np.float64)

    def distance(points: np.ndarray) -> np.ndarray:
        local = points - origin
        radial = np.linalg.norm(local[..., radial_axes], axis=-1) - radius
        axial = np.abs(local[..., index]) - 0.5 * height
        outside = np.hypot(np.maximum(radial, 0), np.maximum(axial, 0))
        return outside + np.minimum(np.maximum(radial, axial), 0)

    return distance


def union(a: SDF, b: SDF) -> SDF:
    """Combine two fields by taking the union of their interiors."""
    return lambda points: np.minimum(a(points), b(points))


def intersect(a: SDF, b: SDF) -> SDF:
    """Keep the shared interior of two fields."""
    return lambda points: np.maximum(a(points), b(points))


def subtract(a: SDF, b: SDF) -> SDF:
    """Remove the interior of b from a."""
    return lambda points: np.maximum(a(points), -b(points))


def translate(region: SDF, offset: Vec3) -> SDF:
    """Move the region by offset without changing its local distance field."""
    shift = np.asarray(offset, dtype=np.float64)
    return lambda points: region(points - shift)
