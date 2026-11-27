"""Amanatides-Woo traversal of the unit-cell design grid (world origin at zero)."""

from dataclasses import dataclass

import numpy as np
import taichi as ti

from forcegrow.fem.grid import SOLID


@dataclass(frozen=True)
class Hit:
    """World-space entry point, occupied cell and outward entry-face normal."""

    point: tuple[float, float, float]
    cell: tuple[int, int, int]
    normal: tuple[int, int, int]


@ti.kernel
def _trace(rho: ti.template(), mask: ti.template(), origin: ti.types.vector(3, ti.f32),
           direction: ti.types.vector(3, ti.f32)) -> ti.types.vector(5, ti.f32):
    entry, leave = -float("inf"), float("inf")
    axis = -1
    valid = True
    for a in ti.static(range(3)):
        size = ti.static(rho.shape[a])
        if direction[a] == 0:
            if origin[a] < 0 or origin[a] >= size:
                valid = False
        else:
            near = -origin[a] / direction[a]
            far = (size - origin[a]) / direction[a]
            if ti.min(near, far) > entry:
                entry, axis = ti.min(near, far), a
            leave = ti.min(leave, ti.max(near, far))
    result = ti.Vector([-1.0, 0.0, 0.0, 0.0, 0.0])
    t = ti.max(0.0, entry)
    if valid and t < leave:
        pos = origin + t * direction
        cell = ti.Vector.zero(ti.i32, 3)
        step = ti.Vector.zero(ti.i32, 3)
        next_t = ti.Vector([float("inf")] * 3)
        delta = next_t
        face = 0
        for a in ti.static(range(3)):
            cell[a] = ti.floor(pos[a], ti.i32)
            if direction[a] < 0 and pos[a] == cell[a]:
                cell[a] -= 1
            cell[a] = ti.max(0, ti.min(cell[a], rho.shape[a] - 1))
            if direction[a] != 0:
                step[a] = 1 if direction[a] > 0 else -1
                boundary = cell[a] + ti.cast(step[a] > 0, ti.i32)
                next_t[a] = (boundary - origin[a]) / direction[a]
                delta[a] = 1 / ti.abs(direction[a])
                if entry >= 0 and axis == a:
                    face = -(a + 1) * step[a]
        while t < leave and (cell >= 0).all() and (cell < ti.Vector(rho.shape)).all():
            if rho[cell] > 0.5 or mask[cell] == SOLID:
                result = ti.Vector([t, cell[0], cell[1], cell[2], face])
                break
            t = next_t.min()
            face = 0
            for a in ti.static(range(3)):
                if next_t[a] == t:
                    cell[a] += step[a]
                    next_t[a] += delta[a]
                    if face == 0:
                        face = -(a + 1) * step[a]
    return result


def pick(rho_phys: ti.Field, mask: ti.Field, origin: np.ndarray, direction: np.ndarray) -> Hit | None:
    """Return the first occupied cell. Inside starts have zero normal, ties prefer x/y/z."""
    origin, direction = np.asarray(origin, dtype=float), np.asarray(direction, dtype=float)
    if (origin.shape != (3,) or direction.shape != (3,) or not np.isfinite(origin).all()
            or not np.isfinite(direction).all() or not np.any(direction)):
        raise ValueError("Expected a finite 3D ray with nonzero direction.")
    if len(rho_phys.shape) != 3 or mask.shape != rho_phys.shape:
        raise ValueError("Density and mask must share a 3D grid.")
    direction = direction / np.linalg.norm(direction)
    distance, x, y, z, face = _trace(rho_phys, mask, origin, direction)
    if distance < 0:
        return None
    normal = [0, 0, 0]
    if face:
        normal[abs(int(face)) - 1] = 1 if face > 0 else -1
    return Hit(tuple(origin + distance * direction), (int(x), int(y), int(z)), tuple(normal))
