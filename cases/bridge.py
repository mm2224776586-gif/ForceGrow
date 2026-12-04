"""Matched bridge cases for the navigation-channel experiment."""

import numpy as np

from forcegrow.geom.case import Case, Load, Support
from forcegrow.geom.sdf import SDF, box


def _build(
    scale: float, name: str, channel: tuple[int, int] | None, depth: int | None = None,
    vertical_scale: float | None = None,
) -> Case:
    nx, nz = (max(1, round(size * scale)) for size in (96, 16))
    if depth is not None:
        nz = depth
    if vertical_scale is None:
        vertical_scale = scale
    ny = max(1, round(32 * vertical_scale))
    bottom, top = round(12 * vertical_scale), round(14 * vertical_scale)
    if bottom >= top:
        raise ValueError("Scale must resolve at least one cell through the bridge deck.")
    margin = round(4 * scale)
    return Case(
        name=name,
        res=(nx, ny, nz),
        solid=[box((0, bottom, 0), (nx, top, nz))],
        void=[box((round(channel[0] * scale), 0, 0),
                  (round(channel[1] * scale), bottom, nz))] if channel else [],
        supports=[
            Support(box((0, 0, 0), (0, bottom, nz))),
            Support(box((nx, 0, 0), (nx, bottom, nz))),
        ],
        loads=[Load(box((margin, top, 0), (nx - margin, top, nz)), (0, -1, 0))],
        volfrac=None,
        vol_box_frac=0.06,
        rmin=1.5 * scale,
    )


def build_a(scale: float = 1.0) -> Case:
    """Build the reference bridge with an unrestricted under-deck design region."""
    return _build(scale, "bridge_a", None)


def build_b(scale: float = 1.0) -> Case:
    """Build the same bridge with the middle third kept clear below the deck."""
    return _build(scale, "bridge_b", (32, 64))


def build_c(scale: float = 1.0) -> Case:
    """Build the open bridge with its unit downward load ending at midspan."""
    case = _build(scale, "bridge_c", None)
    _, _, nz = case.res
    top = round(14 * scale)
    case.loads = [Load(box((round(4 * scale), top, 0), (round(48 * scale), top, nz)), (0, -1, 0))]
    return case


def interactive_bridge(high_res: bool = False) -> Case:
    """Build the standard interactive bridge or its 64×24×16 test variant."""
    case = (_build(2 / 3, "bridge_interactive", (32, 64), depth=16, vertical_scale=.75)
            if high_res else _build(.5, "bridge_interactive", (32, 64), depth=12))
    case.rmin = 1.5
    case.max_iter = 120
    case.continuation = False
    return case


def build_wide(scale: float = 1.0) -> Case:
    """Widen only the navigation channel for a separate sensitivity comparison."""
    return _build(scale, "bridge_b_wide", (16, 80))


def arch_elevation(x: np.ndarray, nx: int, ny: int, top: int) -> np.ndarray:
    """Return the showcase rib centerline elevation at span coordinates x."""
    fraction = x / nx
    return top + (ny - top) * 0.78 * 4 * fraction * (1 - fraction)


def _arch_bands(
    scale: float, nx: int, ny: int, nz: int, top: int, edge: int,
) -> tuple[SDF, SDF, SDF, SDF]:
    def profile(points: np.ndarray) -> np.ndarray:
        return arch_elevation(points[..., 0], nx, ny, top)

    def arch_envelope(points: np.ndarray) -> np.ndarray:
        return points[..., 1] - profile(points) - 2 * scale

    def crown_bracing(points: np.ndarray) -> np.ndarray:
        # Two crossing wind braces follow the crowns above the traffic tunnel.
        x, y, z = points.T
        crossing = abs(abs(x - nx / 2) - abs(z - nz / 2))
        return np.maximum.reduce((abs(y - profile(points)) - 1.1 * scale,
                                  crossing - 1.4 * scale, abs(x - nx / 2) - nz / 2))

    def rib_core(points: np.ndarray) -> np.ndarray:
        # Centerline of the outer arch design corridor.
        _, y, z = points.T
        side = np.minimum(abs(z - edge / 2), abs(z - (nz - edge / 2)))
        return np.hypot(side, y - profile(points)) - max(1.0, 1.45 * scale)

    def hanger_core(points: np.ndarray) -> np.ndarray:
        x, y, z = points.T
        spacing = nx / 10
        offset = abs(abs(x - nx / 2) % spacing - spacing / 2)
        side = np.minimum(abs(z - edge / 2), abs(z - (nz - edge / 2)))
        in_span = abs(x - nx / 2) - 0.36 * nx
        return np.maximum.reduce((np.hypot(side, offset) - max(1.1, 1.35 * scale),
                                  in_span, top - y, y - profile(points)))

    return arch_envelope, crown_bracing, rib_core, hanger_core


def initial_arch_density(case: Case) -> np.ndarray:
    """Bias an editable first design towards the ribs if an optimized seed is unavailable."""
    nx, ny, nz = case.res
    scale = nx / 120
    top, edge = round(17 * scale), max(2, round(4 * scale))
    _, crown, rib, hanger = _arch_bands(scale, nx, ny, nz, top, edge)
    points = np.indices(case.res, dtype=np.float32).reshape(3, -1).T + 0.5
    distance = np.minimum.reduce((crown(points), rib(points), hanger(points)))
    weights = np.clip(1.10 - 0.45 * distance, 0.08, 1.0)
    return weights.reshape(case.res)


def build_showcase(scale: float = 1.0) -> Case:
    """High-definition tied-arch suspension bridge spanning a wide central ship channel."""
    nx, ny, nz = round(120 * scale), round(61 * scale), round(20 * scale)
    top = round(17 * scale)
    bottom = min(round(15 * scale), top - 2)  # A one-cell slab disappears at the nodal 0.5 isosurface.
    margin = round(4 * scale)
    edge = max(2, round(4 * scale))
    clearance = box((0, top, edge), (nx, top + round(13 * scale), nz - edge))

    arch_envelope, crown_bracing, rib_core, hanger_core = _arch_bands(scale, nx, ny, nz, top, edge)

    def design(points: np.ndarray) -> np.ndarray:
        # These are admissible bands. Every cell above the deck remains removable.
        bands = np.minimum.reduce((crown_bracing(points) - 1.6 * scale,
                                   rib_core(points) - 3.2 * scale,
                                   hanger_core(points) - 2.0 * scale))
        return np.maximum(arch_envelope(points), np.minimum(points[:, 1] - top, bands))

    crest = round(top + 0.78 * (ny - top))
    wind_patch = box((nx / 2 - 1, crest - 0.6, nz / 2 - 1),
                     (nx / 2 + 1, crest + 0.6, nz / 2 + 1))
    return Case(
        name="bridge_showcase",
        res=(nx, ny, nz),
        design=design,
        solid=[box((0, bottom, 0), (nx, top, nz))],
        void=[box((round(34 * scale), 0, 0), (round(86 * scale), bottom, nz)), clearance],
        supports=[
            Support(box((0, 0, 0), (0, bottom, nz))),
            Support(box((nx, 0, 0), (nx, bottom, nz))),
        ],
        loads=[Load(box((margin, top, 0), (nx - margin, top, nz)), (0, -1.0, 0)),
               Load(wind_patch, (0, 0, 0.035))],
        volfrac=None,
        vol_box_frac=0.056,
        rmin=1.45 * scale,
        max_iter=190,
        continuation=True,
        heaviside_beta=4.0,
        symmetry=(True, False, True),
    )
