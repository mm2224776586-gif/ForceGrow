"""Bio-inspired hyperboloid double-helix torsion tower (Canton Tower / Shukhov / Euplectella)."""

from math import cos, pi, sin, sqrt
import numpy as np

from forcegrow.geom.case import Case, Load, Support
from forcegrow.geom.sdf import SDF, box


def _hyperboloid_shell(
    cx: float, cz: float, h: float, r_waist: float, flare: float, half_t: float, y0: float, y1: float,
) -> SDF:
    """Signed distance to a doubly-ruled hyperboloid shell r_mid(y) = r_w * sqrt(1 + flare * u^2)."""
    y_w = 0.52 * h
    inv_h = 1.0 / (0.52 * h)

    def sdf(pts: np.ndarray) -> np.ndarray:
        r = np.hypot(pts[..., 0] - cx, pts[..., 2] - cz)
        u = (pts[..., 1] - y_w) * inv_h
        r_mid = r_waist * np.sqrt(1.0 + flare * u * u)
        d_rad = np.abs(r - r_mid) - half_t
        d_y = np.maximum(y0 - pts[..., 1], pts[..., 1] - y1)
        outside = np.hypot(np.maximum(d_rad, 0.0), np.maximum(d_y, 0.0))
        inside = np.minimum(np.maximum(d_rad, d_y), 0.0)
        return outside + inside

    return sdf


def _intersect_sdf(a: SDF, b: SDF) -> SDF:
    return lambda pts: np.maximum(a(pts), b(pts))


def build(scale: float = 1.0) -> Case:
    """Build a hyperboloid ("小蛮腰") hollow shell under 8-point torsion + axial roof load.

    Two prescribed helical cores ensure connectivity; SIMP sizes their surrounding sleeves.
    """
    w = max(28, round(44 * scale))
    h = max(44, round(68 * scale))
    mid = w / 2.0
    r_waist = w * 0.245
    flare = 1.25
    half_t = max(1.45, 1.70 * scale)
    cap_h = max(1.8, 2.2 * scale)

    design_shell = _hyperboloid_shell(mid, mid, h, r_waist, flare, half_t, 0.0, h)
    crown_ring = _hyperboloid_shell(mid, mid, h, r_waist, flare, half_t, h - cap_h, h)
    plinth_ring = _hyperboloid_shell(mid, mid, h, r_waist, flare, half_t, 0.0, cap_h * 0.85)
    crown_safe = _hyperboloid_shell(mid, mid, h, r_waist, flare, half_t - 0.35, h - 1.2, h + 0.5)
    base_sup = _hyperboloid_shell(mid, mid, h, r_waist, flare, half_t + 0.6, -0.5, 0.5)

    # Top radius at y = h
    u_top = (h - 0.52 * h) / (0.52 * h)
    r_top = r_waist * sqrt(1.0 + flare * u_top * u_top)

    def lattice_distance(points: np.ndarray) -> np.ndarray:
        # Integrating d(theta)/dy = 1/r gives 45-degree winding in the
        # unwrapped circumferential/axial plane even at the narrow waist.
        x, y, z = points.T
        u = (y - 0.52 * h) / (0.52 * h)
        radius = r_waist * np.sqrt(1 + flare * u**2)
        twist = 0.52 * h / (r_waist * sqrt(flare)) * np.arcsinh(sqrt(flare) * u)
        theta = np.arctan2(z - mid, x - mid)
        pitch = 2 * pi / 6
        def offset(angle: np.ndarray) -> np.ndarray:
            return np.abs((angle + pitch / 2) % pitch - pitch / 2) * radius / sqrt(2)
        return np.minimum(offset(theta - twist), offset(theta + twist))

    def lattice_design(points: np.ndarray) -> np.ndarray:
        return np.maximum(design_shell(points), lattice_distance(points) - max(1.05, 1.45 * scale))

    def lattice_core(points: np.ndarray) -> np.ndarray:
        radial = design_shell(points) + half_t - max(0.95, 1.12 * scale)
        return np.maximum(radial, lattice_distance(points) - max(0.77, 0.92 * scale))

    n_sym = 8
    lug_pad = max(1.8, 2.3 * scale)
    loads: list[Load] = []
    for k in range(n_sym):
        ang = 2.0 * pi * k / n_sym
        lx = mid + r_top * cos(ang)
        lz = mid + r_top * sin(ang)
        loads.append(
            Load(
                _intersect_sdf(
                    box((lx - lug_pad, h - 0.6, lz - lug_pad), (lx + lug_pad, h + 0.6, lz + lug_pad)),
                    crown_safe,
                ),
                (-sin(ang), -0.22, cos(ang)),
            )
        )

    return Case(
        name="torsion_tower",
        res=(w, h, w),
        design=lattice_design,
        solid=[crown_ring, plinth_ring, lattice_core],
        void=[],
        supports=[Support(base_sup)],
        loads=loads,
        volfrac=0.36,
        rmin=max(1.3, 1.45 * scale),
        max_iter=140,
        continuation=True,
        heaviside_beta=5.0,
        symmetry=(False, False, False),
    )


def interactive_tower() -> Case:
    """Fast 30×48×30 interactive hyperboloid torsion tower for real-time studio viewing."""
    case = build(scale=0.70)
    case.name = "torsion_tower_interactive"
    case.continuation = False
    case.heaviside_beta = 0.0
    case.max_iter = 120
    return case
