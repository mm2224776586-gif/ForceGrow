"""Parametric member illustration for the two tied-arch Studio presets."""

import numpy as np

from cases.bridge import arch_elevation
from forcegrow.geom.mesh_post import Mesh


def bridge_member_mesh(res: tuple[int, int, int]) -> tuple[Mesh, np.ndarray]:
    """Sweep rectangular sections along idealized centerlines in case coordinates."""
    nx, ny, nz = res
    scale = nx / 120
    top = round(17 * scale)
    bottom = min(round(15 * scale), top - 2)
    edge = max(2, round(4 * scale))
    steel = (0.07, 0.36, 0.45)
    rods = (0.25, 0.46, 0.54)
    concrete = (0.59, 0.63, 0.66)
    pieces, tints = [], []

    def member(path, width, depth, color, reference=(0, 0, 1)):
        # Each corner belongs to two faces with different normals.
        points = np.asarray(path, dtype=float)
        tangent = np.gradient(points, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        v = np.cross(tangent, reference)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        u = np.cross(v, tangent) * (width / 2)
        v *= depth / 2
        ring = np.stack((points-u-v, points+u-v, points+u+v, points-u+v), axis=1)
        following = np.roll(ring, -1, axis=1)
        sides = np.stack((ring[:-1], following[:-1], following[1:], ring[1:]), axis=2)
        quads = np.concatenate((ring[:1, ::-1], sides.reshape(-1, 4, 3), ring[-1:]))
        vertices = quads.reshape(-1, 3)
        pieces.append(vertices)
        tints.append(np.broadcast_to(color, vertices.shape))

    deck_y = (top + bottom) / 2
    member([(0, deck_y, nz / 2), (nx, deck_y, nz / 2)], nz, top - bottom, concrete)
    for x in (1.5 * scale, nx - 1.5 * scale):
        member([(x, 0, nz / 2), (x, bottom, nz / 2)], nz, 3 * scale, concrete)

    span = np.linspace(0, nx, 65)
    elevation = arch_elevation(span, nx, ny, top)
    left, right = edge / 2, nz - edge / 2
    for z in (left, right):
        member(np.column_stack((span, elevation, np.full_like(span, z))),
               2.4 * scale, 2.8 * scale, steel)
        for x in span[4::8]:
            member([(x, top, z), (x, arch_elevation(x, nx, ny, top), z)],
                   0.75 * scale, 0.75 * scale, rods)
    for start_z, end_z in ((left, right), (right, left)):
        x = np.linspace(nx / 2 - (right-left) / 2, nx / 2 + (right-left) / 2, 9)
        member(np.column_stack((x, arch_elevation(x, nx, ny, top),
                                np.linspace(start_z, end_z, len(x)))),
               scale, scale, steel, reference=(0, 1, 0))

    vertices = np.concatenate(pieces).astype(np.float32)
    corners = np.arange(len(vertices), dtype=np.int32).reshape(-1, 4)
    faces = corners[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return Mesh(vertices, faces), np.concatenate(tints).astype(np.float32)
