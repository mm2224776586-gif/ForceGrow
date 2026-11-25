"""Write indexed OBJ and binary STL meshes in millimeters."""

from math import isfinite
from pathlib import Path
import struct

import numpy as np

from forcegrow.geom.mesh_post import Mesh, vertex_normals

_STL_RECORD = np.dtype(
    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")]
)


def _scaled_vertices(mesh: Mesh, mm_per_cell: float) -> np.ndarray:
    if not isfinite(mm_per_cell) or mm_per_cell <= 0:
        raise ValueError("mm_per_cell must be positive and finite.")
    return mesh.vertices.astype(np.float64, copy=False) * mm_per_cell


def write_obj(mesh: Mesh, path: str | Path, *, mm_per_cell: float = 1.0) -> None:
    """Write indexed vertices, vertex normals and triangles to an OBJ file."""
    vertices = _scaled_vertices(mesh, mm_per_cell)
    normals = vertex_normals(mesh)
    indices = np.repeat(mesh.faces + 1, 2, axis=1)
    with Path(path).open("w", encoding="ascii", newline="\n") as stream:
        stream.write("# ForceGrow coordinates in millimeters\n")
        np.savetxt(stream, vertices, fmt="v %.12g %.12g %.12g")
        np.savetxt(stream, normals, fmt="vn %.9g %.9g %.9g")
        np.savetxt(stream, indices, fmt="f %d//%d %d//%d %d//%d")


def write_stl(mesh: Mesh, path: str | Path, *, mm_per_cell: float = 1.0) -> None:
    """Write a binary little-endian STL with unit face normals."""
    triangles = _scaled_vertices(mesh, mm_per_cell)[mesh.faces]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    np.divide(normals, length, out=normals, where=length > 0)

    records = np.zeros(len(triangles), dtype=_STL_RECORD)
    records["normal"] = normals
    records["vertices"] = triangles
    with Path(path).open("wb") as stream:
        stream.write(b"ForceGrow binary STL, coordinates in millimeters".ljust(80, b"\0"))
        stream.write(struct.pack("<I", len(records)))
        stream.write(records.tobytes())
