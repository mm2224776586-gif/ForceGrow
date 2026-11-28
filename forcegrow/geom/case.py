"""Case definitions and vectorized grid rasterization."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from forcegrow.fem.grid import DESIGN, SOLID, VOID
from forcegrow.geom.sdf import SDF, Vec3

_NODE_TOLERANCE = 0.51


@dataclass
class Support:
    """An SDF region and the displacement components fixed inside it."""

    region: SDF
    dofs: tuple[bool, bool, bool] = (True, True, True)


@dataclass
class Load:
    """An SDF region and the total force shared by its selected nodes."""

    region: SDF
    total_force: Vec3


@dataclass
class Case:
    """The design volume, passive regions and boundary conditions of a case."""

    name: str
    res: tuple[int, int, int]
    design: SDF | None = None
    solid: list[SDF] = field(default_factory=list)
    void: list[SDF] = field(default_factory=list)
    supports: list[Support] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    volfrac: float | None = 0.3
    vol_box_frac: float | None = None
    rmin: float = 1.5
    max_iter: int = 300
    mm_per_cell: float = 1.0
    continuation: bool = True
    heaviside_beta: float = 0.0
    symmetry: tuple[bool, bool, bool] = (False, False, False)


def make_case(builder: Callable[[float], Case], scale: float = 1.0) -> Case:
    """Build a case with the supplied scale in grid units."""
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Case scale must be positive and finite.")
    return builder(scale)


def rasterize(case: Case) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the cell mask, free-DOF mask and nodal force in x/y/z order."""
    if min(case.res) <= 0:
        raise ValueError("Grid dimensions must be positive.")

    cell_centers = np.indices(case.res, dtype=np.float64).reshape(3, -1).T + 0.5
    mask = np.full(len(cell_centers), DESIGN, dtype=np.int32)
    if case.design is not None:
        mask[case.design(cell_centers) > 0] = VOID
    for region in case.solid:
        mask[region(cell_centers) <= 0] = SOLID
    for region in case.void:
        mask[region(cell_centers) <= 0] = VOID

    node_shape = tuple(value + 1 for value in case.res)
    nodes = np.indices(node_shape, dtype=np.float64).reshape(3, -1).T
    free = np.ones((len(nodes), 3), dtype=np.float64)
    forces = np.zeros_like(free)
    for index, support in enumerate(case.supports, 1):
        selected = support.region(nodes) <= _NODE_TOLERANCE
        if not np.any(selected):
            raise ValueError(f"Support {index} in {case.name!r} selected no nodes.")
        free[selected] *= np.logical_not(support.dofs)
    for index, load in enumerate(case.loads, 1):
        selected = np.flatnonzero(load.region(nodes) <= _NODE_TOLERANCE)
        if not selected.size:
            raise ValueError(f"Load {index} in {case.name!r} selected no nodes.")
        total = np.asarray(load.total_force, dtype=np.float64)
        share = total / selected.size
        forces[selected] += share
        # Keep the prescribed total when the uniform share rounds.
        forces[selected[-1]] += total - selected.size * share
    return mask.reshape(case.res), free.reshape(*node_shape, 3), forces.reshape(*node_shape, 3)
