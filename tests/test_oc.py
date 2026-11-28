"""Acceptance tests for the optimality-criteria density update."""

import numpy as np
import pytest

from forcegrow import config
from forcegrow.fem.grid import DESIGN, SOLID, VOID, Grid
from forcegrow.geom.case import Case
from forcegrow.opt.filter import DensityFilter
from forcegrow.opt.simp import OCUpdater, Optimizer


def test_oc_respects_filtered_volume_move_and_passive_cells() -> None:
    """Compare the committed filtered volume with the target and check all bounds."""
    config.init("cpu", "f64")
    grid = Grid(8, 5, 4)
    density_filter = DensityFilter(grid)
    updater = OCUpdater(density_filter)
    rng = np.random.default_rng(2026)
    mask = np.zeros(grid.element_shape, dtype=np.int32)
    mask[0, :, 0] = SOLID
    mask[2:4, 1:3, :] = VOID
    design = mask == DESIGN
    initial = rng.uniform(0.08, 0.92, grid.element_shape)
    initial[mask == SOLID] = 1
    initial[mask == VOID] = 0
    grid.mask.from_numpy(mask)
    grid.rho.from_numpy(initial)
    density_filter.apply()
    target = 0.92 * np.sum(grid.rho_phys.to_numpy()[design])
    grid.dc.from_numpy(-np.exp(rng.uniform(-3, 3, grid.element_shape)) * design)
    grid.dv.from_numpy(design.astype(np.float64))
    density_filter.backpropagate()

    move = 0.2
    change, reported = updater.update(float(target), move=move)
    density = grid.rho.to_numpy()
    physical = grid.rho_phys.to_numpy()
    volume = np.sum(physical[design])
    relative_error = abs(volume - target) / target
    assert volume <= target
    assert relative_error < 2e-3
    assert reported == pytest.approx(volume, abs=1e-12)
    assert change == pytest.approx(np.max(np.abs(density[design] - initial[design])), abs=1e-12)
    assert np.all(density[design] >= 0)
    assert np.all(density[design] <= 1)
    assert change <= move + 1e-12
    np.testing.assert_array_equal(density[~design], initial[~design])
    np.testing.assert_array_equal(physical[~design], initial[~design])

    density_filter.apply()
    np.testing.assert_array_equal(grid.rho_phys.to_numpy(), physical)
    print(f"OC volume relative error: {relative_error:.3e}; max move: {change:.6f}")


def test_continuation_does_not_stop_at_an_intermediate_penalty() -> None:
    """Use a zero-load case to trigger the density-change rule at each stage."""
    config.init("cpu", "f64")
    optimum = Optimizer.from_case(Case("unloaded", (2, 2, 2)))
    while not optimum.done:
        optimum.step()
    assert [item.penal for item in optimum.history] == [1.0, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert optimum.history[-1].change < 0.01


def test_oc_leaves_grid_intact_when_target_is_infeasible() -> None:
    """Reject a volume below the move-limited minimum without committing a trial."""
    config.init("cpu", "f64")
    grid = Grid(3, 2, 2)
    density_filter = DensityFilter(grid)
    updater = OCUpdater(density_filter)
    grid.rho.fill(0.5)
    grid.dc.fill(-1)
    grid.dv.fill(1)
    density_filter.apply()
    initial = grid.rho.to_numpy()
    physical = grid.rho_phys.to_numpy()

    with pytest.raises(ValueError, match="infeasible"):
        updater.update(0.0)
    np.testing.assert_array_equal(grid.rho.to_numpy(), initial)
    np.testing.assert_array_equal(grid.rho_phys.to_numpy(), physical)
