"""Exercise pause, continuation and reset during a live bridge solve."""

import numpy as np

from forcegrow import config
from forcegrow.ui.app import BridgeSession, State


def test_interactive_session() -> None:
    """Pausing preserves Krylov vectors, and reset restores the initial structure."""
    config.init()
    session = BridgeSession()
    assert session.case.res == (48, 16, 12)
    original = session.grid.rho_phys.to_numpy()
    session.advance()
    session.toggle()
    assert session.state is State.PAUSED
    before = session.grid.u.to_numpy()
    n = session.pcg.iterations
    assert not session.advance()
    np.testing.assert_array_equal(before, session.grid.u.to_numpy())
    assert session.pcg.iterations == n
    session.toggle()
    while not session.optimizer.history:
        session.advance()
    assert not np.array_equal(original, session.grid.rho_phys.to_numpy())
    session.reset()
    assert session.state is State.DIRTY and not session.optimizer.history
    np.testing.assert_array_equal(original, session.grid.rho_phys.to_numpy())
    assert not session.grid.u.to_numpy().any()
    session.advance()
    assert session.state is State.SOLVING

def test_support_brush_regrowth() -> None:
    """Compare edited and untouched bridges and verify reversible paused edits."""
    config.init()
    session = BridgeSession()
    control = BridgeSession()
    ray = (np.array([24., 15., 6.]), np.array([0., -1., 0.]))
    original_free = session.grid.free.to_numpy()
    initial_count = session.brush.count
    session.toggle()
    added = session.brush_ray(*ray)
    assert added == 22 and session.brush.count == initial_count + added
    assert session.state == State.PAUSED and session.resume_state == State.DIRTY
    assert session.brush_ray(*ray) == 0
    assert session.brush_ray(*ray, erase=True) == added
    np.testing.assert_array_equal(original_free, session.grid.free.to_numpy())
    assert session.brush_ray(*ray) == added
    session.toggle()

    for model in (session, control):
        while len(model.optimizer.history) < 10:
            model.advance()
    edited = session.grid.rho_phys.to_numpy()
    baseline = control.grid.rho_phys.to_numpy()
    changed = np.count_nonzero((edited > 0.5) != (baseline > 0.5))
    assert changed > 0
    assert session.brush.count == initial_count + added
    anchored = np.all(session.grid.free.to_numpy() == 0, axis=-1)
    assert not session.grid.u.to_numpy()[anchored].any()
    print(f"Supports {initial_count} + {added}, different solid cells {changed}, "
          f"compliance edited/control {session.optimizer.history[-1].c:.4f}/{control.optimizer.history[-1].c:.4f}")
    # Edit again while solving: the existing density and displacement are the warm start.
    before_u = session.grid.u.to_numpy()
    assert session.brush_ray(np.array([35., 6.5, 18.]), np.array([0., 0., -1.])) > 0
    np.testing.assert_array_equal(edited, session.grid.rho_phys.to_numpy())
    np.testing.assert_array_equal(before_u, session.grid.u.to_numpy())
    assert session.state == State.DIRTY
    session.reset()
    assert session.brush.count == initial_count
    np.testing.assert_array_equal(original_free, session.grid.free.to_numpy())
