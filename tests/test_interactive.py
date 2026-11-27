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
