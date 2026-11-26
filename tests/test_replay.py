"""Test frame alignment when two replay histories stop at different steps."""

import numpy as np

from scripts.replay_compare import History, SECONDS, _sample_index


def test_timeline_holds_last_available_state() -> None:
    """Select the latest saved iteration without ever reading ahead."""
    history = History("A", (1, 1, 1), np.array([0, 2, 5]), np.ones(3), np.ones(3), [])
    assert [history.frame_at(i) for i in (0, 1, 2, 4, 5, 12)] == [0, 0, 1, 1, 2, 2]
    assert _sample_index(0, 3) == 0
    assert _sample_index(SECONDS - 1, 3) == 2
