"""Check ray geometry and orbit input transitions without opening a window."""

from unittest.mock import Mock

import numpy as np
import taichi as ti

from forcegrow.ui.camera_ray import OrbitCamera


def test_vertical_field_of_view_and_aspect() -> None:
    """The vertical edge angle stays fixed as viewport width changes."""
    camera = OrbitCamera((2, 3, 4), 10, yaw=0, pitch=0, fov_deg=90)
    for viewport in ((900, 450), (450, 900)):
        eye, center = camera.screen_ray((0.5, 0.5), viewport)
        np.testing.assert_allclose(eye, [2, 3, 14])
        np.testing.assert_allclose(center, [0, 0, -1])
        _, corner = camera.screen_ray((1, 1), viewport)
        expected = np.array([viewport[0] / viewport[1], 1, -1])
        np.testing.assert_allclose(corner, expected / np.linalg.norm(expected))


def test_orbit_drag_reentry_zoom_and_reset() -> None:
    """Every new drag starts at its own anchor and reset restores the initial ray."""
    window = Mock()
    pressed = set()
    window.is_pressed.side_effect = pressed.__contains__
    camera = OrbitCamera((4, 3, 2), 30)
    initial = camera.screen_ray((0.2, 0.7), (960, 540))
    pressed.add(ti.ui.RMB)
    window.get_cursor_pos.return_value = (0.2, 0.4)
    camera.update(window, 0.05)
    window.get_cursor_pos.return_value = (0.4, 0.3)
    camera.update(window, 0.05)
    changed = camera.screen_ray((0.2, 0.7), (960, 540))
    assert not np.allclose(changed[1], initial[1])
    pressed.clear()
    camera.update(window, 0.05)
    pressed.add(ti.ui.RMB)
    window.get_cursor_pos.return_value = (0.95, 0.1)
    camera.update(window, 0.05)
    np.testing.assert_allclose(camera.screen_ray((0.2, 0.7), (960, 540)), changed)
    pressed.clear()
    pressed.add("z")
    camera.update(window, 0.05)
    assert camera.dist < 30
    pressed.clear()
    pressed.add("x")
    camera.update(window, 0.05)
    np.testing.assert_allclose(camera.dist, 30)
    pressed.add("f")
    camera.update(window, 0.05)
    np.testing.assert_allclose(camera.screen_ray((0.2, 0.7), (960, 540)), initial)
