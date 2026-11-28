"""Native-window checks for ForceGrow's interactive workflows."""

from pathlib import Path
from unittest.mock import patch

from forcegrow.ui import app
from forcegrow.ui.camera_ray import OrbitCamera

RESULTS = Path("results/verify")


def historical_view() -> None:
    """Run the original grid and camera so scripted screen positions still align."""
    def view(*args: object, **kwargs: object) -> OrbitCamera:
        return OrbitCamera((24, 6, 6), 52, yaw=.24, pitch=.27)

    with patch.object(app, "OrbitCamera", view), patch("sys.argv", ["forcegrow.ui.app", "--standard-res"]):
        app.main()
