from ctypes import windll, byref, wintypes
import os
import numpy as np
import taichi as ti
from forcegrow import config
from forcegrow.ui.camera_ray import OrbitCamera
from scripts.camera_demo import _CalibrationScene, _plane_hit, _marker_pixel
from scripts.verify import RESULTS

RESULTS.mkdir(parents=True, exist_ok=True)
user = windll.user32
config.init()
name = f"ForceGrow camera validation {os.getpid()}"
w=ti.ui.Window(name,(640,480),vsync=False)
hwnd=user.FindWindowW(None,name)
assert hwnd
s=_CalibrationScene(w); orbit=OrbitCamera((0,0,0),64,pitch=0.8)
for i in range(2):
    s.draw(orbit,None); w.show()
try:
    for x,y in [(215,180),(398,268),(293,208)]:
        s.draw(orbit,None); w.show()
        user.PostMessageW(hwnd,0x0200,0,(y << 16) | x)
        w.get_events()
        xy=w.get_cursor_pos()
        shape=np.array(w.get_window_shape())
        expected=np.array([x,shape[1]-y])
        print('native WM_MOUSEMOVE top-left',x,y,'ggui',xy,flush=True)
        assert np.linalg.norm(xy*shape-expected)<=1
        hit=_plane_hit(orbit.screen_ray(xy,shape)); assert hit is not None
        s.draw(orbit,hit); rendered=_marker_pixel(w, RESULTS / "native_cursor.png")
        print('marker pixel offset',np.linalg.norm(expected-rendered),flush=True)
        assert np.linalg.norm(expected-rendered)<2
finally:
    w.destroy()
