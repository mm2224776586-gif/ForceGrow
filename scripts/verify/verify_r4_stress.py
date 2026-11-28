from taichi.ui.imgui import Gui
from forcegrow.ui import app
import numpy as np
from scripts.verify import RESULTS

RESULTS.mkdir(parents=True, exist_ok=True)

bridge_session = app.BridgeSession
native_window = app.ti.ui.Window
checkbox = Gui.checkbox

def session(*args):
    global state
    state = bridge_session(*args)
    nx, ny, nz = state.case.res
    state.load_ray(np.array([.75*nx, ny+1., .5*nz]), np.array([0., -1., 0.]))
    return state

def checked(self, label, value):
    return checkbox(self, label, value or label == "Von Mises stress")

class Window:
    def __init__(self, *args, **kwargs):
        self.native = native_window(*args, **kwargs)

    def __getattr__(self, key):
        return getattr(self.native, key)

    @property
    def running(self):
        return self.native.running and len(state.optimizer.history) < 30

    def show(self):
        if len(state.optimizer.history) == 30:
            rho, vm, upper = state.stress_frame
            values = vm[state.design_mask & (rho > .5)]
            assert values.size and upper == np.percentile(values, 95)
            self.native.save_image(str(RESULTS / "stress.png"))
            print(f"Design-only P95={upper:.6f} from {values.size} cells")
        self.native.show()

app.BridgeSession = session
app.ti.ui.Window = Window
Gui.checkbox = checked
app.main()
