from taichi.ui.imgui import Gui
from forcegrow.ui import app
import numpy as np
from scripts.verify import RESULTS, historical_view

RESULTS.mkdir(parents=True, exist_ok=True)
S=app.BridgeSession;W=app.ti.ui.Window;check=Gui.checkbox
def session():
 global s
 s=S()
 s.load_ray(np.array([36.,15.,6.]),np.array([0.,-1.,0.]))
 return s
Gui.checkbox=lambda self,label,v:check(self,label, True if label=="Von Mises stress" else v)
class Window:
 def __init__(self,*args,**kw):self.inner=W(*args,**kw)
 def __getattr__(self,k):return getattr(self.inner,k)
 @property
 def running(self):return len(s.optimizer.history)<30
 def show(self):
  if len(s.optimizer.history)==30:
   self.inner.save_image(str(RESULTS / "standard_stress.png"))
   rho,vm,upper=s.stress_frame
   for name,reg in [('left abutment',np.s_[:3,:7,:]),('right abutment',np.s_[-3:,:7,:]),('load',np.s_[34:39,5:8,4:9])]:
    arr=vm[reg][rho[reg]>.5]
    print(name,len(arr),arr.max() if arr.size else 0,'P95',upper)
  self.inner.show()
app.BridgeSession = session
app.ti.ui.Window = Window
historical_view()
