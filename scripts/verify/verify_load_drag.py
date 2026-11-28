from time import perf_counter
import numpy as np
import taichi as ti
from taichi.ui.imgui import Gui
from forcegrow.ui import app
from scripts.verify import RESULTS, historical_view

out = RESULTS / "load_drag"
out.mkdir(parents=True, exist_ok=True)
real_cls=app.BridgeSession; real_window=ti.ui.Window; checkbox=Gui.checkbox
def init():
    global s
    s=real_cls()
    return s
Gui.checkbox=lambda self,label,value: checkbox(self,label,True if label=="Drag load" else value)
class ControlledWindow:
    def __init__(self,*a,**kw):
        self.inner=real_window(*a,**kw); self.n=0; self.drag=-1; self.start=None; self.last=False;self.got3=False
    def __getattr__(self,k): return getattr(self.inner,k)
    @property
    def running(self): return self.inner.running and not self.last
    def is_pressed(self,key):
        return key==ti.ui.LMB and (self.n==2 or self.drag in (0,1,2,3))
    def get_cursor_pos(self):
        x=24+min(3,max(0,self.drag))*4.0
        orbit=app.OrbitCamera((24,6,6),52,yaw=.24,pitch=.27)
        fw,right,up=orbit._basis(); v=np.array([x,7,6])-np.asarray(orbit.target)+orbit.dist*fw
        depth=(v@fw)*np.tan(np.radians(orbit.fov_deg/2))
        return (.5+(v@right)/(2*depth*(960/540)), .5+(v@up)/(2*depth))
    def measure(self,label):
        solid=s.grid.rho_phys.to_numpy()>.5;solid[:,6:7,:]=False
        l,r=solid[:24].sum(),solid[24:].sum()
        diff=(solid[:24]!=solid[::-1][:24]).sum()
        print(label,'iteration',len(s.optimizer.history),'L/R',l,r,'different mirror pairs',diff,'force center',s.load.center,flush=True)
        self.inner.save_image(str(out/(label+'.png')))
        return diff
    def show(self):
        if self.drag<0 and len(s.optimizer.history)>=15:
            self.baseline=self.measure('center');self.drag=0; self.start=perf_counter()
        elif self.drag>=0:
            self.drag+=1
            elapsed=perf_counter()-self.start
            if elapsed>=3 and not self.got3:
                self.got3=True
                self.measure('after_3s');print('elapsed',elapsed,flush=True)
            if elapsed>=4.7:
                changed=self.measure('after_drag')
                print('elapsed',elapsed,flush=True)
                assert changed>self.baseline+50 and abs(s.load.center[0]-36)<2
                self.last=True
        self.inner.show();self.n+=1
app.BridgeSession=init;ti.ui.Window=ControlledWindow
historical_view()
