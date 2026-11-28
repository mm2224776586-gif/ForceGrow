from forcegrow.ui import app
import taichi as ti
from scripts.verify import RESULTS, historical_view

out = RESULTS / "support_brush"
out.mkdir(parents=True, exist_ok=True)
real_window=ti.ui.Window
real_session=app.BridgeSession
def new_session():
    global session
    session=real_session()
    return session
class ScriptedWindow:
    def __init__(self,*args,**kwargs):
        self.inner=real_window(*args,**kwargs)
        self.frame=-1
        self.initial=session.brush.count
    def __getattr__(self,k):
        return getattr(self.inner,k)
    @property
    def running(self):
        return self.inner.running and (self.frame<10 or len(session.optimizer.history)<16)
    def get_cursor_pos(self):
        return ((.52 if self.frame in (1,4,7) else .5),.53)
    def is_pressed(self,key):
        if key==ti.ui.LMB: return self.frame in (0,1,3,4,6,7)
        if key==ti.ui.SHIFT: return self.frame in (3,4)
        return False
    def show(self):
        if self.frame in (1,4,7):
            print("drag frame", self.frame, "support nodes", session.brush.count,flush=True)
            if self.frame==4: assert session.brush.count==self.initial
            else: assert session.brush.count>self.initial
        if self.frame>7 and len(session.optimizer.history)>=16:
            self.inner.save_image(str(out/"edited_bridge.png"))
        self.inner.show()
        if len(session.optimizer.history)>=4: self.frame+=1
app.BridgeSession=new_session
ti.ui.Window=ScriptedWindow
historical_view()
