from pathlib import Path
import numpy as np
from matplotlib.image import imread
from taichi.ui.imgui import Gui
from forcegrow.ui import app
from forcegrow.geom.mesh_post import weld,keep_largest_component
from scripts.verify import historical_view
S=app.BridgeSession; W=app.ti.ui.Window; button=Gui.button;slider=Gui.slider_int;check=Gui.checkbox
stage=0
output = Path("results/interactive_exports")
existing = set(output.glob("*"))
def session():
    global s
    s=S();return s
def click(self,label):
    button(self,label)
    if stage==1: return label.startswith(('Filter radius','Apply ('))
    return stage==3 and label=='Export smooth OBJ' or stage==4 and label=='Screenshot PNG'
def select(self,label,v,lo,hi):
    return slider(self,label,(9 if label.startswith('Material') else -5) if stage>=1 else v,lo,hi)
Gui.button=click;Gui.slider_int=select
Gui.checkbox=lambda self,label,v:check(self,label,True if label=='Voxel view' and stage>=1 else v)
class Window:
    def __init__(self,*args,**kw):self.inner=W(*args,**kw)
    def __getattr__(self,k):return getattr(self.inner,k)
    @property
    def running(self):return stage<5
    def show(self):
        global stage
        self.inner.show()
        if stage==0 and len(s.optimizer.history)>=4:stage=1
        elif stage==2 and len(s.optimizer.history)>=10:stage=3
        elif stage in (1,3,4):stage+=1
app.BridgeSession=session;app.ti.ui.Window=Window
historical_view()
assert (s.box_fraction,s.radius,s.pcg.emin)==(.09,2.,1e-5)
obj, = set(output.glob("*.obj")) - existing
png, = set(output.glob("*.png")) - existing
xyz=np.array([list(map(float,l.split()[1:])) for l in obj.read_text().splitlines() if l.startswith('v ')])
surf=app.MarchingCubes(s.case.res).from_density(s.grid.rho_phys)
raw=keep_largest_component(weld(surf))
expected=app.export_surface(surf,s.case.solid)
from scipy.spatial import cKDTree
err=cKDTree(expected.vertices).query(xyz)[0].max()
change=cKDTree(raw.vertices).query(xyz)[0].max()
print(obj,png,xyz.shape,len(expected.faces),err,change,imread(png).shape,flush=True)
assert err<1e-5 and change>1e-3 and imread(png).shape[:2]==(540,960)
