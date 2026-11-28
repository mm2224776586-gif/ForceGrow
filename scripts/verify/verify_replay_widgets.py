import argparse
from pathlib import Path
from time import perf_counter
import tkinter as tk
import numpy as np
from forcegrow import config
from scripts.replay_compare import History, render_frames, Player
parser = argparse.ArgumentParser(description="Check native drag, play and pause controls.")
parser.add_argument("a", type=Path, nargs="?", default=Path("results/bridge_a_headless"))
parser.add_argument("b", type=Path, nargs="?", default=Path("results/bridge_b_headless"))
args = parser.parse_args()
config.init()
a, b = (History.load(path) for path in (args.a, args.b))
steps,images=render_frames(a,b)
root=tk.Tk(); root.attributes('-alpha',0); player=Player(root,steps,images);root.update()
times=[]
for index in (60,15,51,7,37,2,57,22,45,5,59,0):
    target = round(index / 60 * (len(steps) - 1))
    x,y=player.slider.coords(player.index); xx,yy=player.slider.coords(target)
    player.slider.event_generate('<ButtonPress-1>',x=x,y=y); root.update()
    t=perf_counter(); player.slider.event_generate('<B1-Motion>',x=xx,y=yy);root.update()
    player.slider.event_generate('<ButtonRelease-1>',x=xx,y=yy);root.update()
    times.append(1000*(perf_counter()-t))
    assert player.index==target,(player.index,target)
player.button.invoke();root.after(700,root.quit);root.mainloop()
assert player.index>0 and player.started is not None
player.button.invoke();pos=player.index; root.after(420,root.quit);root.mainloop()
assert player.index==pos and player.started is None
print('drag p50/p95/max milliseconds',np.percentile(times,[50,95,100]),'after playback index',pos)
player.view.configure(image="")
player.photo = None
root.destroy()
