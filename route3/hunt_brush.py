"""Optional hunting experiment. Only clear overhead or face-level vegetation."""
import math
from collections import deque
import numpy as np


def foliage(p):
    r,g,b=p.astype('f').transpose(2,0,1)
    return ((g>1.22*r)&(g>1.35*b)&(g>10)).mean()>.39 and (g<44).mean()>.08


def with_brush(base):
    class BrushDay(base):
        def __init__(self):
            super().__init__()
            self.trail=deque(maxlen=121)
            self.cuts=[]
            self.cut_start=self.last_cut=-1000

        def act(self,obs,env,t,s):
            result=super().act(obs,env,t,s)
            if self.phase!='hunt':return result
            a,name,row=result
            pos=s['x'],s['z']
            self.trail.append((pos,bool(a.get('forward'))))
            im=obs['pov']
            if (name not in ('daylight','hunt_out','hunt_return','hunt_beyond','probe_exit','exit_right')
                    or s['life']<=12 or s['air']<300 or self.feet.mode or s['hand']!='wooden_sword'
                    or not self.line or self.line.mode!='search' or self.h.check.wolves
                    or self.safety.detect_heat(im) or a.get('attack')):
                self.cut_start=-1000
                return result
            if t-self.cut_start>=18:
                if (t-self.last_cut<100 or len(self.trail)<121 or not a.get('forward')
                        or sum(v for _,v in self.trail)<18
                        or max(math.dist(pos,p) for p,_ in self.trail)>1.65
                        or abs(s['pitch'])>16 or abs(s['y']-round(s['y']))>.01):
                    return result
                # A low ceiling can block a one-block climb despite an open crosshair.
                if foliage(im[29:51,49:79]):self.brush_pitch=-32.
                elif foliage(im[52:76,52:76]):self.brush_pitch=0.
                else:return result
                self.cut_start=self.last_cut=t
                self.cuts.append(dict(t=t,pos=pos,yaw=s['yaw'],pitch=self.brush_pitch,swings=0))
            age=t-self.cut_start
            delta=(self.brush_pitch if age<11 else 5.)-s['pitch']
            clear=age<11 and abs(delta)<2 and foliage(im[54:74,54:74])
            if clear:self.cuts[-1]['swings']+=1
            cmd=env.action_space.no_op()
            cmd.update(camera=np.array([np.clip(delta,-30,30),0],'f'),sneak=1,
                       attack=int(clear),forward=int(age>=13))
            return cmd,'clear_brush',dict(age=age,previous=name,sent_attack=bool(clear))

        def summary(self,t,s):
            return dict(super().summary(t,s),brush=self.cuts)
    return BrushDay
