"""Screen-space checks for the next foothold, using only the standard RGB view."""
import math
import numpy as np
from collections import Counter


def surface_kind(patch, mining):
    if min(patch.shape[:2])<8:return None
    r,g,b=patch.astype('f').transpose(2,0,1)
    if not mining:
        # Stone is neutral even where the texture changes. Birch bark
        # commonly has a small tint and dark transverse stripes.
        gray=(np.ptp(patch,axis=2)<=1)&(g>28)&(g<165)
        if gray.mean()>.38 and g[gray].std()>4 and (g<19).mean()<.16:
            return 'stone'


def landing(im,pitch,phase,a,drop=0):
    f=int(a.get('forward',0))-int(a.get('back',0))
    r=int(a.get('right',0))-int(a.get('left',0))
    length=math.hypot(f,r)
    if not length:return None
    ang=math.radians(pitch)
    dx,dz=1.16*r/length,1.16*f/length
    # Check the top of a raised block as well when actually climbing.
    for dy in ([.54,1.54] if a.get('jump') and not drop else [1.54+drop]):
        z=dz*math.cos(ang)+dy*math.sin(ang)
        if z<.3:continue
        x=round(63.5+32*dx/z)
        y=round(63.5+32*(dy*math.cos(ang)-dz*math.sin(ang))/z)
        if not (4<=x<124 and 4<=y<124):continue
        p=im[max(0,y-10):y+10,max(0,x-11):x+11]
        kind=surface_kind(p,phase=='mine')
        if kind:return kind


def with_terrain(base):
    class TerrainDay(base):
        def __init__(self):
            super().__init__()
            self.terrain_counts=Counter()
            self.terrain_turn=None

        def act(self,obs,env,t,s):
            a,name,row=super().act(obs,env,t,s)
            # A tunnel floor is the intended footing when centering a refuge.
            if (self.phase=='night' and name in ('refuge_center','dig_down')
                    and getattr(self,'mine_start',None) is not None and s['sky']<.5):
                self.terrain_turn=None
                a.update(sneak=1,jump=0,sprint=0)
                return a,name,row
            tracking=self.phase=='hunt' and getattr(getattr(self,'line',None),'mode',None)=='pursue'
            if tracking:self.terrain_turn=None
            emergency=name in ('flee','lava_turn','retreat','surface','break_contact','landing_brake')
            if emergency or s['air']<300:
                self.terrain_turn=None
                if name=='surface' or s['air']<300:return a,name,row
            feet=self.feet
            if self.terrain_turn is not None:
                phase,heading,kind,until=self.terrain_turn
                delta=(heading-s['yaw']+180)%360-180
                if t<until and self.phase==phase and abs(delta)>1 and not feet.mode and not a.get('attack'):
                    cmd=env.action_space.no_op()
                    cmd.update(sneak=1,camera=np.array([0,np.clip(delta,-30,30)],'f'))
                    return cmd,'terrain_turn',dict(reason=kind)
                self.terrain_turn=None
            drop=(getattr(feet,'drop',0) or 0) if name=='take_step' else 0
            kind=landing(obs['pov'],s['pitch'],self.phase,a,drop)
            if not kind:return a,name,row
            self.terrain_counts[kind]+=1
            # Cancel motion even during an attack, without interrupting a
            # stationary cut or forcing a turn during a crafting operation.
            a.update(forward=0,back=0,left=0,right=0,sprint=0,jump=0,sneak=1)
            if emergency:
                # Preserve the escape heading change while blocking a bad landing.
                if max(map(abs,a.get('camera',(0,0))))<1:
                    a.update(camera=np.array([0.,30.],'f'))
            elif feet.mode:
                feet.heading=s['yaw']+90
                feet.turns+=1
                feet.mode='look' if feet.top and feet.turns<4 else 'restore'
                feet.hold=0
                feet.peek=False
                feet.cut=False
            elif not tracking and self.phase in ('explore','wood','hunt') and not a.get('attack'):
                heading=s['yaw']+90
                self.terrain_turn=self.phase,heading,kind,t+5
                self.motion=None
                a.update(camera=np.array([0.,30.],'f'))
            return a,'avoid_'+kind,dict(row or {},blocked_action=name,sent_forward=False,
                                         sent_sprint=False,sent_jump=False)

        def summary(self,t,s):
            return dict(super().summary(t,s),terrain_veto=dict(self.terrain_counts))
    return TerrainDay
