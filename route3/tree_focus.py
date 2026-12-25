"""Tree identity, missed-drop recovery and bounded escape for the next run."""
import math
import numpy as np


def angle(x):
    return (x+180)%360-180


class TreeLock:
    bearing=None
    seen=-100
    misses=0
    def select(self,boxes,t,yaw):
        valid=[]
        for b in boxes:
            x,y,u,v,p=b
            if p<.6 and (v-y<max(10,1.12*(u-x)) or (y+v)/2>96):continue
            dx=(x+u)/2-64
            dy=max(y-64,64-v,0)
            valid.append((math.hypot(dx,dy),-p,yaw+math.degrees(math.atan2(dx,32)),b))
        if t-self.seen>40:self.bearing=None
        if self.bearing is not None:
            near=[q for q in valid if abs(angle(q[2]-self.bearing))<=16]
            if near:
                valid=sorted(near,key=lambda q:abs(angle(q[2]-self.bearing)))
            elif self.misses<3:
                self.misses+=1
                return None
            else:self.bearing=None
        if not valid:return None
        _,_,self.bearing,b=valid[0] if self.bearing is not None else min(valid)
        self.misses=0
        self.seen=t
        return b


def openness(im):
    r,g,b=im.astype(float).transpose(2,0,1)
    hot=(r>170)&(g>44)&(r>1.4*g)&(b<60)
    water=(b>1.3*r)&(b>1.2*g)
    if hot.mean()>.03 or water[len(r)//2:].mean()>.22:return -100.
    return float(((g>1.06*r)&(g>1.12*b)).mean() + .5*water[:len(r)//2].mean()
                 -.7*(g<38).mean() - ((r>1.1*g)&(g>1.2*b)).mean())


class Sweep:
    def _start_cut(self,frame,state):
        self.sweep=0
        return super()._start_cut(frame,state)

    def choose(self,frame,s):
        if (self.phase=='pickup' and self.removed and s['log']==self.start_logs
                and self.waits>=4 and self.extra>=8 and self.sweep<24 and s['air']==300
                and s['life']>10 and abs(s['y']-self.cut_pose[1])<.2
                and math.dist(tuple(s[k] for k in 'xyz'),self.cut_pose)<2.35):
            if not self.sweep:
                scores=[openness(frame[20:60,x:x+24]) for x in (4,36)]
                self.side=('left','right')[int(scores[1]>scores[0])]
                if max(scores)<-10:self.sweep=24
            if self.sweep<24:
                self.pickup_key=self.side if self.sweep<9 else 'forward'
                self.sweep+=1
                self.pickup_moves+=1
                self.event='around_stump'
                return 'tree_step'
        return super().choose(frame,s)


class Escape:
    def __init__(self):
        self.turns=[]
        self.until=0
        self.views=None

    def step(self,t,s,frame,turn,force=False):
        pos=s['x'],s['z']
        if self.views is None:
            if t<self.until or (not force and abs(turn)<4):return
            self.turns=[q for q in self.turns if t-q[0]<=100 and math.dist(q[1],pos)<.48]
            if self.turns and self.turns[-1][2]*turn>0:self.turns.pop()
            self.turns.append((t,pos,turn))
            if not force and len(self.turns)<4:return
            self.turns.clear()
            self.views=[]
            self.until=t+216
            self.origin=pos
            self.trial=None
        if t>self.until-36 or math.dist(self.origin,pos)>1.4:
            self.views=None
            self.until=t+16
            return
        # Try an opening as soon as it appears, without reversing the sweep.
        blocked=False
        if self.trial:
            then,origin=self.trial
            if t-then<12:return 0
            blocked=math.dist(origin,pos)<.16
            self.trial=None
        if self.views and not blocked and openness(frame[8:60,20:44])>-.12:
            self.trial=t,pos
            return 0
        if len(self.views)>=12:
            self.views=None
            self.until=t+16
            return
        self.views.append(s['yaw'])
        return 30


def with_trees(base):
    from joint_trunk import predict,torch,shore_features,lava_pixels
    from sprint_day import StumpCut
    class Pickup(Sweep,StumpCut):pass

    class Logs(base.recipe_class):
        def band_action(self,frame,s):
            if self.batch_cue.look(frame) is not None:return None
            return super().band_action(frame,s)

        def reset(self):
            super().reset()
            self.batch.__class__=Pickup

        def choose(self,obs,s):
            if self.batch.__class__ is StumpCut:self.batch.__class__=Pickup
            cmd=super().choose(obs,s)
            if self.phase!='wood':return cmd
            if (self.batch.active or s['air']<300 or s['life']<=10 or self.probe.get('water_recovery')
                    or 'lava_pixels' in self.probe or self.mem.ticks<self.water_recovery_until):
                self.escape.views=None
                self.escape.turns.clear()
                return cmd
            turn=self.batch.yaw_step if cmd=='tree_aim' else (
                -10 if 'left' in cmd else 10 if 'right' in cmd else 0)
            delta=self.escape.step(self.mem.ticks,s,obs['pov'],turn)
            if delta is None:return cmd
            self.wood_counts['escape_scan' if delta else 'escape_walk']+=1
            self.search_exit.clear()
            self.focus=self.lock=None
            self.batch.yaw_step=delta
            s['_tree_target_pitch']=8.
            return 'tree_aim' if delta else 'tree_step'

    class Trees(base):
        recipe_class=Logs
        def __init__(self):
            super().__init__()
            self.wood.escape=Escape()
            self.tree=TreeLock()
            self.climb=None
            v=self.vision

            @torch.inference_mode()
            def look(frame):
                if not v.checked:
                    v.checked=True
                    if shore_features(frame)[0]<=.18 and lava_pixels(frame)<10:
                        v.calls+=1
                        boxes=predict(v.net,torch.from_numpy(np.ascontiguousarray(v.rgb)[None]),v.cut)[0]
                        v.box=self.tree.select(boxes.tolist(),self.now,self.yaw)
                        if v.box:self.signals.count['wood_proposal']+=1
                        if len(boxes)>1:self.signals.count['multiple_trunks']+=1
                return v.box

            def target(frame,close_range=False):
                box=look(frame)
                old=v.original.first_target(frame,close_range=close_range)
                if not box:return None if self.tree.bearing is not None else old
                x,y,u,w,p=box
                cx=(x+u)/4-.5
                if old and abs(old['x']-cx)<max(3,(u-x)/8):return old
                # A box guides approach. Only a confirmed face can initiate a cut.
                width=(u-x)/2
                if width>=20 and (abs(cx-31.5)>2 or not v.original.confirm(frame)['confirmed']):
                    width=19.9
                v.guided+=1
                return dict(x=cx,y=(y+w)/4-.5,width=width,height=(w-y)/2,
                            cue='yolo_far',confidence=p)
            v.look=look
            v.first_target=target

        def act(self,obs,env,t,s):
            self.now,self.yaw=t,s['yaw']
            if self.wood.escape.views is not None:self.tree.bearing=None
            a,name,row=super().act(obs,env,t,s)
            if (self.phase in ('wood','explore') and a.get('jump') and a.get('forward')
                    and s['air']==300 and name in ('forward_jump','forward','tree_step','explore')):
                pos=tuple(s[k] for k in 'xyz')
                if self.climb and t-self.climb[0]<48 and math.dist(pos,self.climb[1])<.45:
                    a.update(jump=0,sneak=1,sprint=0)
                    self.wood.wood_counts['blocked_repeat_jump']+=1
                    if row is not None:row.update(sent_jump=False,sent_sprint=False)
                else:self.climb=t,pos
            return a,name,row
    return Trees
