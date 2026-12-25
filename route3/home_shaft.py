"""Navigate to this episode's spawn column and dig a four-arm mine."""
import math
import numpy as np


def at_home(pos,home):
    return abs(pos[0]-home[0])<=3 and abs(pos[1]-home[1])<=3


def turn(s,yaw,pitch):
    return np.clip([pitch-s['pitch'],(yaw-s['yaw']+180)%360-180],-30,30).astype('f')


class Shaft:
    def __init__(self,home,t):
        self.home=tuple(home)
        self.start=self.progress=t
        self.best=1e9
        self.detour=0
        self.tries=self.stable=self.arm=self.step=self.age=self.retry=0
        self.last=self.base=None
        self.mode='return'
        self.events=[]

        self.report=dict(home=self.home)
        self.progress_goal=self.layer=self.pick_reason=None
        self.soil_sample=None
        self.empty_requests=self.swings=0
        self.relaxed=False
        self.spawn_block=tuple(math.floor(v) for v in self.home)
        self.center_start=None

    def stalled(self,t,pos,goal):
        d=math.dist(pos,goal)
        if goal!=self.progress_goal or d<=self.progress_dist-.75:
            self.breach=None
            self.block_sample=None
            self.breaks=0
            self.progress_goal=goal
            self.progress_dist=d
            self.progress_tick=t
        return t-self.progress_tick>=200

    def clear_path(self,t,s,pos,goal):
        # Only punch ahead from stable ground. The stall clock keeps running.
        if (s['air']<300 or s['life']<=10 or math.dist(pos,goal)<1.2
                or abs(round(s['y'])-s['y'])>.02):
            self.breach=self.block_sample=None
            return
        if self.breach is None:
            if self.breaks>=2 or t-self.progress_tick<16:return
            if not self.block_sample or math.dist(pos,self.block_sample[1])>.32:
                self.block_sample=t,pos
                return
            if t-self.block_sample[0]<10:return
            yaw=math.degrees(math.atan2(pos[0]-goal[0],goal[1]-pos[1]))
            self.breach=(t,pos,s['y'],yaw)
            self.breaks+=1
            self.detour_until=self.still=0
            self.report.setdefault('breaches',[]).append([t,pos,yaw,self.breaks])
        start,anchor,y,yaw=self.breach
        dt=t-start
        if dt>=68 or math.dist(pos,anchor)>.45 or abs(s['y']-y)>.1:
            self.breach=self.block_sample=None
            self.best_t=t
            return
        # First clear headroom, then the obstacle in front of the knees.
        pitch=(-18 if self.breaks==1 else 3) if dt<36 else 31
        delta=(yaw-s['yaw']+180)%360-180
        keys=dict(sneak=1,camera=np.clip([pitch-s['pitch'],delta],-30,30).astype('f'))
        if s['hand'] not in ('air','none',''):
            keys['equip']='air'
        elif abs(delta)<2 and abs(pitch-s['pitch'])<2:
            keys['attack']=1
        return keys

    def dig_tool(self,t,s,frame):
        # Standard RGB only. Count actual punches on the same layer.
        if self.pick_reason:return
        previous=self.soil_sample
        self.soil_sample=(t,s['y'])
        if s['air']<300 or s['life']<=10:
            self.pick_reason='unsafe'
        elif s['pitch']<83:
            return 'soil_look',dict(sneak=1,camera=np.array([min(30,88-s['pitch']),0],'f'))
        elif previous is None or previous[0]!=t-1 or abs(previous[1]-s['y'])>.01:
            return 'soil_land',dict(sneak=1)
        else:
            y=round(s['y'])
            if y!=self.layer:
                self.layer=y
                self.swings=0
            p=frame[52:76,52:76].astype('f')
            gray=(np.ptp(p,axis=2)<=6)&(p[:,:,1]>14)
            if gray.mean()>.56 and p[:,:,1].std()>3:
                self.pick_reason='stone_rgb'
            elif self.swings>=24:
                self.pick_reason='hard_block'
            elif s['hand'] not in ('air','none',''):
                if self.empty_requests<8:
                    self.empty_requests+=1
                    return 'empty_hand',dict(sneak=1,equip='air')
                self.pick_reason='no_empty_slot'
            else:
                self.swings+=1
                self.report.setdefault('first_punch',t)
                return 'punch_soil',dict(attack=1,sneak=1)
        self.report.update(pick_reason=self.pick_reason,pick_tick=t,pick_y=s['y'])

    def change(self,t,mode):
        self.mode=mode
        self.age=0
        self.events.append([t,mode,self.arm,self.step])

    def walk(self,s,goal,travel=False):
        dx,dz=goal[0]-s['x'],goal[1]-s['z']
        dist=math.hypot(dx,dz)
        yaw=math.degrees(math.atan2(-dx,dz))
        if travel and self.detour:
            yaw+=(75,-85,110,-115)[(self.tries-1)%4]
            self.detour-=1
        go=abs((yaw-s['yaw']+180)%360-180)<18
        return dict(camera=turn(s,yaw,8 if travel else 0),forward=int(go),
                    sneak=int(not travel or dist<1.4),
                    jump=int(travel and go and dist>1.5 and (self.detour>0 or self.age%16==0)),
                    sprint=int(travel and go and dist>6 and s['food']>7))

    def choose(self,t,s,frame=None):
        self.age+=1
        pos=s['x'],s['z']
        point=(*pos,s['y'])
        steady=(self.last is not None and math.dist(point,self.last)<.012
                and abs(s['y']-round(s['y']))<.015)
        self.stable=self.stable+1 if steady else 0
        self.last=point
        wait=dict(sneak=1)
        if s['air']<300:
            if self.base is not None:return 'stop_flood',dict(jump=1)
            return 'surface',dict(jump=1,forward=1)
        if self.mode=='return':
            inside=at_home(pos,self.home)
            exact=tuple(math.floor(v) for v in pos)==self.spawn_block
            if inside:self.report.setdefault('returned',t)
            if not exact and not (self.relaxed and inside):
                self.center_start=None
                if self.stalled(t,pos,self.home):
                    self.relaxed=True
                    self.report.setdefault('stall_ticks',[]).append(t)
                    self.progress_goal=None
                    self.detour=22
                    self.tries+=1
                    self.progress=t
                if not (inside and self.relaxed):
                    clear=self.clear_path(t,s,pos,self.home)
                    if clear:return 'return_clear',clear
                    distance=math.dist(pos,self.home)
                    if distance<self.best-.3:self.best,self.progress=distance,t
                    if t-self.progress>65 and not self.detour:
                        self.tries+=1
                        self.detour=19
                        self.progress=t
                    return 'return_home',self.walk(s,self.home,True)
            if self.center_start is None:self.center_start=t
            if t-self.center_start>120:return 'stop_center_blocked',wait
            if self.stable<3:return 'home_brake',wait
            # Center the current block, never select another mining waypoint.
            if any(abs(v%1-.5)>.16 for v in pos):
                goal=tuple(math.floor(v)+.5 for v in pos)
                if not at_home(goal,self.home):
                    goal=tuple(c if abs(c-h)<=3 else c+math.copysign(1,h-c)
                               for c,h in zip(goal,self.home))
                return 'center_shaft',self.walk(s,goal)
            assert inside and (exact or self.relaxed)
            self.report.update(drill=t,exact=exact,entry=[s[k] for k in 'xyz'],
                               error_xz=[abs(x-y) for x,y in zip(pos,self.home)])
            self.base=round(s['y'])
            self.center=pos
            self.progress=t
            self.depth=0
            self.change(t,'shaft')
        depth=self.base-s['y']
        if depth>12.3:return 'stop_cave_drop',wait
        if self.mode=='shaft':
            if math.dist(pos,self.center)>.25:return 'stop_shaft_drift',wait
            if t-self.progress>220:return 'stop_shaft_blocked',wait
            if self.stable<2:return 'shaft_settle',wait
            if round(depth)>self.depth:self.depth,self.progress=round(depth),t
            if self.depth<12:
                if s['pitch']<89:return 'shaft_aim',dict(camera=turn(s,s['yaw'],90),**wait)
                if frame is not None:
                    tool=self.dig_tool(t,s,frame)
                    if tool:return tool
                if s['hand']!='wooden_pickaxe':return 'equip_pickaxe',dict(sneak=1,equip='wooden_pickaxe')
                return 'shaft_dig',dict(attack=1,**wait)
            self.change(t,'head')
        if s['hand']!='wooden_pickaxe':return 'equip_pickaxe',dict(sneak=1,equip='wooden_pickaxe')
        if abs(depth-12)>.3:return 'stop_level_change',wait
        if self.mode=='back':
            if math.dist(pos,self.center)>.14:
                if self.age>130:return 'stop_return_blocked',wait
                return 'shaft_back',self.walk(s,self.center)
            if self.stable<2:return 'mine_brake',wait
            self.arm+=1
            self.step=self.retry=0
            if self.arm>=4:return 'stop_four_arms',wait
            self.change(t,'head')
        yaw=90*self.arm
        dx,dz=((0,1),(-1,0),(0,-1),(1,0))[self.arm]
        if self.mode=='move':
            goal=(self.center[0]+dx*(self.step+1),self.center[1]+dz*(self.step+1))
            if math.dist(pos,goal)<.15:
                self.step+=1
                self.retry=0
                self.change(t,'back' if self.step==3 else 'head')
            elif self.age<32:return 'mine_walk',self.walk(s,goal)
            else:
                self.retry+=1
                self.change(t,'head' if self.retry==1 else 'back')
            return 'mine_brake',wait
        pitch=0 if self.mode=='head' else 55
        cam=turn(s,yaw,pitch)
        if max(abs(cam))>1 or self.stable<2:
            self.age=0
            return 'aim',dict(camera=cam,**wait)
        if self.age>=32:self.change(t,'feet' if self.mode=='head' else 'move')
        return 'chop',dict(attack=1,**wait)


def with_shaft(base,shaft_type=Shaft):
    class HomeDay(base):
        extended_return=True
        shaft=None

        def act(self,obs,env,t,s):
            if self.phase!='mine' or s['coal'] or s['torch']:
                return super().act(obs,env,t,s)
            if self.shaft is None:
                self.shaft=shaft_type(self.home,t)
                self.miner.base=None
                self.left=0
            self.signals.begin(t,obs['pov'])
            if self.shaft.mode=='return':
                return self.surface(obs,env,t,s,self.shaft_action)
            return self.shaft_action(obs,env,t,s)

        def shaft_action(self,obs,env,t,s):
            a=env.action_space.no_op()
            reflex=self.safety.reflex(obs['pov'],s,t,False)
            if reflex:
                name,keys=reflex
                self.interventions[name]=self.interventions.get(name,0)+1
                if self.shaft.base is not None and name=='lava_turn':self.reason='shaft_lava'
            else:
                meal=self.meal.interrupt(t,s,a)
                if meal:
                    if getattr(self.shaft,'local_only',False):
                        meal[0].update(sneak=1,jump=0,sprint=0)
                    return meal
                name,keys=self.shaft.choose(t,s,obs['pov'])
                if name.startswith('stop_'):self.reason=name
            if getattr(self.shaft,'local_only',False) and s['air']==300:
                keys=dict(keys,sneak=1,jump=0,sprint=0)
            a.update(keys)
            self.actions[name]+=1
            q=self.shaft
            row=dict(shaft=q.mode,heading=90*q.arm,flat=q.mode not in ('return','shaft','seam'),
                     depth=None if q.base is None else q.base-s['y'],arm=q.arm,
                     home_distance=math.hypot(s['x']-q.home[0],s['z']-q.home[1]),
                     visual=self.signals.notes)
            return a,name,row if t%4==0 or self.signals.notes or self.reason else None

        def summary(self,t,s):
            result=super().summary(t,s)
            result['route']=self.shaft.report if self.shaft else dict(home=self.home)
            if self.shaft:
                result['mining'].update(shaft=vars(self.shaft),budget=12000-self.mine_start)
            return result
    return HomeDay
