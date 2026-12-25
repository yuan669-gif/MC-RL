"""Optional fixed-map diagnostic only. Keep separate from the general policy.

The agent only sees standard observations. Waypoints come from an offline
terrain hypothesis and are map-specific. Never load a world or seed in act().
"""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from joint_night import run, guard, torch
from wood_recovery import RecoveryDay
from home_shaft import at_home
if __package__:
    from .wood_comparison import SEEDS, report
else:
    from wood_comparison import SEEDS, report

def wrap(angle):
    return (angle+180)%360-180

class WaypointMine:
    extended_return=True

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
        delta=wrap(yaw-s['yaw'])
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

    def __init__(self):
        super().__init__()
        self.routes=json.loads((HERE/'recommended.json').read_text())
        self.reserve_swings=0
        self.first_reserve_swing=None
        self.losses=[]
        # The waypoint shaft can yield cobble before the legacy straight
        # miner has ever chosen an action or initialized its origin.
        self.miner.base=None
        self.home=self.target=None
        self.arrived=self.drilling=self.failed=None
        self.landing=None
        self.settled=0
        self.detour_until=0
        self.tries=0
        self.still=0
        self.past=None
        self.best=1e6
        self.best_t=0
        self.target_no=0
        self.report={}
        self.progress_goal=self.layer=self.pick_reason=None
        self.soil_sample=None
        self.empty_requests=self.swings=0

    def advance(self,t,s,placed):
        if self.phase=='mine' and s['wooden_pickaxe']<self.previous_picks:
            self.losses.append([t,int(s['wooden_pickaxe'])])
        if self.home is None:
            self.home=(s['x'],s['z'])
            self.spawn=[float(s[k]) for k in ('x','y','z','yaw','pitch')]
            route=min(self.routes,key=lambda r:math.dist(self.home,r['home']))
            if math.dist(route['home'],self.home)<=4:
                self.options=route['targets']
                self.target=self.options[0]
            self.report.update(home=self.home,target=self.target)
        return super().advance(t,s,placed)

    def navigate(self,t,s,pos,goal):
        dist=math.dist(pos,goal)
        yaw=math.degrees(math.atan2(pos[0]-goal[0],goal[1]-pos[1]))
        near=dist<1.6
        if self.past and math.dist(pos,self.past)<.025 and abs(wrap(yaw-s['yaw']))<22:
            self.still+=1
        else:self.still=0
        self.past=pos
        if dist<self.best-.35:
            self.best,self.best_t=dist,t
        if t>=self.detour_until and (self.still>=12 or t-self.best_t>=65):
            self.tries+=1
            self.detour=yaw+(80,-85,115,-120)[(self.tries-1)%4]
            self.detour_until=t+16+min(18,self.tries*2)
            self.best_t=t
            self.still=0
        detour=t<self.detour_until
        if detour:
            yaw=self.detour
            near=False
        delta=wrap(yaw-s['yaw'])
        go=abs(delta)<23
        # The same spawn patch can be on the ground or high in a tree.
        # Do not sprint-jump off a canopy on the way to a low shaft.
        if self.arrived is not None and s['y']-self.options[0][2]>12 and s['air']==300:
            return dict(camera=np.clip([32-s['pitch'],delta],-30,30).astype(np.float32),
                        forward=int(go),sneak=1)
        jump=s['air']<300 or (go and (self.still>2 or detour or dist>4 and t%14<3))
        return dict(camera=np.clip([8-s['pitch'],delta],-30,30).astype(np.float32),
                    forward=int(go),jump=int(jump),sneak=int(near and not jump and dist<.85),
                    sprint=int(go and not detour and dist>7 and s['food']>7))

    def act(self,obs,env,t,s):
        if self.phase=='mine' and self.target and not self.failed and hasattr(self,'signals'):
            self.signals.begin(t,obs['pov'])
        if self.phase=='mine' and self.target and not self.drilling and not self.failed and not (s['coal'] or s['torch']):
            result=self.surface(obs,env,t,s,self._act)
        else:
            result=self._act(obs,env,t,s)
        if (self.losses and s['hand']=='wooden_pickaxe' and result[0].get('attack')
                and self.max_picks>=2 and s['wooden_pickaxe']==1):
            self.reserve_swings+=1
            if self.first_reserve_swing is None:self.first_reserve_swing=t
        return result

    def _act(self,obs,env,t,s):
        if self.phase!='mine' or s['torch'] or s['coal'] or ((self.failed or not self.target) and self.pick_reason):
            return super().act(obs,env,t,s)
        pos=(s['x'],s['z'])
        def fallback(reason):
            self.failed=reason
            self.report.update(fallback=reason,fallback_tick=t)
            self.left=0
            print('FALLBACK',t,reason,flush=True)
            return local_dig()
        def send(label,keys,event=False):
            a=env.action_space.no_op()
            a.update(keys)
            self.actions[label]+=1
            detail=dict(target=self.target,home=self.home,tries=self.tries) if event or t%8==0 else None
            return a,label,detail
        def local_dig():
            tool=self.dig_tool(t,s,obs['pov'])
            if tool:return send(*tool)
            return super(WaypointMine,self).act(obs,env,t,s)
        reflex=self.safety.reflex(obs['pov'],s,t,False)
        if reflex:return send(*reflex)
        meal=self.meal.interrupt(t,s,env.action_space.no_op())
        if meal:return meal
        if self.failed:return local_dig()
        if self.arrived is None and at_home(pos,self.home):
            self.arrived=t
            self.report.update(returned=t,error=math.dist(pos,self.home),return_xz=pos,
                               error_xz=[abs(x-y) for x,y in zip(pos,self.home)])
            self.detour_until=0
            self.best=1e6
            print('HOME',t,pos,flush=True)
        if not self.drilling:
            goal=self.home if self.arrived is None else self.target[:2] if self.target else None
            if goal is None:return fallback('no_site')
            if self.stalled(t,pos,goal):
                self.report.update(stalled_at=pos,stalled_goal=goal,last_progress=self.progress_tick)
                return fallback('home_stall' if self.arrived is None else 'site_stall')
            dist=math.dist(goal,pos)
            if self.arrived is None or dist>.19 or s['air']<300:
                self.settled=0
                self.landing=None
                clear=self.clear_path(t,s,pos,goal)
                if clear:return send('return_clear',clear)
                return send('to_site' if self.arrived is not None else 'return_home',self.navigate(t,s,pos,goal))
            # Near-integer Y also occurs during a jump. Require a stationary
            # footprint fully inside the block before committing to the shaft.
            xyz=(*pos,s['y'])
            stable=(self.landing is not None and math.dist(xyz,self.landing)<.012
                    and abs(s['y']-round(s['y']))<.01)
            self.landing=xyz
            self.settled=self.settled+1 if stable else 0
            if self.settled<3:return send('land',dict(sneak=1))
            if not 0<s['y']-self.target[2]<=23:return fallback('height_mismatch')
            self.drilling=t
            self.report.update(site=self.target,drill=t,entry=[s[k] for k in 'xyz'])
            print('DRILL',t,self.report,flush=True)
        if s['air']<300 or s['life']<=10:return fallback('unsafe')
        if s['y']<self.target[2]-2.5 or t-self.drilling>900:return fallback('vein_missed')
        dx,dz=self.target[0]-pos[0],self.target[1]-pos[1]
        if max(abs(dx),abs(dz))>.65:return fallback('drift')
        yaw=math.degrees(math.atan2(-dx,dz))
        delta=wrap(yaw-s['yaw'])
        if max(abs(dx),abs(dz))>.20:
            return send('recenter',dict(camera=np.clip([0,delta],-30,30).astype(np.float32),
                                        forward=int(abs(delta)<20),sneak=1))
        camera=np.clip([85-s['pitch'],delta],-30,30).astype(np.float32)
        if abs(delta)>20 or abs(85-s['pitch'])>2:return send('align_shaft',dict(camera=camera,sneak=1))
        tool=self.dig_tool(t,s,obs['pov'])
        if tool:return send(*tool)
        if s['hand']!='wooden_pickaxe':return send('equip_pickaxe',dict(equip='wooden_pickaxe'))
        return send('coal_drill',dict(attack=1,camera=camera))

    def summary(self,t,s):
        data=super().summary(t,s)
        if self.mine_start is not None:data['mining']['budget']=12000-self.mine_start
        data['mining'].update(losses=self.losses,reserve_attack_ticks=self.reserve_swings,
                              first_reserve_attack=self.first_reserve_swing)
        if self.log_target==3:data['grace']=0
        return dict(data,route=self.report,log_target=self.log_target)

class ReturnHome(WaypointMine,RecoveryDay):
    pass

class Probe(ReturnHome):
    def advance(self,t,s,placed):
        phase=super().advance(t,s,placed)
        return 'end' if phase=='night' else phase

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=[11])
    p.add_argument('--folder',default='probe01')
    p.add_argument('--day',action='store_true')
    p.add_argument('--general',action='store_true',help='Full day without offline waypoints')
    p.add_argument('--review-wood',action='store_true')
    args=p.parse_args()
    if args.general and not args.day:p.error('--general requires --day')
    assert args.folder.isalnum()
    out=HERE/args.folder
    out.mkdir(exist_ok=True)
    if args.review_wood:
        assert not args.day
        args.seeds=SEEDS
    if args.worker is not None:
        torch.set_num_threads(2)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        run(args.worker,RecoveryDay if args.general else ReturnHome if args.day else Probe,out)
        return
    for seed in args.seeds:
        guard()
        if args.review_wood and (out/str(seed)/'result.json').exists():
            continue
        print('START',seed,flush=True)
        cmd=['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed),'--folder',args.folder]
        if args.day:cmd.append('--day')
        if args.general:cmd.append('--general')
        if args.review_wood:cmd.append('--review-wood')
        subprocess.run(cmd,check=True)
        guard()
        print('CLOSED',seed,flush=True)
        if args.review_wood:report(out)
    if args.review_wood:report(out,final=True)
if __name__=='__main__':main()
