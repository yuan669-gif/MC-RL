"""Surface-only motion shield. No grid, line of sight or seed input."""
import math
from collections import Counter
import cv2
import numpy as np
from column_descent import SplitColumn, footprint_clear


def wrap(x):
    return (x+180)%360-180


def canopy(im):
    r,g,b=im[85:126,25:103].astype(float).transpose(2,0,1)
    return (((g>1.25*r)&(g>1.4*b)).mean()>.55 and (g<28).mean()>.08
            and (abs(np.diff(g,axis=1))>18).mean()>.27
            and (im[:40,:,2]>150).mean()>.22)


def scale_depth(base,apex,rise,near=False):
    """Looking vertically down, scale = depth / (depth + change in eye Y).

    Only trust a textured, unambiguous match. Check the nearer half too:
    a far wall or an overhanging ledge can otherwise dominate a match.
    """
    if not 1.05<rise<1.4:return None,0.
    a=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY).astype(np.float32)
    b=cv2.cvtColor(apex,cv2.COLOR_RGB2GRAY).astype(np.float32)
    y,x=np.mgrid[36:57,55:73] if near else np.mgrid[39:56,56:72]
    p=a[y,x]
    if p.std()<6:return None,0.
    scales=np.arange(.50,.981,.01,dtype=np.float32)
    u=63.5+scales[:,None]*(x.ravel().astype('f')-63.5)
    v=63.5+scales[:,None]*(y.ravel().astype('f')-63.5)
    warped=cv2.remap(b,u,v,cv2.INTER_LINEAR)
    def scores(keep):
        target=p[keep]-p[keep].mean()
        q=warped[:,keep.ravel()]
        q=q-q.mean(axis=1,keepdims=True)
        return (q*target).sum(1)/(np.linalg.norm(q,axis=1)*np.linalg.norm(target)+1e-5)
    score=scores(y>0)
    i=int(score.argmax())
    match=float(score[i])
    scale=float(scales[i])
    depth=rise*scale/(1-scale)-1.54
    # Ordinary edges only. Score is normalized correlation, not probability.
    # A deep alternative must compete with the actual peak, not with an
    # adjacent scale of the same 3-block landing.
    if near and .50<=depth<=3.20:
        drop=round(depth)
        if drop in (1,2,3):
            floor,margin,local_limit={1:(.28,.015,.09),2:(.34,.035,.05),
                                      3:(.45,.055,.02)}[drop]
            deep=rise*scales/(1-scales)-1.54>3.5
            if (match>=floor and score[deep].max()<=match-margin and
                    scores(y>=47)[deep].max()<=match+local_limit):
                return drop,match
        return None,match
    if (match<.38 or depth>2.20 or score[scales>=.78].max()>match-.10
            or scores(y>=47)[scales>=.78].max()>match+.03):
        return None,match
    return max(0,round(depth)),match


def leaf(p):
    r,g,b=p.astype(float).transpose(2,0,1)
    return ((g>1.25*r)&(g>1.4*b)).mean()>.45 and (g<35).mean()>.07


def wood_end(p):
    r,g,b=p.astype(float).transpose(2,0,1)
    return ((r>34)&(r>1.06*g)&(r<1.44*g)&(g>1.20*b)&(g<2.1*b)).mean()>.56


def trunk_base(p):
    # During vertical descent a false positive removes the ground itself.
    # Dirt is redder than cut wood even when the canopy shades the block.
    r,g,b=p.astype(float).mean((0,1))
    return wood_end(p) and 1.06*g<r<1.27*g and 1.25*b<g<1.92*b


def bark(p):
    r,g,b=p.astype(float).transpose(2,0,1)
    return ((r>=16)&(r>1.08*g)&(r<1.55*g)&(g>1.18*b)&(b>1)).mean()


def adjacent_wood(im):
    # The end grain under the agent and the side face of the next column
    # have different lighting. Test the side beyond the current footprint.
    scores=[bark(np.rot90(im,k)[23:47,58:70]) for k in range(4)]
    return int(np.argmax(scores)) if max(scores)>.54 else None


def exposed(im):
    # The visible sliver of a log under two layers of leaves can be tiny.
    r,g,b=im[43:58,57:71].astype(float).transpose(2,0,1)
    mask=(r>34)&(r>1.06*g)&(r<1.44*g)&(g>1.20*b)&(g<2.1*b)
    return mask.sum()>=9 and mask.sum(1).max()>=5


def birch_face(p):
    r,g,b=p.astype(float).transpose(2,0,1)
    pale=(r>85)&(r<220)&(abs(r-b)<18)&(abs(g-r)<18)
    return pale.mean()>.48 and (g<60).mean()>.025


class Footing:
    allow_crown_recovery=True
    def __init__(self):
        self.mode=None
        self.count=Counter()
        self.scans=[]
        self.previous=None
        self.stall=0
        self.next_scan=0
        self.climb_until=-1
        self.climb_after=0
        self.top=False
        self.turns=0
        self.steps=0
        self.cut=False
        self.peek=False
        self.trunk=False
        self.from_column=False
        self.split=None
        self.checked_spawn=False
        self.last_hp=0
        self.max_time=440
        self.travel=None
        self.straight=0
        self.pace=Counter()
        self.crown_edge=None
        self.recovery_tick=None
        self.recovery_count=0
        self.recentered=set()
        self.blocked_crossings=set()
        self.origin_y=None
        self.alcoves=set()
        self.wall_opening=False
        self.protect_ledge=False
        self.rejected_edge=None


    def can_walk(self,a,name,s,t,can_probe):
        """Release sneak for one tick while retaining the current support.

        A 0.6-wide footprint may be resting on ANY of the tiles it
        overlaps. Keep every possible trailing tile under the projected
        footprint. Creep across seams until the rear tile is ruled out.
        """
        last=self.travel
        self.travel=None
        if (not can_probe or self.mode or t<self.climb_until+5 or
                name not in ('explore','forward','forward_jump','return_home','to_site',
                             'hunt_out','hunt_return','hunt_beyond')
                or not a.get('forward') or any(a.get(k) for k in
                ('left','right','back','attack','sneak','use'))
                or abs(s['pitch'])>20 or max(map(abs,a.get('camera',(0,0))))>2
                or s['life']<=10 or s['air']<300 or abs(s['y']-round(s['y']))>.005):
            self.straight=0
            return False
        pos=s['x'],s['z']
        self.travel=(t,pos,s['y'],s['yaw'],s['life'],name,False)
        if (not last or last[0]!=t-1 or last[2]!=s['y'] or
                abs(wrap(last[3]-s['yaw']))>1 or last[4]!=s['life'] or last[5]!=name):
            self.straight=0
            return False
        delta=[x-y for x,y in zip(pos,last[1])]
        speed=math.hypot(*delta)
        yaw=math.radians(s['yaw'])
        direction=(-math.sin(yaw),math.cos(yaw))
        if not .025<speed<.225 or sum(x*y for x,y in zip(delta,direction))<.98*speed:
            self.straight=0
            return False
        self.straight+=1
        bucket='walk' if last[-1] else 'creep'
        self.pace[bucket+'_ticks']+=1
        self.pace[bucket+'_blocks']+=speed
        if self.straight<3:return False
        # Ground drag plus walking acceleration, with a margin for
        # rounding and small steering corrections. Never sprint here.
        for p,v,d in zip(pos,direction,delta):
            if abs(v)<1e-6 and abs(d)<1e-6:continue
            q=math.copysign(1,v)*p
            if d*v<0 or (q-.3)%1 + max(.25*abs(v),.6*abs(d)+.12*abs(v))+.04>=1:
                return False
        self.travel=(*self.travel[:-1],True)
        return True

    def start(self,s,t,top):
        self.top=top
        self.peek=False
        self.from_column=False
        self.return_pitch=s['pitch']
        self.heading=round(s['yaw']/90)*90 if top else s['yaw']
        self.start_tick=t
        self.max_time=1100 if top else 75
        self.mode='look'
        self.turns=0
        self.cut=False
        self.stall=0
        self.previous=None

    def recover_crown(self,s,t):
        self.recovery_count+=1
        self.recovery_tick=t
        self.protect_ledge=True
        self.crown_edge=None
        original_pitch=self.return_pitch
        self.start(s,t,True)
        self.return_pitch=original_pitch
        self.heading+=180
        self.move_t=t
        self.mode='look'
        self.max_time=min(1060,3180-t)

    def before(self,im,s,t,env,safety):
        if not self.checked_spawn:
            self.checked_spawn=True
            self.origin_y=s['y']
            if self.allow_crown_recovery and t==0 and s['sky']>.5 and s['air']==300 and canopy(im):
                self.start(s,t,True)
        if not self.mode:return
        if s['air']<300 or safety.detect_heat(im) or s['life']<self.last_hp:
            self.mode=None
            self.next_scan=t+48
            return
        if t-self.start_tick>self.max_time and self.mode!='restore':
            self.mode='restore'
            self.heading=s['yaw']
        self.last_hp=s['life']
        a=env.action_space.no_op()
        a.update(sneak=1)
        def send(name,**keys):
            a.update(keys)
            self.count[name]+=1
            return a,name,dict(top=self.top,step=self.steps)
        def look(pitch):
            return np.clip([pitch-s['pitch'],wrap(self.heading-s['yaw'])],-30,30).astype('f')
        if self.mode=='split':
            if self.split.phase=='both' and t-self.start_tick>self.max_time-155:
                self.split.reason='reserve_craft_time'
                self.mode='restore'
                self.heading=s['yaw']
                return send('end_descent')
            result=self.split.step(im,s,t,send)
            if self.split.reason:
                self.mode='restore'
                self.heading=self.split.heading
            return result
        if self.mode=='restore':
            cam=look(self.return_pitch)
            if max(abs(cam))<1:
                self.mode=None
                self.next_scan=t+38
            return send('restore_view',camera=cam)
        if self.mode=='peek':
            along=math.hypot(s['x']-self.x,s['z']-self.z)
            if along<.46 and t-self.move_t<12:
                return send('peek_trunk',forward=1)
            self.peek=True
            self.mode='look'
            return send('hold_lip')
        if self.mode=='inset':
            # Keep sneak held across seams. A level patch seen from an
            # overhang may be the very leaf supporting the player.
            dx,dz=self.inset[0]-s['x'],self.inset[1]-s['z']
            if math.hypot(dx,dz)<.105 or t-self.move_t>=30:
                self.mode='look'
                self.turns=self.hold=0
                self.cut=self.peek=False
                return send('stop_inset')
            yaw=math.degrees(math.atan2(-dx,dz))
            cam=np.clip([90-s['pitch'],wrap(yaw-s['yaw'])],-30,30).astype('f')
            return send('inset_crown',camera=cam,forward=int(abs(cam[1])<6))
        if self.mode=='cross':
            # Only release sneak over a verified step. Walk off, never
            # sprint-jump across the next block.
            dist=math.hypot(s['x']-self.x,s['z']-self.z)
            if (self.top and t-self.move_t>=8 and dist<.32 and abs(s['y']-self.y)<.01):
                # Flow can see a lower landing through a hole above an
                # obstruction at foot height. Stop after one failed crossing.
                key=(math.floor(self.x),self.y,math.floor(self.z),round(self.heading/90)%4)
                self.mode='look'
                self.peek=self.cut=False
                if key in self.blocked_crossings or self.from_column:
                    self.heading+=90
                    self.turns+=1
                    self.from_column=False
                    if self.turns>=4:self.mode='restore'
                    return send('skip_blocked_crossing')
                self.blocked_crossings.add(key)
                self.mode='back_from_wall'
                self.move_t=t
                self.swings=0
                return send('blocked_crossing')
            if s['y']<self.y-2.05 or t-self.move_t>=20 or dist>=(.37 if self.peek else .67):
                self.mode='settle'
                self.settle=t
            else:
                return send('take_step',forward=1,sneak=int(dist>.79))
        if self.mode=='back_from_wall':
            if t-self.move_t<9 and math.hypot(s['x']-self.x,s['z']-self.z)>.09:
                return send('return_to_support',back=1)
            self.mode='clear'
            self.aim_pitch=57.
            self.logs=s['log']
            self.wall_opening=True
            return send('inspect_obstacle')
        if self.mode=='head_leaf':
            cam=look(0)
            if max(abs(cam))>.6:return send('view_crown_exit',camera=cam)
            if self.swings<12 and leaf(im[55:73,55:73]):
                self.swings+=1
                return send('open_crown_exit',attack=1)
            self.mode='approach_ledge'
            self.move_t=t
            self.swings=0
        if self.mode=='approach_ledge':
            if birch_face(im[53:75,53:75]):self.saw_birch=True
            if t-self.move_t<21 and math.hypot(s['x']-self.x,s['z']-self.z)<1.04:
                return send('sneak_to_ledge',forward=1)
            self.mode='alcove'
        if self.mode=='land_log':
            if s['y']<self.y-1.05 or t-self.move_t>10 or math.hypot(s['x']-self.x,s['z']-self.z)>.84:
                self.mode='secure_log'
                self.settle=t
                return send('brake_on_log')
            return send('step_onto_log',forward=1,sneak=0)
        if self.mode=='secure_log':
            if t-self.settle>12:
                self.mode='trunk_exit'
                self.floor_y=s['y']
                self.down_count=0
                self.swings=0
                self.settle=t
            return send('hold_on_log')
        if self.mode=='trunk_exit':
            # After collecting three logs a tight shaft in the foliage can
            # block the workbench. Follow only the already identified trunk,
            # one block per confirmation. Never continue through soil.
            if abs(s['y']-self.floor_y)>.02:
                self.mode='trunk_settle'
                self.settle=t
                return send('wait_for_support')
            cam=look(90)
            if max(abs(cam))>.5:return send('inspect_trunk_base',camera=cam)
            if t-self.settle<6:return send('check_trunk_base')
            if not self.swings:
                p=im[59:69,59:69]
                centered=max(abs(s[k]%1-.5) for k in ('x','z'))<.215
                if (not centered or not trunk_base(p) or self.down_count>=5 or
                        t-self.start_tick>self.max_time-92 or s['life']<=10):
                    self.mode='clear_exit'
                    self.exit_face=0
                    return send('end_trunk')
            if self.swings>=92:
                self.mode='clear_exit'
                self.exit_face=0
                self.swings=0
                return send('end_trunk')
            self.swings+=1
            return send('lower_on_trunk',attack=1)
        if self.mode=='trunk_settle':
            if t-self.settle>=10:
                if abs(self.floor_y-s['y']-1)>.03:
                    self.mode='restore'
                    return send('stop_descent')
                self.floor_y=s['y']
                self.down_count+=1
                self.mode='trunk_exit'
                self.swings=0
                self.settle=t
            return send('wait_for_support')
        if self.mode=='clear_exit':
            cam=look((0,48)[self.exit_face])
            if max(abs(cam))>.5:return send('inspect_exit',camera=cam)
            if leaf(im[53:75,53:75]) and self.swings<12:
                self.swings+=1
                return send('open_exit',attack=1)
            self.swings=0
            if self.exit_face==1:
                self.mode='restore'
                self.return_pitch=0
                if self.down_count>=3:self.protect_ledge=False
            else:self.exit_face+=1
            return send('exit_ready')
        if self.mode=='alcove':
            # A pale speckled vertical face is visible across the newly
            # opened gap. Cut from this ledge, never step into the shaft.
            if self.swings==-1:
                if t-self.settle<24:
                    return send('reach_drop')
                if self.level==2:
                    # The stump is now exactly one block below us. Require
                    # visible end grain before releasing sneak for pickup.
                    cam=look(math.degrees(math.atan2(2.54,self.face_dist-math.hypot(s['x']-self.x,s['z']-self.z)+.5)))
                    if max(abs(cam))>.6:return send('inspect_stump',camera=cam)
                    if (wood_end(im[61:67,61:67]) and abs(self.y-s['y'])<.01
                            and .28<self.face_dist-math.hypot(s['x']-self.x,s['z']-self.z)<.48
                            and t-self.settle<48):
                        self.mode='land_log'
                        self.x,self.z=s['x'],s['z']
                        self.move_t=t
                        return send('verified_stump')
                if s['log']>=3 or self.level>=2 or (s['log']==self.logs and self.level>0):
                    self.mode='restore'
                    return send('finish_ledge')
                self.level+=1
                self.swings=0
            dist=self.face_dist-(math.hypot(s['x']-self.x,s['z']-self.z))
            if dist<.28 or abs(s['y']-self.y)>.05:
                self.mode='restore'
                return send('hold_ledge')
            # Start at eye height, then cut the lower log and the stump.
            pitch=(0,math.degrees(math.atan2(1.03,dist+.18)),
                   math.degrees(math.atan2(1.54,dist+.46)))[self.level]
            cam=look(pitch)
            if max(abs(cam))>.6:return send('aim_ledge',camera=cam)
            patch=im[60:68,60:68]
            if not self.swings:
                if not (birch_face(im[53:75,53:75]) or birch_face(patch)
                        or (self.saw_birch and np.abs(patch.astype(float).mean(axis=(0,1))-patch.mean()).max()<16
                            and patch.mean()>85)
                        or wood_end(patch) or bark(patch)>.64):
                    self.mode='restore'
                    return send('reject_ledge')
                self.logs=s['log']
            if self.swings>=96 or s['log']>self.logs:
                self.swings=-1
                self.settle=t
                return send('ledge_wait')
            self.swings+=1
            return send('cut_crown_log',attack=1)
        if self.mode=='settle':
            if t-self.settle>=10:
                self.steps+=1
                self.trunk=self.top and wood_end(im[59:69,59:69])
                self.cut=False
                self.peek=False
                self.turns=0
                self.mode='look' if self.top and self.steps<22 and t-self.start_tick<self.max_time-75 else 'restore'
                side=adjacent_wood(im) if self.trunk else None
                if self.just_descended() and self.trunk and .8<self.y-s['y']<2.1:
                    # Stair-step back towards the intact neighboring column.
                    side=2
                self.from_column=False
                if side is not None:
                    self.heading+=side*90
                    self.mode='side'
                    self.level=0
                    self.swings=0
                    self.shaft_y=s['y']
                    self.clears=0
            return send('settle_step')
        if self.mode=='side':
            angle=math.radians(self.heading)
            dx,dz=-math.sin(angle),math.cos(angle)
            # Horizontal distance to the far edge of the block underfoot.
            pos=s['x'] if abs(dx)>.5 else s['z']
            rim=1-pos%1 if dx+dz>0 else pos%1
            pitch=(0.,math.degrees(math.atan2(.93,rim+.18)),
                   math.degrees(math.atan2(1.54,rim+.47)))[self.level]
            cam=look(pitch)
            if abs(s['y']-self.shaft_y)>.1:
                self.mode='restore'
                return send('lost_support')
            if max(abs(cam))>.5:return send('aim_crown_side',camera=cam)
            patch=im[58:70,58:70]
            if not self.swings:
                if leaf(patch) and self.clears<14:
                    self.clears+=1
                    return send('clear_crown_side',attack=1)
                if bark(patch)<.38 and not wood_end(patch):
                    if self.level==0 and bark(im[90:119,56:72])>.48:
                        self.level=1
                        self.clears=0
                        return send('lower_crown_aim')
                    self.mode='restore'
                    return send('recheck_crown_side')
                self.logs=s['log']
                self.old=patch.astype(float)
            if (self.swings>=96 or s['log']>self.logs or
                  self.swings>=72 and np.abs(self.old-patch).mean()>18):
                self.mode='collect_side'
                self.settle=t
                return send('wait_crown_log')
            self.swings+=1
            return send('cut_crown_log',attack=1)
        if self.mode=='collect_side':
            age=t-self.settle
            if self.level==1 and age>=9 and self.split is None:
                self.mode='clear_seam'
                self.clears=0
                return send('prepare_seam')
            if age>=30 or (age>=10 and s['log']>self.logs):
                self.level+=1
                self.swings=self.clears=0
                if self.level<3:
                    self.mode='side'
                else:
                    # A remaining leaf block at eye level prevents entry
                    # even when the wood underneath has been removed.
                    self.mode='passage'
                    self.from_column=True
                    self.clears=0
                    self.peek=False
                    self.cut=True
                    self.aim_pitch=68
                    self.just_cut_log=True
            return send('collect_crown_log',forward=int(self.level>0 and 3<=age<=12))
        if self.mode=='clear_seam':
            cam=look(0)
            if max(abs(cam))>.5:return send('view_headroom',camera=cam)
            r,g,b=im[58:70,58:70].astype(float).transpose(2,0,1)
            if self.clears<15 and ((g>1.25*r)&(g>1.4*b)).mean()>.4:
                self.clears+=1
                return send('clear_headroom',attack=1)
            self.split=SplitColumn(s,self.heading)
            self.mode='split'
            return send('find_seam')
        if self.mode=='passage':
            cam=look(0)
            if max(abs(cam))>.5:return send('check_headroom',camera=cam)
            if self.clears<16 and leaf(im[58:70,58:70]):
                self.clears+=1
                return send('clear_headroom',attack=1)
            self.mode='look'
            return send('verify_next_step')
        if self.mode=='clear':
            cam=look(self.aim_pitch)
            if max(abs(cam))>1:return send('aim_neighbor',camera=cam)
            if not footprint_clear(s,self.heading,self.aim_pitch):
                self.wall_opening=False
                self.mode='look'
                self.cut=True
                self.aim_pitch=68
                self.just_cut_log=False
                return send('keep_support')
            patch=im[58:70,58:70]
            if self.swings==0:
                self.is_log=wood_end(patch)
                self.old=patch.astype(float)
            changed=np.abs(self.old-patch).mean()>28
            if ((not self.is_log and (self.swings>=10 or not leaf(patch)))
                    or self.is_log and (self.swings>=96 or self.swings>=64 and changed)
                    or s['log']>self.logs):
                self.mode='look'
                self.cut=True
                self.just_cut_log=self.is_log
                return send('inspect_opening')
            self.swings+=1
            return send('cut_crown_log' if self.is_log else 'open_leaves',attack=1)
        if self.mode=='look':
            cam=look(90)
            if max(abs(cam))>1:
                self.hold=0
                return send('inspect_floor',camera=cam)
            self.hold=getattr(self,'hold',0)+1
            if self.hold<5:return send('steady')
            self.hold=0
            self.x,self.y,self.z=s['x'],s['y'],s['z']
            self.base=im.copy()
            self.jump=t
            self.drop=None
            self.mode='measure'
            return send('vertical_probe',jump=1)
        age=t-self.jump
        if age==6:
            self.apex=im.copy()
            drift=math.hypot(s['x']-self.x,s['z']-self.z)
            d,score=scale_depth(self.base,im,s['y']-self.y,not self.top)
            self.drop=d if drift<.045 else None
            if self.top and self.drop in (1,2) and score<.56:
                # Newly opened holes have high-contrast sides and very
                # little visible floor. A weak match can span a deep shaft.
                self.drop=None
                self.count['weak_landing']+=1
            self.scans.append([t,self.drop,round(score,3),round(drift,3)])
        if age<14:return send('measure_floor')
        # A tree can also be reached after spawning on the ground. Require
        # two unsuccessful probes on the same elevated leaf platform before
        # transferring to the existing cautious crown descent.
        if (self.allow_crown_recovery and not self.top and self.recovery_count<2 and self.drop is None
                and (self.recovery_tick is None or t-self.recovery_tick>360)
                and 950<t<2710 and s['y']-self.origin_y>=4 and s['sky']>.5 and not s['log']
                and leaf(self.base[66:85,52:76])):
            here=(s['x'],s['y'],s['z'])
            if (self.crown_edge and t-self.crown_edge[0]<=450 and
                    math.dist(here,self.crown_edge[1])<1.25):
                self.recover_crown(s,t)
                return send('recognize_crown')
            self.crown_edge=t,here
        if (self.top and self.recovery_count and self.cut and not self.peek
                and not self.just_cut_log and (self.wall_opening or birch_face(self.base[35:50,58:70]))):
            self.wall_opening=False
            key=math.floor(self.x),self.y,math.floor(self.z),round(self.heading/90)%4
            if key not in self.alcoves:
                self.alcoves.add(key)
                angle=math.radians(self.heading)
                component=(-math.sin(angle),math.cos(angle))
                along=sum(a*b for a,b in zip((self.x,self.z),component))
                self.face_dist=2-along%1
                self.swings=self.level=0
                self.saw_birch=False
                self.mode='head_leaf'
                return send('inspect_trunk_ledge')
        if self.from_column:
            # Require another log end directly ahead, visible over the rim.
            # A block at a 3+ drop is under 7 px wide at this camera FOV.
            patch=self.base[47:57,58:70]
            if wood_end(patch) and wood_end(self.apex[54:60,60:68]):
                self.mode='cross'
                self.move_t=t
                return send('supported_column_step')
            self.from_column=False
        if self.top and self.cut and not self.peek and exposed(self.base):
            self.mode='peek'
            self.move_t=t
            return send('possible_trunk')
        if self.peek:
            # For a narrow hole, the near rim dominates whole-patch flow.
            # At a 128 px square FOV a full block at drop 2 spans about
            # 8.5 px. Cross-check the exposed top and its shrinkage.
            if (s['y']==self.y and math.hypot(s['x']-self.x,s['z']-self.z)<.045 and
                    wood_end(self.base[56:63,60:68]) and wood_end(self.apex[59:63,61:67])):
                self.drop=2
            else:
                self.mode='restore'
                return send('uncertain_landing')
        if self.drop in (1,2) or (not self.top and self.drop==3):
            self.rejected_edge=None
            self.mode='cross'
            self.move_t=t
            return send('step_verified')
        if self.top and self.drop==0 and not self.cut:
            if (self.recovery_count and not footprint_clear(s,self.heading,57.)
                    and len(self.recentered)<4):
                angle=math.radians(self.heading)
                center=(math.floor(s['x']-.98*math.sin(angle))+.5,
                        math.floor(s['z']+.98*math.cos(angle))+.5)
                if center not in self.recentered:
                    self.recentered.add(center)
                    self.inset=center
                    self.mode='inset'
                    self.move_t=t
                    return send('reposition_crown')
            self.mode='clear'
            self.aim_pitch=57.
            self.swings=0
            self.logs=s['log']
            return send('check_neighbor')
        if self.top and self.cut and self.aim_pitch<65 and not self.just_cut_log:
            self.mode='clear'
            self.aim_pitch=68.
            self.swings=0
            self.logs=s['log']
            return send('check_lower_face')
        if not self.top:
            here=(self.x,self.y,self.z)
            if self.rejected_edge and math.dist(here,self.rejected_edge)<.85:
                # Keep control through the turn and check the new exit before
                # returning to tree aiming, which could immediately turn back.
                self.rejected_edge=None
                self.heading=s['yaw']+90
                # Try this direction under the normal sneak shield first.
                # A stationary downward probe still sees the old support.

                self.mode='restore'
                self.hold=0
                self.start_tick=t
                return send('retry_clockwise')
            self.rejected_edge=here
            self.mode='restore'
            return send('avoid_drop')
        self.heading+=90
        self.turns+=1
        self.cut=False
        self.mode='look' if self.top and self.turns<4 else 'restore'
        return send('avoid_drop')

    def just_descended(self):
        return self.from_column or getattr(self,'just_cut_log',False)

    def shield(self,result,s,t,can_probe):
        a,name,row=result
        pos=s['x'],s['z']
        moving=any(a.get(k) for k in ('forward','back','left','right'))
        if s['air']<300 or name=='surface':
            self.previous=None
            self.stall=0
            return result
        if not moving:
            # Movement inertia continues through camera and no-op macros.
            # Do not change the camera height during a held cut.
            if self.previous is not None or t<getattr(self,'brake_until',0):
                a.update(sneak=1,sprint=0,jump=0)
            self.previous=None
            self.stall=0
            return result
        self.brake_until=t+9
        if self.previous and math.dist(self.previous,pos)<.012:
            self.stall+=1
        else:self.stall=0
        self.previous=pos
        # Sneak provides a physical stop at unsupported edges. Only a
        # collision with a raised full block permits a short upward hop.
        if self.can_walk(a,name,s,t,can_probe):
            self.count['supported_walk']+=1
            a.update(sneak=0,sprint=0,jump=0)
            return result
        a.update(sneak=1,sprint=0,jump=0)
        self.count['guarded']+=1
        if not a.get('forward'):return result
        if self.protect_ledge and not self.mode:
            # The far side of a single remaining leaf can be open air.
            # Never apply the ordinary running climb on this ledge.
            if self.stall>=3 and t>=self.next_scan and can_probe:
                self.start(s,t,False)
                self.last_hp=s['life']
                a['forward']=0
            return result
        rad=math.radians(s['yaw'])
        dx,dz=-math.sin(rad),math.cos(rad)
        face=any(abs(v)>.35 and abs((p+.3*math.copysign(1,v))-round(p+.3*math.copysign(1,v)))<.002
                 for p,v in zip(pos,(dx,dz)))
        if self.stall>=2 and t>=self.climb_after and face:
            self.climb_until=t+6
            self.climb_after=t+15
            self.count['climb']+=1
            a['jump']=1
        if t<self.climb_until:
            a['sneak']=0
        elif (self.stall>=3 and not face and t>=self.next_scan and can_probe
              and abs(s['y']-round(s['y']))<.01):
            self.start(s,t,False)
            self.last_hp=s['life']
            a['forward']=0
        return result
