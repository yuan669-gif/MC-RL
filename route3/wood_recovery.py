"""Standard RGB, inventory and motion only. Leave the previous runs reproducible."""
import math
import numpy as np
from joint_night import FullDay
from joint_chain import ChainCut, ChainLogs, end_face
from joint_flex import leaf_fraction
from joint_safe import Safety, hot
from wood_batch_controller import break_evidence, xyz
from wood_single_controller import CUT_CHUNKS, NEAR_TRUNK_WIDTH, opening_below
from footing import Footing
from refuge import Refuge
import cv2


def upright(frame):
    """Find an uninterrupted bark band through the horizon, including clipped edges."""
    r,g,b=frame[18:44].astype(float).transpose(2,0,1)
    brown=(r>24)&(r<195)&(r>1.08*g)&(r<1.53*g)&(g>1.16*b)&(b>3)
    cols=brown.mean(axis=0)>.76
    edges=np.flatnonzero(np.diff(np.r_[False,cols,False]))
    groups=[(left,right) for left,right in edges.reshape(-1,2) if 10<=right-left<=52]
    if not groups:return None
    left,right=max(groups,key=lambda v:v[1]-v[0])
    return float((left+right-1)/2),float(right-left)


class SurfaceSafety(Safety):
    def __init__(self):
        super().__init__()
        self.landings=[]
        self.brake_until=0

    def reflex(self,frame,s,t,hunt):
        # Attribute only the impact tick to the fall. A second hit while
        # standing still must still trigger normal combat escape.
        recent=[y for i,y in self.heights if 0<t-i<=18]
        if (recent and self.hp is not None and s['life']<self.hp and
                max(recent)-s['y']>=3 and max(recent[-4:])-s['y']>.5 and s['air']==300):
            self.landings.append([t,round(max(recent)-s['y'],2),float(self.hp-s['life'])])
            self.hp=s['life']
            self.heights.clear()
            if self.kind=='flee':self.until=0
            self.brake_until=t+10
        # The base class uses hunt only to turn away from dark frames.
        # Keep the damage, lava and landing checks active under a canopy.
        result=super().reflex(frame,s,t,False)
        if not result and t<self.brake_until and s['air']==300:
            return 'landing_brake',dict(sneak=1)
        return result

    @staticmethod
    def detect_heat(frame):
        if not hot(frame):
            return False
        # Tiny yellow crop tips interspersed with green. Retain the original
        # immediate reflex for large patches and red/orange cores.
        r,g,b = frame[50:,12:-12].astype(np.int16).transpose(2,0,1)
        mask = (r>180)&(g>50)&(g<190)&(r*10>g*13)&(b<60)
        if mask.sum() >= 80:
            return True
        mask[:34] = False
        green = (g>1.3*r)&(g>1.5*b)
        return not (green.mean()>.20 and mask.sum()<48 and
                    (g[mask]>.61*r[mask]).mean()>.86 and (g[mask]<.5*r[mask]).sum()<3)


class HoldCut(ChainCut):
    @property
    def protect_pickup(self):
        return self.phase in ('verify','pickup')

    def _finish(self,reason,state):
        if reason=='pickup_timeout' and self.phase=='pickup' and self.landing_wait<5:
            self.landing_wait+=1
            self.event='settle_pickup'
            return 'noop'
        return super()._finish(reason,state)

    def _start_cut(self, frame, state):
        self.landing_wait = 0
        self.realign = None
        self.rescue_pose = None
        self.prior_chunks = 0
        self.changed_run = 0
        return super()._start_cut(frame, state)

    def _record(self, reason, state):
        super()._record(reason, state)
        self.attempts[-1].update(attack_ticks=8*(self.prior_chunks+self.cut_chunks),
                                 restarted=bool(self.prior_chunks))

    def choose(self, frame, state):
        if state['life']>=8 and state['air']>=290:
            if (self.phase=='pickup' and self.landing_wait>=3 and not self.cut_offset
                    and state['log']==self.start_logs and self.removed and abs(self.cut_pitch)<20):
                face=end_face(frame)
                if face and 32<face[1]<54 and abs(face[0]-31.5)<10:
                    # A stump can obstruct the dropped log. Cut the confirmed
                    # lower block before abandoning the current column.
                    self._record('blocked_by_stump',state)
                    self.anchor=self.trunk_pose=xyz(state)
                    self.phase='scan'
                    self.cut_offset=1
                    self.pitches=[p for p in self.pitches if p[0]!=1]
                    self.yaw_step=float(np.clip(math.degrees(math.atan2(face[0]-31.5,16)),-30,30))
                    state['_tree_target_pitch']=min(78.,state['pitch']+math.degrees(math.atan2(face[1]-31.5,16)))
                    self.event='recover_stump'
                    self.rescue_pose=self.trunk_pose
                    return 'tree_aim'
            if self.phase=='scan' and self.rescue_pose is not None:
                self.rescue_pose=None
                if math.dist(xyz(state),self.trunk_pose)<.25 and self.confirm(frame):
                    self.event='reacquired_stump'
                    return self._start_cut(frame,state)
            if self.phase=='pickup' and state['log']>self.start_logs and self.tried_jump:
                # After walking around a collision the old pitch is no longer
                # relative to the current eye. Look back at the same column.
                angle=math.radians(self.yaw)
                dx=self.cut_pose[0]-state['x']-(self.standoff+.5)*math.sin(angle)
                dz=self.cut_pose[2]-state['z']+(self.standoff+.5)*math.cos(angle)
                if .45<math.hypot(dx,dz)<2.5:
                    self.realign=math.degrees(math.atan2(-dx,dz))
                    self.trunk_pose=xyz(state)
            if self.phase=='scan' and self.realign is not None:
                turn=(self.realign-state['yaw']+180)%360-180
                if abs(turn)>3:
                    self.yaw_step=float(np.clip(turn,-30,30))
                    state['_tree_target_pitch']=state['pitch']
                    self.event='face_after_pickup'
                    return 'tree_aim'
                self.realign=None
                self.trunk_pose=xyz(state)
        # Delegate all safety, inventory, re-anchoring, vine clearing and
        # pickup motion to the original single-log controller.
        if (self.phase not in ('cut','verify') or self.cut_chunks<self.minimum_chunks
                or state['log']>self.start_logs or state['life']<8 or state['air']<290
                or math.dist(xyz(state), self.cut_pose)>.22
                or abs((state['yaw']-self.yaw+180)%360-180)>.5):
            return super().choose(frame, state)
        e = break_evidence(self.reference, frame, first_cut=True)
        delta, fraction = e['patch_change'], e['changed_fraction']
        opened = abs(self.cut_pitch)<15 and opening_below(self.reference, frame)
        candidate = opened or e['removed'] or (delta>=14 and fraction>=.40)
        self.changed_run = self.changed_run+1 if candidate else 0
        self.event = None
        if self.phase=='verify':
            if candidate:
                # Keep this tree through the existing 24 tick wait and short
                # forward pickup. Inventory gain takes priority at every step.
                self.phase = 'pickup'
                self.removed = True
                self.event = 'gap_pickup'
                return 'noop'
            if not self.prior_chunks and (delta<6 or delta<10 and self.confirm(frame)):
                self.prior_chunks = self.cut_chunks
                self.cut_chunks = 0
                self.event = 'restart_hold'
        elif ((delta>=45 and fraction>=.78) or
              (self.cut_chunks>=10 and self.changed_run>=2) or
              (self.cut_chunks>=CUT_CHUNKS and candidate)):
            self.phase = 'verify'
            self.event = 'check_gap'
            return 'noop'
        elif candidate:
            self.event = 'hold_through_cracks'
        self.phase = 'cut'
        if self.cut_chunks>=CUT_CHUNKS:
            # Keep the existing bounded static re-aim when there was no gap.
            return super().choose(frame,state)
        self.cut_chunks += 1
        return 'chop'


class CloseLogs(ChainLogs):
    def reset(self):
        super().reset()
        self.batch.__class__ = HoldCut
        self.lock = None
        self.next_lock = 0
        self.focus = None
        self.focus_until = 0
        self.band_until = 0
        self.band_pause = 0

    def band_action(self,frame,s):
        band=upright(frame)
        if not band or abs(s['pitch'])>16 or self.mem.ticks<self.band_pause:return None
        x,width=band
        # A dirt wall cut off by the side of the image also makes a long
        # brown band. Do not let it pull against a distinct visible log.
        target=self.probe.get('first_target')
        if (target and target.get('height',0)>=8 and target.get('width',0)>=3
                and (x-width/2<0 or x+width/2>63)
                and abs(x-target['x'])>(width+target['width'])/2+3):
            self.band_until=0
            self.probe['edge_band_conflict']=True
            return None
        t=self.mem.ticks
        if not self.band_until:self.band_until=t+104
        if t>=self.band_until:
            self.band_pause=t+96
            self.band_until=0
            return None
        if abs(x-31.5)>max(2.,width*.18):
            self.batch.yaw_step=float(np.clip(math.degrees(math.atan2(x-31.5,16)),-30,30))
            s['_tree_target_pitch']=s['pitch']
            self.probe['first_target_action']='lock_bark_band'
            return 'tree_aim'
        if width>=NEAR_TRUNK_WIDTH and self.batch.confirm(frame):
            if self.pending=='tree_step':return 'noop'
            cut=self.batch.start(frame,s,standoff=14./width)
            if cut:
                self.probe['first_target_action']='confirm_bark_band'
                self.band_until=0
                return cut
        if width<NEAR_TRUNK_WIDTH and self.search_stalls<2:
            self.probe['first_target_action']='approach_band'
            return 'tree_step'

    def guide(self,frame,s,cmd):
        # Bridge a short detector dropout after centering a trunk. Estimate
        # only the bearing, and re-check the material before starting a cut.
        t=self.mem.ticks
        target=self.probe.get('first_target')
        if target and target['width']>=9 and target['height']>=14:
            x=target['x']-31.5
            bearing=s['yaw']+math.degrees(math.atan2(x,16))
            if not self.focus or abs((bearing-self.focus[0]+180)%360-180)>28:
                self.focus_until=t+64
            self.focus=(bearing,xyz(s),target['width'])
            if self.probe.get('first_target_action')=='approach':
                self.focus_until=t+40
            if (abs(x)<2 and cmd.startswith('turn') and self.pending=='noop'
                    and t<self.focus_until):
                self.approach_steps=0
                self.approach_origin=None
                self.probe['first_target_action']='continue_near_approach'
                return 'tree_step'
        if not self.focus or t>=self.focus_until or not cmd.startswith(('turn','aim','look')):
            return cmd
        yaw,pos,width=self.focus
        if math.dist(pos,xyz(s))>1.4:return cmd
        turn=(yaw-s['yaw']+180)%360-180
        if abs(turn)>32:return cmd
        if abs(turn)>4:
            self.batch.yaw_step=float(np.clip(turn,-30,30))
            s['_tree_target_pitch']=s['pitch']
            self.probe['first_target_action']='refocus_near'
            return 'tree_aim'
        if target is None and width>=12 and self.batch.confirm(frame):
            self.probe['first_target_action']='recheck_bark'
            return 'tree_step'
        return cmd

    def choose(self, obs, s):
        was_active = self.batch.active
        cmd = super().choose(obs,s)
        if (self.phase!='wood' or was_active or self.batch.active or s['air']<300
                or s['life']<10 or self.probe.get('water_recovery') or 'lava_pixels' in self.probe
                or self.mem.ticks < self.water_recovery_until
                or self.probe.get('first_target_action')=='search_stall_escape'
                or cmd=='tree_aim' or self.mem.ticks<self.next_lock):
            self.lock = None
            return cmd
        if not hasattr(self.batch_cue,'look'):
            return cmd
        frame = obs['pov']
        t = self.mem.ticks
        if not self.lock:
            align=self.band_action(frame,s)
            if align:return align
        if self.lock is None:
            # Only intervene when search is steering away from a nearby
            # obstructed view. A detector box alone never authorizes a cut.
            if abs(s['pitch'])>24:
                return cmd
            box = self.batch_cue.look(frame)
            if box is None:
                return self.guide(frame,s,cmd)
            x,y,u,v,score = box
            if (u-x<2*NEAR_TRUNK_WIDTH or v-y<32 or score<.42 or
                    not cmd.startswith(('turn_', 'aim_', 'look_'))):
                return self.guide(frame,s,cmd)
            # Green veil in front of a brown vertical band, including vines
            # slightly off the crosshair. Avoid clearing solid grass banks.
            r,g,b=frame[16:44,12:52].astype(float).transpose(2,0,1)
            mixed=((g>1.15*r)&(g>1.4*b)).mean()>.16 and ((r>1.09*g)&(g>1.2*b)).mean()>.10
            if leaf_fraction(frame)<.20 and not mixed and not self.batch.confirm(frame):
                return self.guide(frame,s,cmd)
            self.lock = (t,xyz(s),0)
            self.batch.yaw_step = float(np.clip(math.degrees(math.atan2((x+u)/2-64,32)),-30,30))
            s['_tree_target_pitch'] = s['pitch']
            self.probe['first_target_action'] = 'align_vine'
            return 'tree_aim'
        start,pos,clears = self.lock
        if t-start<=56 and math.dist(pos,xyz(s))<.30:
            if leaf_fraction(frame)<.20 and self.batch.confirm(frame):
                self.lock = None
                self.next_lock = t+96
                cut = self.batch.start(frame,s,standoff=14./NEAR_TRUNK_WIDTH)
                if cut:
                    self.probe['first_target_action'] = 'confirmed_after_vine'
                    return cut
            elif clears<3 and leaf_fraction(frame)>=.20:
                self.lock = (start,pos,clears+1)
                self.probe['first_target_action'] = 'clear_vine'
                return 'chop'
        self.lock = None
        self.next_lock = t+96
        return cmd


class RecoveryDay(FullDay):
    log_target=3

    def __init__(self):
        super().__init__()
        self.wood.__class__ = CloseLogs
        self.wood.reset()
        self.wood.pick_target=1
        self.safety = SurfaceSafety()
        self.progress = None
        self.feet = Footing()
        self.descent=None
        self.refuge=Refuge()
        self.night.adaptive=True
        self.limits=self.limits.copy()

    def early_refuge(self,t,s):
        if self.phase!='wood':return False
        return self.refuge.ready(s,t,self.feet.mode or self.wood.batch.active or
                self.wood.lock is not None or self.safety.until>t or
                (self.safety.hp is not None and s['life']<self.safety.hp) or
                self.safety.brake_until>t or self.wood.pending=='chop')

    def shore_search(self,obs,env,t,s):
        r=self.refuge
        if (not r.coastal or r.seeking or self.feet.mode or s['log']
                or self.wood.batch.active or self.wood.lock is not None
                or self.safety.until>t or self.safety.brake_until>t):
            return
        frame=obs['pov']
        if self.safety.detect_heat(frame) or (self.safety.hp is not None and s['life']<self.safety.hp):
            return
        # A strong tree proposal returns control to the original alignment
        # and cutting policy. Sand and water alone never authorize a cut.
        if s['air']==300 and abs(s['pitch'])<25 and (t%8==0 or r.rays):
            low=cv2.resize(frame,(64,64),interpolation=cv2.INTER_AREA)
            self.vision.begin(frame)
            box=self.vision.look(low)
            hit=upright(low) is not None or (box and box[-1]>=.60 and box[3]-box[1]>=18)
            r.tree_hits=r.tree_hits+1 if hit else 0
            if r.tree_hits>=2:
                r.coastal=False
                r.last_tree=t
                r.rays.clear()
                r.bearing=None
                r.evidence['return_to_wood']=t
                return
        self.safety.reflex(frame,s,t,False)
        self.motion=None
        self.wood.queue.clear()
        if self.early:
            self.early.update(stop=t,reason='search_inland')
            self.early=None
        return self.feet.shield(r.coast(frame,s,t,env.action_space.no_op()),s,t,False)

    def advance(self,t,s,placed):
        f=self.feet
        # A confirmed cut may be waiting for its first drop at the deadline.
        # Leave 120 ticks for the workbench, never extend an idle search.
        if self.phase=='wood' and t==3200 and s['log']<3:
            batch=self.wood.batch
            if batch.protect_pickup or (s['log'] and (batch.active or self.wood.pending=='chop')):
                self.limits['wood']=3360 if s['log']==2 else 3480
        if self.phase in ('wood','explore') and s['log']>=3 and f.top and f.mode:
            if self.third is None:self.third=t
            if self.descent is None:
                self.descent=dict(start=t,y=s['y'])
                if f.recovery_count and f.mode in ('alcove','land_log','secure_log','trunk_exit','trunk_settle'):
                    # Already holding all three logs. Finish a verified
                    # descent before placing the table inside the leaves.
                    self.limits['wood']=max(self.limits['wood'],min(t+396,3420))
                f.max_time=self.limits['wood']-f.start_tick-12
            if t<self.limits['wood']-8 and s['life']>10 and s['air']==300:
                if t<=2400:self.logs2400=max(self.logs2400,int(s['log']))
                return self.phase
            f.mode=None
        if self.descent and 'end' not in self.descent:
            self.descent.update(end=t,final_y=s['y'],logs=int(s['log']))
        return super().advance(t,s,placed)

    def early_signal(self,frame):
        if upright(frame):return 'upright_bark'
        return super().early_signal(frame)

    def surface(self,obs,env,t,s,decide):
        f=self.feet
        f.allow_crown_recovery=self.phase!='hunt'
        override=f.before(obs['pov'],s,t,env,self.safety)
        if override is not None:
            self.motion=None
            return override
        result=decide(obs,env,t,s)
        return f.shield(result,s,t,not self.wood.batch.active and result[1] not in
                        ('flee','lava_turn','daylight','eat','tree_step','attack'))

    def act(self,obs,env,t,s):
        # The canopy controller can collect all logs before the recipe
        # agent sees its first observation. Bind the environment now so
        # MacroAgent.__call__ does not reset the pending craft phase.
        if t==0 and self.wood._env is not env:
            self.wood.reset()
            self.wood._env=env
        if self.phase in ('explore','wood','hunt'):
            if self.phase in ('explore','wood'):
                self.refuge.observe(obs['pov'],s,t)
                coast=self.shore_search(obs,env,t,s)
                if coast is not None:return coast
                if self.refuge.seeking and self.phase=='wood':
                    self.motion=None
                    self.wood.queue.clear()
                    a=env.action_space.no_op()
                    reflex=self.safety.reflex(obs['pov'],s,t,False)
                    if reflex:
                        self.refuge.cancel()
                        tag,keys=reflex
                        a.update(keys)
                        result=a,tag,dict(interrupted='refuge')
                    else:
                        result=self.refuge.prepare(obs['pov'],s,t,a)
                    return self.feet.shield(result,s,t,False)
            result=self.surface(obs,env,t,s,super().act)
            self.refuge.action(result[1],t)
            if result[1] in ('flee','lava_turn'):self.refuge.cancel()
            return result
        return super().act(obs,env,t,s)

    def summary(self,t,s):
        split=self.feet.split
        return dict(super().summary(t,s),refuge=self.refuge.evidence,footing=dict(counts=dict(self.feet.count),pace=dict(self.feet.pace),descent=self.descent,
                    column=dict(levels=split.history,reason=split.reason) if split else None,
                    scans=self.feet.scans,impacts=self.safety.landings),grace=0,log_target=3)

    def early_exit(self,phase,t,s):
        if phase=='explore' and self.log_target==3 and s['log']>=3:
            return 'three_logs_ready'
        reason = super().early_exit(phase,t,s)
        if phase!='explore' or reason:
            return reason
        if self.early or s['air']<300 or self.wood.batch.active or self.feet.mode:
            self.progress = None
        elif self.progress is None or s['dist']>self.progress[1]+2:
            self.progress = t,s['dist'],(s['x'],s['z'])
        elif t-self.progress[0]>=240:
            pos = (s['x'],s['z'])
            if math.dist(pos,self.progress[2])<6:
                return 'stalled_exploration'
            self.progress = t,s['dist'],pos
