"""Joint policy. Standard observations only, no course seed lookup."""
from collections import Counter
from pathlib import Path
import json
import hashlib
import math
import numpy as np

from wood_recovery import RecoveryDay, CloseLogs, HoldCut, Footing, end_face, xyz
from footing import wrap, leaf
from near_wood import NearWood
from mine_alignment import MineAlignment
from hunt_upgrade import install_hunt
from night_upgrade import upgrade_night
from route10 import Course

MODEL = Path(__file__).resolve().parent/'near01'


class StumpCut(HoldCut):
    def start(self, frame, state, standoff):
        self.rescued = False
        return super().start(frame, state, standoff)

    def choose(self, frame, s):
        # A whole log below a broken section can block the collection pass.
        # Check before the corner jump moves the camera off the trunk.
        if (self.phase=='pickup' and not self.rescued and self.removed and
                self.cut_offset==0 and self.pickup_moves>=4 and s['air']==300 and
                s['life']>10 and s['log']==self.start_logs and abs(self.cut_pitch)<20
                and abs(s['y']-self.cut_pose[1])<.12 and math.dist(xyz(s),self.cut_pose)<.68):
            face = end_face(frame)
            if face and 33<face[1]<57 and abs(face[0]-31.5)<11:
                self.rescued=True
                self._record('visible_stump',s)
                self.phase='scan'
                self.cut_offset=1
                self.anchor=self.trunk_pose=self.rescue_pose=xyz(s)
                self.yaw_step=float(np.clip(math.degrees(math.atan2(face[0]-31.5,32)),-24,24))
                s['_tree_target_pitch']=min(75.,s['pitch']+math.degrees(math.atan2(face[1]-31.5,32))+5)
                self.event='aim_stump_before_jump'
                return 'tree_aim'
        return super().choose(frame,s)


class GuidedLogs(CloseLogs):
    def reset(self):
        super().reset()
        self.batch.__class__ = StumpCut
        self.renewals = 0
        self.votes = None
        self.wood_counts = Counter()
        self.last_wide = None
        self.continue_until = -1
        self.recheck_after = 0
        self.late_scan = None

    def choose(self, obs, s):
        if self.phase != 'wood' or self.batch.active or s['life']<=10 or s['air']<300:
            self.votes = self.last_wide = None
            return super().choose(obs,s)
        # A tree_step is just one tick. At sneak speed 48 ticks can expire
        # several blocks from a correctly identified trunk. Renew on progress.
        prev = self.probe.get('first_target') if getattr(self,'probe',None) else None
        if self.approach_steps>=42 and self.approach_origin is not None:
            if (prev and abs(prev['x']-31.5)<4 and prev['height']>=9 and
                self.renewals<3 and math.dist(xyz(s),self.approach_origin)>1.35):
                self.approach_steps=0
                self.approach_origin=xyz(s)
                self.renewals+=1
                self.wood_counts['kept_approach']+=1
                self.search_turns=0
        elif self.approach_origin is None and not self.approach_steps:
            self.renewals=0
        cmd=super().choose(obs,s)
        if (self.batch.active or self.probe.get('water_recovery') or 'lava_pixels' in self.probe
                or self.mem.ticks<self.water_recovery_until or abs(s['y']-round(s['y']))>.02):
            self.votes=None
            return cmd
        frame=obs['pov']
        if self.late_scan:
            loc,pitches=self.late_scan
            if math.dist(loc,xyz(s))<.45:
                if abs(s['pitch'])>=26:
                    score=self.near.center(frame)
                    self.probe['near_score']=score
                    if score>=self.near.threshold and not leaf(frame[28:36,28:36]):
                        self.batch.missed_pickup=None
                        cut=self.batch.start(frame,s,standoff=.65)
                        if cut:
                            self.late_scan=None
                            self.wood_counts['late_cut']+=1
                            self.probe['first_target_action']='late_cut'
                            return cut
                if pitches:
                    pitch=pitches[0]
                    s['_tree_target_pitch']=s['pitch']+float(np.clip(pitch-s['pitch'],-30,30))
                    if abs(pitch-s['pitch'])<=30:pitches.pop(0)
                    self.batch.yaw_step=0.
                    self.probe['first_target_action']='late_scan'
                    return 'tree_aim'
            self.late_scan=None
        if abs(s['pitch'])>26 or self.mem.ticks<self.recheck_after:
            self.votes=None
            return cmd
        target=self.probe.get('first_target')
        wide=target and target['width']>=16 and abs(target['x']-31.5)<6 and target['height']>=14
        if wide:
            self.last_wide=(self.mem.ticks,xyz(s),s['yaw'],target['width'])
        # Exclude narrow, distant targets. The learned close-up score is
        # only a second opinion for faces that the old material gate missed.
        if target and target['width']<10 and not self.votes and not self.last_wide:
            return cmd
        score=self.near.center(frame)
        self.probe['near_score']=score
        last=self.last_wide
        supported=bool(last and self.mem.ticks-last[0]<=48 and
                       math.dist(xyz(s),last[1])<.9 and abs(wrap(s['yaw']-last[2]))<12)
        cutoff=self.near.threshold if supported else max(self.near.threshold,.8)
        if score<cutoff:
            self.votes=None
            return cmd
        vote=self.votes
        self.votes=(xyz(s),s['yaw'],self.mem.ticks)
        if (not vote or math.dist(xyz(s),vote[0])>.32 or abs(wrap(s['yaw']-vote[1]))>5
                or self.mem.ticks-vote[2]>16 or self.pending=='tree_step'):
            self.probe['first_target_action']='verify_near_face'
            return 'noop'
        self.votes=None
        self.recheck_after=self.mem.ticks+104
        cut=self.batch.start(frame,s,standoff=14./max(20.,last[3] if supported else 24.))
        if not cut:return cmd
        self.wood_counts['near_model_cut']+=1
        self.search_exit.clear()
        self.search_stalls=self.search_turns=self.approach_steps=0
        self.lock=self.approach_origin=None
        self.probe['first_target_action']='near_model_cut'
        return cut


class Ground(Footing):
    def start(self,s,t,top):
        super().start(s,t,top)
        if top:self.protect_ledge=True

    def before(self,im,s,t,env,safety):
        self.frame=im
        return super().before(im,s,t,env,safety)

    def shield(self,result,s,t,can_probe):
        requested=result[0].get('sprint')
        action,name,row=super().shield(result,s,t,can_probe)
        # Preserve the original seam/ledge veto. Allow sprint acceleration
        # only when well inside the tile with uninterrupted grass ahead.
        if (requested and name=='explore' and not self.protect_ledge and not self.mode
                and not action.get('sneak') and not action.get('jump') and self.straight>=4
                and self.travel and self.travel[-1] and s['food']>6 and abs(s['pitch'])<=14
                and s['air']==300 and s['life']>=14 and hasattr(self,'frame')):
            p=self.frame[88:124,42:86]
            r,g,b=p.astype('f').transpose(2,0,1)
            if ((g>r*1.05)&(g>b*1.2)&(g>45)).mean()>.85 and not leaf(p):
                action['sprint']=1
        if row is not None:
            row.update(sent_sprint=bool(action.get('sprint')),sent_jump=bool(action.get('jump')))
        return action,name,row


class Candidate(MineAlignment, RecoveryDay):
    # The old DAPG checkpoint remains available for separate diagnostics.
    mode='rules'
    use_dapg=False

    def __init__(self):
        super().__init__()
        assert json.loads((MODEL/'metrics.json').read_text())['accepted']
        self.wood.__class__=GuidedLogs
        self.wood.near=NearWood(MODEL/'candidate.npz')
        self.wood.reset()
        self.feet=Ground()
        self.night=upgrade_night(self.night)
        install_hunt(self)
        self.home=None
        self.actual_sprints=0
        self.radius=0.
        self.approach_grace=False
        self.upgrades=Counter()
        self.spawn=None
        self.late_resumed=False

    def advance(self,t,s,placed):
        if self.home is None:
            self.home=(s['x'],s['z'])
            self.spawn=[float(s[k]) for k in ('x','y','z','yaw','pitch')]
        if t<=1600:self.radius=max(self.radius,s['dist'])
        if self.phase!='night':self.night.remember_ground(t,s)
        return super().advance(t,s,placed)

    def surface(self,obs,env,t,s,decide):
        if (self.phase=='explore' and not self.early and not self.late_resumed
                and 0<s['log']<3 and s['log']>self.logs and self.history and t<1050
                and 0<=t-self.history[-1].get('stop',-200)<=64
                and not self.wood.batch.active and s['life']>12 and s['air']==300
                and not self.feet.mode and abs(s['pitch'])<=18 and abs(s['y']-round(s['y']))<.02):
            # A drop can arrive just after a failed verification. Stop the
            # travel macro, then inspect adjacent faces from the same column.
            self.late_resumed=True
            self.early=dict(start=t,signal='late_inventory')
            self.history.append(self.early)
            self.wood.queue.clear()
            self.motion=None
            self.wood.late_scan=(xyz(s),[38.,54.,-36.,-62.,0.])
            self.upgrades['late_inventory']+=1
        # Keep approaching a stable close candidate at the first 160-tick
        # cutoff. Only one extension, never an unbounded search.
        if (self.phase=='explore' and self.early and not self.approach_grace and not s['log']
                and 152<=t-self.early['start']<=161 and not self.wood.batch.active):
            target=getattr(self.wood,'probe',{}).get('first_target') or {}
            if (self.wood.votes or (target.get('width',0)>=8 and
                    abs(target['x']-31.5)<4 and self.wood.search_stalls<2)):
                self.approach_grace=True
                self.last_gain=t
                self.upgrades['approach_grace']+=1
        return super().surface(obs,env,t,s,decide)

    def act(self,obs,env,t,s):
        a,name,row=super().act(obs,env,t,s)
        self.actual_sprints+=int(bool(a.get('sprint')))
        if row is not None and (self.phase=='wood' or self.early):
            row['near_score']=getattr(self.wood,'probe',{}).get('near_score')
        return a,name,row

    def summary(self,t,s):
        data=super().summary(t,s)
        data.update(spawn=self.spawn, near_sha=hashlib.sha256((MODEL/'candidate.npz').read_bytes()).hexdigest(),
                    upgrades=dict(self.upgrades),near_actions=dict(self.wood.wood_counts),
                    hunt_corrections=dict(self.hunt_upgrade.stats),actual_sprints=self.actual_sprints,
                    radius1600=self.radius)
        return data
