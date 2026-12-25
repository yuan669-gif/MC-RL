"""Short hunting steps, contact brake and local clockwise obstacle avoidance."""
import math
import numpy as np


SEARCH = {'survey','turn','explore','level','relocate','search'}
EMERGENCY = {'flee','lava_turn','daylight','landing_brake','surface','avoid',
             'retreat','avoid_wolf','break_contact','edge_turn','avoid_drop'}


def weak_only(detail,wolves):
    # An alert rejected by ChaseHunter must not switch the search controller.
    return not wolves or (len(wolves)==detail.get('ignored_wolf_boxes',0)
                          and all(w.get('obj',1)<.61 and
                                  (w['obj']<.32 or w.get('crop_wolf',1)<.55)
                                  for w in wolves))


class PathRecovery:
    """Exploration uses the live spawn vector. Hunting keeps local right turns."""
    def __init__(self,blocked_ticks=16,min_move=.38,outward_ticks=None):
        self.blocked_ticks=blocked_ticks
        self.min_move=min_move
        self.outward_ticks=outward_ticks
        self.outward=None
        self.failed=[]
        self.events=[]
        self.reset()

    def reset(self):
        self.sample=None
        self.target=None
        self.last=-100

    def steer(self,t,s,radius=None,home=None):
        if t-self.last>1:self.reset()
        self.last=t
        pos=s['x'],s['z']
        if self.target is not None:
            delta=(self.target-s['yaw']+180)%360-180
            if abs(delta)>1:return float(np.clip(delta,-30,30))
            self.target=None
            self.sample=None
        if self.sample is None or math.dist(pos,self.sample[1])>=self.min_move:
            self.sample=t,pos
        stale=False
        if self.outward_ticks is not None:
            # Use the episode high-water mark, including short floor probes.
            # Retracing a path cannot count as fresh outward progress.
            if self.outward is None or radius>=self.outward[1]+2:
                self.outward=t,radius
            stale=t-self.outward[0]>=self.outward_ticks
        blocked=t-self.sample[0]>=self.blocked_ticks
        if blocked or stale:
            yaw=float(s['yaw'])
            target=yaw+90
            reason='blocked' if blocked else 'no_outward_progress'
            if self.outward_ticks is not None:
                dx,dz=pos[0]-home[0],pos[1]-home[1]
                outward=math.degrees(math.atan2(-dx,dz)) if math.hypot(dx,dz)>.1 else yaw
                if stale:
                    self.outward=t,radius
                    target=outward
                if blocked:
                    # Rank alternatives by outward projection, avoiding recent
                    # failed headings until the agent leaves this obstacle.
                    self.failed=[v for v in self.failed if t-v[0]<320 and math.dist(pos,v[1])<2]
                    self.failed.append((t,pos,yaw))
                    def rank(angle):
                        used=any(abs((angle-old+180)%360-180)<35 for _,_,old in self.failed)
                        return (not used,math.cos(math.radians(angle-outward)))
                    target=max((yaw+k for k in (60,-60,90,-90)),key=rank)
            delta=(target-yaw+180)%360-180
            if abs(delta)<=1:return 0.
            self.target=yaw+delta
            self.events.append([t,reason,yaw,self.target])
            return float(np.clip(delta,-30,30))
        return 0.


class HuntLine:
    def __init__(self,t,s):
        self.origin=tuple(float(s[k]) for k in 'xyz')
        self.start=t
        self.brake_until=-1
        self.hits=[]
        self.detours=0
        self.mode='search'
        self.changes=[]
        self.lost_checks=0
        self.target=None
        self.previous_box=None
        self.lead=0.

    def predict_turn(self,t,kind,yaw):
        # Absolute bearing compensates for our own camera rotation.
        old=self.previous_box
        self.previous_box=t,kind,yaw
        if old and old[1]==kind and 0<t-old[0]<=8:
            change=(yaw-old[2]+180)%360-180
            if abs(change)<30:
                speed=change/(t-old[0])
                self.lead=float(np.clip(.4*self.lead+1.8*speed,-8,8))
                return
        self.lead=0.

    def observe(self,t,s,detail,agent):
        # Only the prey selector can start pursuit. A filtered, weaker box
        # may extend an existing track but is never used to trigger a swing.
        target=detail.get('target')
        hint=detail.get('track_hint') if self.mode=='pursue' else None
        if target and not detail.get('wolf_conflict') and not detail.get('pack_risk'):
            if self.mode=='search':self.changes.append([t,'pursue',target['kind']])
            self.mode='pursue'
            self.lost_checks=0
            self.target=(target['kind'],float(agent.lock),float(agent.elev))
            self.predict_turn(t,*self.target[:2])
        elif hint and hint[0]==self.target[0]:
            self.lost_checks=0
            self.target=tuple(hint)
            self.predict_turn(t,*self.target[:2])
        elif self.mode=='pursue' and detail.get('action')=='track_pink':
            self.lost_checks=0
            self.target=(self.target[0],float(agent.lock),float(agent.elev))
            self.predict_turn(t,*self.target[:2])
        elif self.mode=='pursue' and 'candidates' in detail:
            self.lost_checks+=1
        if self.mode=='pursue' and detail.get('feedback')=='flash':
            self.lost_checks=0
            self.target=(self.target[0],float(agent.lock),float(agent.elev))
        if self.mode=='pursue' and self.lost_checks>=6:
            self.mode='search'
            self.changes.append([t,'search','lost'])
            self.target=None
            self.previous_box=None
            self.lead=0.
        agent.pursuit_hint=self.target

    def recheck(self,s):
        _,yaw,pitch=self.target
        # A sudden reversal can take an animal across the last bearing.
        # Search both sides, without using an extrapolation to authorize hits.
        sign=1 if self.lead>=0 else -1
        sweep=(0,0,12,-12,-32,0)[min(5,self.lost_checks)]*sign
        delta=(yaw+self.lead+sweep-s['yaw']+180)%360-180
        return np.clip([pitch-s['pitch'],delta],-7.5,7.5).astype('f')

def with_hunt(base):
    class LineDay(base):
        line=None

        def __init__(self):
            super().__init__()
            self.flow=None
            self.paths={'explore':PathRecovery(80,1.,160),'hunt':PathRecovery()}

        def travel(self,obs,s,t,unarmed=False):
            if self.phase!='explore' or s['air']<300:
                return super().travel(obs,s,t,unarmed)
            row=dict(tick=t,xyz=[s[k] for k in 'xyz'],yaw=s['yaw'],pitch=s['pitch'],
                     air=s['air'],action='explore',heading=s['yaw'],detour=False,blocked=0)
            return row,dict(camera=np.zeros(2,'f'),forward=1,jump=1)

        def surface(self,obs,env,t,s,decide):
            if self.phase not in self.paths:
                return super().surface(obs,env,t,s,decide)
            if self.phase=='hunt' and self.line is None:
                self.line=HuntLine(t,s)
                self.h.agent.directional_search=True
            line=self.line

            def steer(o,e,now,state,result):
                a,name,row=result
                if state['air']<300 or state.get('life',20)<=10:return result
                path=self.paths[self.phase]
                delta=(path.steer(now,state,self.radius,self.home) if self.phase=='explore'
                       else path.steer(now,state))
                if self.phase=='hunt':line.detours=len(path.events)
                a.update(camera=np.array([np.clip(8-state['pitch'],-7.5,7.5),delta],'f'),
                         forward=int(not delta))
                if delta:
                    a.update(jump=0,sprint=0,sneak=1)
                    return a,('exit_right' if delta>0 else 'exit_left'),dict(row or {},turn_delta=delta)
                if row is not None:
                    row=dict(row,action=name,heading=state['yaw'],detour=False)
                return a,name,row

            def hunt(o,e,now,state):
                if self.phase!='hunt':
                    result=decide(o,e,now,state)
                    if self.phase=='explore' and result[1] in ('turn','explore'):
                        return steer(o,e,now,state,result)
                    return result
                idle=e.action_space.no_op
                if state.get('meat',0)>0:
                    return idle(),'meat_secured',dict(meat=state['meat'])
                i=(now-self.started)%4
                a,name,row=decide(o,e,now,state)
                if name in EMERGENCY or state['air']<300:return a,name,row
                detail=getattr(self,'row',{}) or {}
                if detail.get('tick')==now:
                    line.observe(now,state,detail,self.h.agent)
                    if row is not None:row['hunt_mode']=line.mode
                    if line.mode=='pursue':
                        self.paths['hunt'].reset()
                if a.get('attack') and detail.get('target'):
                    self.h.agent.contact_kind=detail['target']['kind']
                    line.brake_until=now+8
                if detail.get('feedback')=='flash' and detail.get('tick')==now:
                    line.hits.append(now)
                    line.brake_until=max(line.brake_until,now+4)
                # Keep the real detector, camera and attack decision running.
                # Do not overtake a close animal or walk past its last bearing.
                recent=bool(line.hits and now-line.hits[-1]<32)
                if (name in ('pickup','collect_pass','collect_item','drop_search','drop_wait')
                        and (self.h.check.wolves or detail.get('pack_risk') or
                             (line.mode=='pursue' and line.lost_checks<3))):
                    self.h.agent.last_move=None
                    a=idle()
                    a.update(sneak=1)
                    if line.target:a.update(camera=line.recheck(state))
                    return a,'verify_absence',row
                missing=(line.mode=='pursue' and not detail.get('target') and
                         not detail.get('pack_risk') and weak_only(detail,self.h.check.wolves))
                if missing and detail.get('track_hint') and not a.get('attack'):
                    a=idle()
                    a.update(camera=line.recheck(state),sneak=1)
                    self.h.agent.last_move=None
                    return a,'hold_prey',row
                target=detail.get('target') or {}
                distance=target.get('range_estimate')
                chase=(name in ('approach','aim') and distance is not None
                       and not detail.get('wolf_conflict') and not detail.get('pack_risk'))
                if chase and line.lead and not a.get('attack'):
                    camera=np.array(a['camera'],dtype='f',copy=True)
                    camera[1]=np.clip(camera[1]+line.lead/4,-7.5,7.5)
                    a['camera']=camera
                    if row is not None:row['lead_degrees']=line.lead
                if (missing and name in ('drop_search','collect_pass','pickup','local_search',
                                         'reacquire','look_again') and line.lost_checks<5
                        and not detail.get('drop_hint')):
                    a=idle()
                    a.update(camera=line.recheck(state),sneak=1)
                    self.h.agent.last_move=None
                    return a,'hold_prey',row
                if (now<line.brake_until or (recent and detail.get('near')) or
                        (recent and missing and name in ('track_pink','pursue','hold_track'))):
                    a.update(forward=0,sprint=0,jump=0,sneak=1)
                    self.h.agent.last_move=None
                    if row is not None:row['contact_brake']=True
                    return a,name,row
                if (name in SEARCH and not detail.get('target') and not detail.get('pack_risk')
                        and weak_only(detail,self.h.check.wolves) and not a.get('attack')
                        and detail.get('water',0)<=.20):
                    if line.mode=='pursue':
                        a=idle()
                        a.update(camera=line.recheck(state))
                        return a,'hold_prey',row
                    return steer(o,e,now,state,(idle(),'hunt_out',row))
                elif name=='prey_sidestep' and i>=2:
                    a.update(right=0)
                elif a.get('forward'):
                    a['sprint']=0
                    steps=(4 if distance>3 else 3 if distance>2 else 1) if chase else 2
                    if row is not None:row['pace_ticks']=steps
                    if i>=steps:a.update(forward=0,jump=0)
                return a,name,row

            def tracked(o,e,now,state):
                if self.phase=='hunt':
                    self.h.agent.flow_hint=None
                    if (self.flow and self.flow.last==now-1 and self.flow.points is not None
                            and now-self.flow.anchor<=8 and line.mode=='pursue'):
                        # Predict the absolute target bearing before association,
                        # even when our own camera moved a long way since YOLO.
                        self.h.agent.flow_hint=(self.flow.kind,self.flow.bearing+self.flow.velocity,
                                                self.flow.elevation)
                a,name,row=hunt(o,e,now,state)
                if self.phase!='hunt' or o['pov'] is None:return a,name,row
                detail=getattr(self,'row',{}) or {}
                if (state.get('meat',0) or name in EMERGENCY or state['air']<300 or
                        line.mode!='pursue' or detail.get('wolf_conflict') or
                        detail.get('pack_risk') or not weak_only(detail,self.h.check.wolves)):
                    self.flow=None
                    return a,name,row
                if self.flow is None:
                    from prey_flow import PreyFlow
                    self.flow=PreyFlow()
                target=detail.get('target') if detail.get('tick')==now else None
                update=self.flow.step(now,o['pov'],state,target)
                if update is None:return a,name,row
                camera,stop,meta=update
                if meta['source']=='flow':
                    line.target=(self.flow.kind,self.flow.bearing,self.flow.elevation)
                    self.h.agent.pursuit_hint=line.target
                    if name in ('pickup','collect_pass','drop_search') and now-self.flow.anchor<=8:
                        stop=True
                        name='hold_prey'
                if meta['source']=='edge' and line.target:
                    # Keep the search on the new bearing instead of snapping
                    # back to the old detection when the fast turn ends.
                    line.target=(line.target[0],float(state['yaw']+camera[1]),float(state['pitch']+camera[0]))
                    line.lead=0.
                    self.h.agent.pursuit_hint=line.target
                # Do not rotate the crosshair away during the actual swing.
                if not a.get('attack'):a['camera']=camera
                if stop:
                    a.update(forward=0,sprint=0,jump=0,sneak=1)
                    self.h.agent.last_move=None
                return a,name,dict(row or {},tracking=meta,flow_stop=stop)

            return super().surface(obs,env,t,s,tracked)

        def summary(self,t,s):
            data=super().summary(t,s)
            if self.line:data['hunt_line']=vars(self.line)
            data['path_recovery']={k:v.events for k,v in self.paths.items()}
            return data
    return LineDay
