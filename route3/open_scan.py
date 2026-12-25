"""Search outward from tick 1000 until the first tree, then finish three logs."""
import math

WOOD_ONLY=1000
EXPLORE_END=1600


class TableGuard:
    def __init__(self):
        self.last=self.placed=None
        self.still=self.wait=self.failures=0
        self.events=[]
        self.pending_count=None
        self.misses=0
        self.turn_to=None
        self.steps=0

    def retry(self,t,s,wood):
        if wood.queue:return
        if self.pending_count is not None:
            count=self.pending_count
            self.pending_count=None
            if s['crafting_table']<count:
                self.misses=0
                return
            self.placed=None
            self.misses+=1
            # Placement is a geometry failure. Do not exhaust crafting retries.
            wood.recipe_action=None
            wood.recipe_failures=0
            if self.misses%2==0:
                self.turn_to=s['yaw']+(45 if self.misses%8==0 else 90)
                self.steps=8 if self.misses%8==0 else 0
                self.events.append([t,'change_face',self.misses,self.turn_to])
        if self.turn_to is not None:
            delta=(self.turn_to-s['yaw']+180)%360-180
            if abs(delta)>1:return 'table_turn',max(-30,min(30,delta))
            self.turn_to=None
        if self.steps:
            self.steps-=1
            return 'table_move',0

    def prepare(self,t,s,wood):
        pose=tuple(float(s[k]) for k in ('x','y','z','yaw','pitch'))
        self.still=self.still+1 if (self.last and t==self.last[0]+1 and
            math.dist(self.last[1][:3],pose[:3])<.012 and s['air']==300) else 0
        self.last=t,pose
        if not wood.queue or wood.queue[0].get('place')!='crafting_table':
            self.wait=0
            return False
        if self.still<3:
            self.wait+=1
            if self.wait>=24 or s['air']<300:
                wood.queue.clear()
                self.events.append([t,'cancel_unstable'])
                self.wait=0
            return True
        # The macro began before the camera settled, possibly in midair.
        wood.prev_state=dict(wood.prev_state,**{k:s[k] for k in ('x','y','z','yaw','pitch')})
        self.placed=pose
        self.events.append([t,'place',pose,self.wait])
        self.wait=self.failures=0
        return False

    def hold_view(self,s):
        if not self.placed or self.failures:return False
        x,y,z,yaw,pitch=self.placed
        return (math.dist((x,y,z),tuple(s[k] for k in 'xyz'))<.25 and
                abs((s['yaw']-yaw+180)%360-180)<10 and abs(s['pitch']-pitch)<10)


class Opening:
    def __init__(self):
        self.goal=3
        self.scanning=True
        self.turns=0
        self.start=None
        self.mode=None
        self.reason=None
        self.logs=0
        self.committed=False
        self.events=[]

    def select(self,t,mode,reason):
        if self.mode!=mode or self.reason!=reason:
            self.events.append(dict(tick=t,event=mode,reason=reason,turns=self.turns))
        self.mode,self.reason=mode,reason
        return mode

    def step(self,t,s,box,busy=False,material=False):
        self.logs=int(s['log'])
        if self.logs>=self.goal:return self.select(t,'explore','four_logs' if self.logs>=4 else 'three_logs')
        if self.logs==3:return self.select(t,'wood','fourth_log')
        if t>=EXPLORE_END or s['dist']>=32:
            return self.select(t,'wood','exploration_over')
        if self.scanning and t<12 and not (box or busy or self.logs) and self.turns<12:
            self.turns+=1
            return self.select(t,'scan','find_tree')
        self.scanning=False
        if self.start is None:self.start=t
        if t<WOOD_ONLY:return self.select(t,'wood','wood_only')
        if not self.committed and (busy or box or material):
            self.committed=True
            reason='finish_action' if busy else 'tree_seen' if box else 'wood_material'
            return self.select(t,'wood',reason)
        if self.committed:return 'wood'
        return self.select(t,'explore','outward')


def controller(*,local_mine=True):
    import cv2
    import numpy as np
    from vision_day import controller as visual
    class ScanDay(visual()):
        log_target=4
        grace=160
        def __init__(self):
            super().__init__()
            self.opening=Opening()
            self.opening.goal=self.log_target
            self.wood.pick_target=2
            self.table_guard=TableGuard()
            # Replace both legacy opportunistic harvest timers.
            self.used=True

        def act(self,obs,env,t,s):
            if self.phase not in ('craft','tools'):
                return super().act(obs,env,t,s)
            guard=self.table_guard
            if self.phase=='craft' and s['crafting_table'] and s['air']==300:
                retry=guard.retry(t,s,self.wood)
                if retry:
                    a=env.action_space.no_op()
                    a.update(sneak=1,forward=int(retry[0]=='table_move'),
                             camera=np.array([0,retry[1]],'f'))
                    return a,retry[0],dict(misses=guard.misses)
            if guard.prepare(t,s,self.wood):
                a=env.action_space.no_op()
                a.update(sneak=1,jump=int(s['air']<300))
                return a,'steady_table',dict(still=guard.still)
            if not self.wood.queue and getattr(self,'recipe_check',None):
                item,before=self.recipe_check
                guard.failures=0 if s[item]>before else guard.failures+1
                self.recipe_check=None
            a,name,row=super().act(obs,env,t,s)
            if a.get('place')=='crafting_table':
                guard.pending_count=s['crafting_table']
            if name in ('craft_pickaxe','craft_sword'):
                # Allow a bounded correction only after moving or a failed recipe.
                if row is not None:row.update(keep_table_view=guard.hold_view(s))
                if guard.hold_view(s):a['camera']=np.zeros(2,'f')
                elif 'camera' in a:a['camera']=np.clip(a['camera'],-3.75,3.75).astype('f')
                item=a.get('nearbyCraft')
                if item in ('wooden_pickaxe','wooden_sword'):self.recipe_check=item,s[item]
            return a,name,row

        def advance(self,t,s,placed):
            if self.phase in ('explore','wood') and s['log']==3 and self.log3_at is not None and t-self.log3_at>=self.grace:
                self.log_target=self.opening.goal=3
            queue=list(self.wood.queue) if self.phase=='explore' and (
                self.opening.mode=='wood' and s['log']<self.log_target and (s['dist']>=32 or t>=EXPLORE_END)) else []
            phase=super().advance(t,s,placed)
            if queue and phase=='wood':self.wood.queue[:]=queue
            if self.resume is not None and s['log']>=3:
                self.opening.logs=int(s['log'])
                self.opening.select(t,'explore','four_logs' if s['log']>=4 else 'three_logs')
            return phase

        def early_exit(self,phase,t,s):
            if phase=='wood' and s['log']<self.log_target:return None
            if phase=='explore' and t<EXPLORE_END:
                return None
            return super().early_exit(phase,t,s)

        def shore_search(self,obs,env,t,s):
            if self.phase=='explore' and self.resume is None and t<EXPLORE_END:
                return None
            return super().shore_search(obs,env,t,s)

        def surface(self,obs,env,t,s,decide):
            def opening(o,e,now,state):
                search=self.opening
                if self.phase!='explore' or self.resume is not None:
                    return decide(o,e,now,state)
                rgb=o['pov']
                if self.feet.top:search.scanning=False
                if (state['air']<300 or self.safety.until>now or self.safety.brake_until>now
                        or self.safety.detect_heat(rgb)
                        or (self.safety.hp is not None and state['life']<self.safety.hp)):
                    search.scanning=False
                    return decide(o,e,now,state)
                busy=(self.wood.batch.active or (self.wood.pending=='chop' and self.wood.queue)
                      or self.wood.batch.protect_pickup)
                box=None
                material=False
                if search.scanning or (now>=WOOD_ONLY and not search.committed and not busy):
                    self.vision.begin(rgb)
                    low=cv2.resize(rgb,(64,64),interpolation=cv2.INTER_AREA)
                    box=self.vision.look(low)
                    if not box and now>=WOOD_ONLY:
                        material=self.vision.first_target(low,close_range=True) is not None
                previous=search.mode
                mode=search.step(now,state,box,busy,material)
                if mode=='scan':
                    self.safety.hp=state['life']
                    a=e.action_space.no_op()
                    a.update(sneak=1,camera=np.array([np.clip(-state['pitch'],-30,30),30],'f'))
                    return a,'spawn_scan',dict(turn=search.turns)
                if mode=='wood':
                    if previous!='wood' and hasattr(self,'paths'):
                        self.paths['explore'].reset()
                        self.paths['explore'].outward=None
                    self.motion=None
                    self.phase='wood'
                    try:
                        a,name,row=decide(o,e,now,state)
                        if row is not None:row.update(skill='opening_wood',opening_reason=search.reason,
                                                     opening_box=box)
                        return a,name,row
                    finally:self.phase='explore'
                if previous!='explore':
                    self.wood.queue.clear()
                    self.motion=None
                    self.progress=None
                return decide(o,e,now,state)
            return super().surface(obs,env,t,s,opening)

        def summary(self,t,s):
            return dict(super().summary(t,s),opening=vars(self.opening),table_events=self.table_guard.events,
                        policy='elastic_four_layered',log_target=self.log_target,grace=self.grace)
    from home_shaft import with_shaft
    from hunt_line import with_hunt
    from tree_focus import with_trees
    from landing_guard import with_terrain
    from local_shaft import LocalShaft
    MineDay=with_shaft(ScanDay,LocalShaft) if local_mine else with_shaft(ScanDay)
    return with_terrain(with_trees(with_hunt(MineDay)))


def make_agent():
    cls=controller()
    from joint_night import LocalAgent
    return LocalAgent(cls)
