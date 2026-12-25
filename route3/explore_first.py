"""Three-log daytime schedule for the next run, independent of the frozen baseline."""
import math

HUNT_END = 6000
SHELTER_AT = 12000
TREE_CHECK = 2200
PICKUP_GRACE_END = 2300


class TreeHistory:
    """Track tree sightings separately from the lower gate used for approach."""
    def __init__(self):
        self.first = None
        self.first_log = None
        self.boxes = []
        self.last_hint = -1000
        self.waited = False
        self.handoff = None

    def inventory(self, t, s):
        if s['log'] and self.first_log is None:
            self.first_log = t
            if self.first is None:
                self.first = dict(tick=t, source='inventory')

    def observe(self, t, s, macro, row):
        if self.first is not None:
            return
        row = row or {}
        action = row.get('wood_action')
        cuts = ('near_model_cut','late_cut','confirm_bark_band','cut_centered_trunk')
        if action in cuts or (row.get('near_score') or 0) >= .80:
            self.first = dict(tick=t, source=action if action in cuts else 'near_material')
            return
        if macro == 'collect_crown_log':
            self.first = dict(tick=t, source=macro)
            return
        box = row.get('yolo_trunk')
        if not box:
            return
        x0,y0,x1,y1,score = box
        if (score >= .65 and y1-y0 >= max(10,1.15*(x1-x0)) and (y1+y0)/2 < 96):
            self.first = dict(tick=t, source='clear_trunk', score=float(score))
            return
        # The detector also fires on broad patches at the bottom of the
        # frame. Only upright candidates can become lasting evidence.
        if score < .40 or y1-y0 < max(12,1.4*(x1-x0)) or (y1+y0)/2 >= 96:
            return
        self.last_hint = t
        bearing = s['yaw'] + math.degrees(math.atan2((x0+x1)/2-64,64))
        self.boxes = [b for b in self.boxes if 0 < t-b[0] <= 360]
        pos = s['x'],s['z']
        same = [b for b in self.boxes if t-b[0]>=2 and math.dist(pos,b[3])<=5
                and abs((bearing-b[1]+180)%360-180)<=18]
        self.boxes.append((t,bearing,score,pos))
        # A weak distant trunk can recur on different passes of a camera sweep.
        strong = any(t-b[0]<=96 and max(score,b[2])>=.50 for b in same)
        if strong or len(same)>=2:
            self.first = dict(tick=t, source='repeated_trunk', first_view=same[0][0])

    def should_shelter(self, t, busy):
        if self.first is not None or t < TREE_CHECK:
            return False
        if t < PICKUP_GRACE_END and (busy or t-self.last_hint <= 16):
            self.waited = True
            return False
        self.handoff = t
        return True

    def summary(self):
        return dict(check=TREE_CHECK, first=self.first, first_log=self.first_log,
                    protected_action=self.waited, early_shelter=self.handoff)


class TimedRecipes:
    """Keep the existing inventory checks, table search and recipe retries."""
    pick_only = False

    def _tool_action(self, state):
        action = super()._tool_action(state)
        if self.pick_only and action == 'craft_sword' and not state['wooden_pickaxe']:
            self.recipe_action = action = 'craft_pickaxe'
        return action


class ThreeLogSchedule:
    """Use JointMine for daytime skills, with one shared clock for the whole day."""
    def __init__(self):
        super().__init__()
        self.limits = dict(self.limits, wood=SHELTER_AT, craft=SHELTER_AT,
                           tools=SHELTER_AT, hunt=HUNT_END)
        self.wood.wood_deadline = SHELTER_AT
        self.wood.__class__ = self.recipe_class
        self.wood.pick_only = False
        self.wood.sword_only = False
        self.log3_at = None
        self.pick_only_at = None
        self.trees = TreeHistory()

    def early_exit(self, phase, t, s):
        if phase == 'wood' and s['log'] < 3:
            return None
        if phase == 'tools' and t >= HUNT_END and s['wooden_pickaxe']:
            return 'pick_ready'
        return super().early_exit(phase, t, s)

    def _shelter(self, t, s, reason):
        self.reason = reason
        if self.phase != 'end' and not (self.events and self.events[-1]['phase'] == self.phase
                                         and self.events[-1]['end'] == t):
            self.events.append(dict(phase=self.phase, start=self.started, end=t, reason=reason))
        self.phase, self.started = 'night', t
        self.night_entry = {k:s[k] for k in ('x','y','z','yaw','pitch','life','food','air',
                           'hand','wooden_pickaxe','dirt','cobblestone','meat','sky')}
        self.left, self.motion = 0, None
        self.wood.queue.clear()
        self.night.lit = 'placed' in self.ms
        self.meal.update(t, s)
        print('SHELTER_START', t, reason, flush=True)
        return 'night'

    def advance(self, t, s, placed):
        if self.phase == 'night':
            self.meal.update(t, s)
            return 'night' if t < 24000 else 'end'
        if self.home is None:
            self.home = (s['x'], s['z'])
            self.spawn = [float(s[k]) for k in ('x','y','z','yaw','pitch')]
        if t <= 1600:
            self.radius = max(self.radius, s['dist'])
        if t <= 2400:
            self.logs2400 = max(self.logs2400, int(s['log']))
        self.night.remember_ground(t, s)
        self.trees.inventory(t, s)
        if s['log'] >= 3 and self.log3_at is None:
            self.log3_at = self.third = t
        if s['life'] <= 10 and s['air'] >= 300:
            return self._shelter(t, s, 'low_health')
        if t >= SHELTER_AT:
            # A placement from the preceding tick can still count at the boundary.
            if self.phase == 'mine' and self.last_place and s['torch'] < self.last_place:
                self.ms.setdefault('placed', t)
            return self._shelter(t, s, 'shelter_deadline')

        if self.phase in ('wood','explore') and t >= TREE_CHECK:
            busy = (self.wood.batch.active or self.wood.batch.protect_pickup
                    or (self.feet.top and self.feet.mode)
                    or (self.wood.pending == 'chop' and self.wood.queue)
                    or self.safety.until > t)
            if self.trees.should_shelter(t, busy):
                self.refuge.cancel()
                return self._shelter(t, s, 'no_tree_seen')

        # On barren land, look for a stable patch of soil before the deadline.
        # The old readiness check may prepare a site, never commit to digging.
        if self.refuge.seeking and self.trees.first is not None:
            self.refuge.cancel()
        if (self.phase == 'wood' and 2000 <= t < TREE_CHECK and not self.trees.first
                and (self.refuge.seeking or t-self.trees.last_hint>64)):
            self.early_refuge(t, s)

        # Do not put the workstation in leaves or extend a descent to the
        # full wood deadline. Finish an ongoing safe exit first.
        f = self.feet
        if self.phase in ('wood','explore') and s['log'] >= 3 and f.top and f.mode:
            if self.descent is None:
                self.descent = dict(start=t, y=s['y'])
                f.max_time = min(SHELTER_AT - 12, max(3188, t+396)) - f.start_tick
            if t < f.start_tick + f.max_time + 4 and s['air'] >= 300:
                return self.phase
            f.mode = None
        if self.descent and 'end' not in self.descent:
            self.descent.update(end=t, final_y=s['y'], logs=int(s['log']))

        if t >= HUNT_END and not self.wood.pick_only:
            self.wood.pick_only = True
            if self.phase in ('wood','craft','tools','explore'):
                self.pick_only_at = t
                if self.wood.pending in ('craft_sword','equip_sword'):
                    self.wood.queue.clear()
        # JointMine retains the meal, hunt, mining and inventory handoffs.
        # Skip the old 3200-tick wood extension and 11000-tick shelter gates.
        phase = self.day_advance(t, s, placed)
        if phase == 'end':
            return self._shelter(t, s, self.reason)
        return phase

    def act(self, obs, env, t, s):
        watch = self.phase in ('wood','explore') and self.trees.first is None
        if watch:
            # Ground and coastal overrides can skip the normal detector reset.
            self.vision.begin(obs['pov'])
        action, name, row = super().act(obs, env, t, s)
        if (self.phase=='night' and self.reason=='no_tree_seen' and t<2400
                and name=='seal_above' and row and 'aim_pitch' in row and self.night.seal_tries>1):
            # The first attempt already waited for the drop. During a retry
            # retain the whole camera turn, placement and confirmation steps.
            queue = self.night.queue
            steps = list(queue)
            placement = next((i for i,(_,keys) in enumerate(steps) if keys.get('place')),None)
            if placement is not None:
                before = [pair for pair in steps[:placement] if set(pair[1]) != {'sneak'}]
                row['saved_wait_ticks'] = placement-len(before)
                queue.clear()
                queue.extend(before+steps[placement:])
        if watch:
            if self.refuge.seeking and t%4==0 and s['air']>=300 and abs(s['pitch'])<25:
                self.scan_from_site(obs)
            if self.vision.checked and self.vision.box is not None:
                row = dict(row or {}, yolo_trunk=self.vision.box)
            self.trees.observe(t, s, name, row)
            self.refuge.last_hint_for_scan = self.trees.last_hint
            if self.trees.first:
                self.refuge.cancel()
                row = dict(row or {}, tree_confirmed=self.trees.first)
        return action, name, row

    def summary(self, t, s):
        return dict(super().summary(t, s), policy='three_logs_or_early_refuge',
                    tree_search=self.trees.summary(),
                    three_logs_tick=self.log3_at, pick_only_at=self.pick_only_at,
                    shelter_deadline=SHELTER_AT)


class ExploreFirst:
    def __init__(self):
        super().__init__()
        self.resume = None
        self.exploration_return = []

    def advance(self,t,s,placed):
        # Re-enter the surface explorer even when the original exploration
        # ended early with a stall. Restore the phase cursor before the
        # existing scheduler indexes its next event.
        reached = max(s['dist'],self.radius) >= 32
        descent = self.feet.top and self.feet.mode
        urgent = s['life'] <= 10 and s['air'] >= 300
        if self.resume is not None and (reached or t>=1600 or urgent or s['log']<self.log_target):
            self.phase=self.resume
            self.resume=None
            self.motion=None
            self.exploration_return[-1].update(end=t,dist_end=s['dist'],
                reason='safety' if urgent else 'dist32' if reached else 'deadline' if t>=1600 else 'inventory')
        if (self.resume is None and self.phase in ('wood','explore') and
                s['log']>=self.log_target and not reached and t<1600 and not urgent and not descent):
            self.resume=self.phase
            self.phase='explore'
            self.exploration_return.append(dict(start=t,dist_start=s['dist'],previous=self.resume))
            if self.early:
                self.early.update(stop=t,logs=int(s['log']),reason='finish_exploration')
                self.early=None
            self.used=self.late_resumed=True
            self.motion=None
            self.wood.queue.clear()
            self.wood.batch.finish_episode(s)
            self.refuge.cancel()
            self.progress=None
            self.course=self.make_course(s['yaw'])
        return super().advance(t,s,placed)

    def early_exit(self,phase,t,s):
        # Distance and time remain hard cutoffs in Joint.advance. Ignore
        # three_logs_ready and stalled_exploration only inside this window.
        if self.resume is not None and phase=='explore':
            return None
        return super().early_exit(phase,t,s)

    def summary(self,t,s):
        return dict(super().summary(t,s),exploration_return=self.exploration_return)


def priority_controller():
    import cv2
    import numpy as np
    from sprint_day import Candidate, GuidedLogs, Ground
    from route10 import Course
    from joint_mine import JointMine
    from refuge import Refuge

    class PriorityLogs(TimedRecipes, GuidedLogs):
        pass

    class PriorityGround(Ground):
        def recover_crown(self, s, t):
            super().recover_crown(s, t)
            self.max_time = min(1060, SHELTER_AT-t)

    class StagingArea(Refuge):
        def prepare(self, frame, s, t, a):
            if not self.inspect:
                return super().prepare(frame,s,t,a)
            # Stay on the verified tile and keep looking for trees until the
            # decision. Return the camera to the ground for a safe first dig.
            down = t >= TREE_CHECK-4 and t-self.last_hint_for_scan > 16
            tilt = np.clip((90 if down else 5)-s['pitch'], -30, 30)
            a.update(sneak=1, camera=np.array([tilt, 15 if not down and t%8==0 else 0], 'f'))
            return a, 'refuge_scan', {} if t%4==0 else None

        last_hint_for_scan = -1000

    class PriorityDay(ExploreFirst, ThreeLogSchedule, Candidate):
        make_course=staticmethod(Course)
        recipe_class=PriorityLogs
        day_advance=JointMine.advance

        def __init__(self):
            super().__init__()
            self.feet = PriorityGround()
            self.refuge = StagingArea()

        def scan_from_site(self, obs):
            self.vision.look(cv2.resize(obs['pov'], (64,64), interpolation=cv2.INTER_AREA))

    return PriorityDay


def make_agent():
    controller = priority_controller()
    from joint_night import LocalAgent
    return LocalAgent(controller)
