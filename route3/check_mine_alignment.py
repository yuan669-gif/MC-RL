"""Offline control checks. The kinematic stand-in does not measure map success."""
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mine_alignment import MineAlignment, _lane


FRAME = np.full((128,128,3), 90, np.uint8)
ENV = SimpleNamespace(action_space=SimpleNamespace(no_op=dict))


class Base:
    def __init__(self):
        self.phase = 'mine'
        self.left = self.mine_start = 0
        self.actions = Counter()
        self.miner = SimpleNamespace(heading=0, blocked=0, wait=0, origin=None,
                                    stone_depth=None, replan=lambda:None)
        self.safety = SimpleNamespace(hp=20, until=0, detect_heat=lambda im:False)
        self.meal = SimpleNamespace(ready=lambda t,s:False, restore=None)
        self.reason = None

    def act(self, obs, env, t, s):
        return {}, 'original', {}

    def summary(self, t, s):
        return dict(mining={})


class Bot(MineAlignment, Base):
    def tick(self, s, t, frame=FRAME):
        return self.act({'pov':frame}, ENV, t, s)


def state(x=.5, z=.5):
    return dict(x=x,y=70.,z=z,pitch=89,yaw=0,air=300,life=20,
                hand='wooden_pickaxe',coal=0,torch=0)


def align(s, heading, seam=False):
    bot = Bot()
    bot.miner.heading = heading
    vx = vz = 0.
    for t in range(48):
        a, name, _ = bot.tick(s,t)
        if name == 'original':
            axis = _lane(heading)[0]
            assert abs(s[axis]%1-.5) <= .095, s
            assert bot.summary(t,s)['mining']['alignment']['actions']['aligned'] == 1
            assert bot.miner.heading == heading
            return t
        assert not a.get('attack') and a['sneak']
        pitch,yaw = a.get('camera',(0,0))
        s['pitch'] += pitch
        s['yaw'] += yaw
        side = a.get('left',0)-a.get('right',0)
        r = math.radians(s['yaw'])
        vx = .546*vx+.0294*side*math.cos(r)
        vz = .546*vz+.0294*side*math.sin(r)
        s['x'] += vx
        s['z'] += vz
        if seam and s['x'] >= .299:
            s['x'] = .299
            vx = 0
    raise AssertionError((s,bot._align_events))


def run():
    for heading in (-180,-90,0,90,180,270,360):
        for f in (.001,.1,.299,.36,.50,.64,.701,.91,.999):
            align(state(-29+f,-102+f),heading)
    s = state(.294)
    align(s,0,True)
    assert s['x']<0
    b = Bot()
    s = state()
    b._aligning = False
    for pass_no in range(2):
        b.miner.origin = (.5,.5)
        b.miner.blocked = 1
        b.tick(s,100+pass_no*200)
        assert b._aligning
        assert b.miner.heading == 90*pass_no
        b._aligning = False
    b = Bot()
    s = state()
    s['air'] = 299
    a,n,_ = b.tick(s,0)
    assert a['jump'] and n == 'mine_swim'
    s['air'] = 300
    s['y'] = 65.5
    assert b.tick(s,9)[1] == 'mine_swim'
    s['y'] = 66
    for t in range(10,14):
        b.tick(s,t)
    assert b._swim is None
    b = Bot()
    leaves = FRAME.copy()
    leaves[:,::2] = [15,30,12]
    leaves[:,1::2] = [30,110,26]
    plain = Bot()
    for t in range(3):
        assert b.tick(state(),t,leaves)[1] == plain.tick(state(),t,FRAME)[1]
    b.safety.until = 80
    assert b.tick(state(),2,leaves)[1] == 'original'
    b.phase = 'night'
    assert b.tick(state(),100)[1] == 'original'
    print('alignment directions, drag, seam, blocked walk, water, leaves, priorities passed')
    root = Path(__file__).parent/'coal'/'arms01'
    if root.exists():
        times = []
        for path in sorted(root.glob('*/*/result.json')):
            with path.with_name('trace.jsonl').open(encoding='utf8') as f:
                first = next((r for r in map(json.loads,f)
                              if r['phase']=='mine' and r['macro']=='chop'),None)
            if first:
                times.append(align(first['state'],first['detail']['heading']))
        print('recorded poses under unobstructed kinematic stand-in',len(times),'max ticks',max(times,default=0))


if __name__ == '__main__':
    run()
