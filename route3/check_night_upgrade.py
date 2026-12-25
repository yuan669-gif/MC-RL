"""Offline rule-mode checks. No JVM, game, training, or model inference."""
from contextlib import nullcontext
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from night_upgrade import upgrade_night, centered, water_ahead, opening

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'route3'/'coal'/'arms01'
sys.path.insert(0,str(ROOT/'upstream'))
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.features import snapshot


@lru_cache(None)
def rule_class():
    # These model-only dependencies are not installed in the Windows
    # simulator. Leave Night, its observation/macro logic and the unprivileged
    # course mock environment intact. No model invocation is permitted here.
    deps = dict(torch=SimpleNamespace(no_grad=lambda:lambda f:f,
                    random=SimpleNamespace(fork_rng=lambda **kwargs:nullcontext())),
                cv2=SimpleNamespace(), legacy=SimpleNamespace(WEIGHTS={},load_frozen=None))
    with patch.dict(sys.modules,deps):
        from night import Night
        return Night


def bot():
    return upgrade_night(rule_class()('rules'))


def simulation():
    env = MockSurviveEnv(seed=9321,action_repeat=1,privileged=False)
    obs = env.reset()
    n = bot()
    env.ticks = 11000
    for t in range(11000,11700):
        assert 'privileged' not in obs
        obs['pov'] = np.repeat(np.repeat(obs['pov'],2,axis=0),2,axis=1)
        state = snapshot(obs)
        action, name, detail = n.act(obs,env,t,state)
        assert not (state['hand']=='wooden_sword' and action['attack'])
        if name=='seal_above' and detail and 'allowed' in detail:
            assert 'sneak' not in detail['allowed']
        obs,_,done,_ = env.step(action)
        if n.stay:
            break
    assert n.confirmed and n.stay-n.confirmed==399 and not n.repairs, n.summary()
    # No old seal can confirm a new location after an attack.
    state['life'] -= 3
    n.act(obs,env,t+1,state)
    assert n.closed_ticks==0 and n.repairs[-1]['reason']=='hurt_under_cover'
    state['y'] -= 2
    n.observe(t+2,state)
    assert n.mem.sealed and not n.closed_ticks
    print('Course mock, first cover',n.confirmed,'stay',n.stay,'damage recovery OK')


def motion(s, boundary=None):
    n = bot()
    vx = vz = 0.
    for t in range(48):
        cmd = n.correction(s,t)
        if cmd is None:
            assert centered(s) and not n.guard_counts['center_timeout'],s
            return t
        assert cmd['sneak'] and not cmd.get('jump')
        s['yaw'] += cmd.get('camera',(0,0))[1]
        yaw = math.radians(s['yaw'])
        vx = vx*.546 - .0294*cmd.get('forward',0)*math.sin(yaw)
        vz = vz*.546 + .0294*cmd.get('forward',0)*math.cos(yaw)
        s['x'] += vx
        s['z'] += vz
        if boundary is not None and s['x']>=boundary:
            s['x'],vx = boundary,0
    raise AssertionError('No center convergence')


def recorded():
    env = MockSurviveEnv(seed=9311,action_repeat=1,privileged=False)
    obs = env.reset()
    stable = []
    for path in sorted(ARCHIVE.glob('*/*/result.json')):
        s = json.loads(path.read_text(encoding='utf8'))['night_entry']
        if s['air']>=300 and abs(s['y']-round(s['y']))<.005:
            stable.append(motion(s.copy()))
    print('Recorded dry entry poses, flat unobstructed approximation',
          len(stable),'max ticks',max(stable))
    for a,t in [('dapg/307',6112),('dapg/149',11400),('dapg/401',11000),
                ('dapg/607',6000),('bc/307',7498),('dapg/149',11541)]:
        path = ARCHIVE/a
        with (path/'trace.jsonl').open(encoding='utf8') as f:
            row = next(r for r in map(json.loads,f) if r['tick']==t)
        s = row['state']
        n = bot()
        if t in (6112,11400):
            assert not centered(s)
            motion(s.copy())
            continue
        with np.load(path/'frames.npz') as data:
            i = int(np.argmin(np.abs(data['ticks']-t)))
            obs['pov'] = data['frames'][i]
        if a in ('dapg/401','dapg/607'):
            assert water_ahead(obs['pov'])
            action,name,_ = n.act(obs,env,t,s)
            assert name=='refuge_escape' and not action['attack']
            if a=='dapg/401':
                assert action['jump']
                s.update(air=300,y=65.42)
                action,name,_=n.act(obs,env,t+1,s)
                assert name=='refuge_escape' and action['jump'] and not action['attack']
                s['y']=66
                for dt in range(2,75):
                    n.act(obs,env,t+dt,s)
                assert n.travel is None
        elif a=='bc/307':
            n.seal_tries=12
            n.anchor=(s['x'],s['y']+3,s['z'])
            n.act(obs,env,t,s)
            assert n.repairs[0]['reason']=='failed_faces'
        else:
            assert opening(obs['pov'])
            n.anchor=(s['x'],s['y']+2,s['z'])
            n.mem.sealed = 1
            n.act(obs,env,t,s)
            assert n.repairs[0]['reason']=='side_opening'
    print('Recorded shallow edge, flooded shaft, shoreline, side opening and failed faces OK')


if __name__=='__main__':
    simulation()
    motion(dict(x=.299,y=65,z=.5,air=300,yaw=42,pitch=85),boundary=.299)
    if ARCHIVE.exists():
        recorded()
