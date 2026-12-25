"""Read-only tests using archived observations; no worlds, models or game dependencies."""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from hunt_upgrade import distractor, drop_pixel, install_hunt, transient_heat


ROOT = Path(__file__).resolve().parent
ARMS = ROOT / 'coal/arms01'
PAIRS = ROOT.parent / 'experiments/hunt_20261214/native_128/hunt04'


def replay(folder):
    directory = ARMS / folder
    with (directory / 'trace.jsonl').open(encoding='utf8') as f:
        rows = {r['tick']:r for r in map(json.loads,f)}
    with np.load(directory / 'frames.npz') as z:
        frames = dict(zip(z['ticks'],z['frames']))
    return rows, frames


def test_vetoes():
    # All were armed attack attempts. Regression fixtures from evaluated maps
    # are explicitly separate from the non-course annotated positive patches.
    bad = {
        'bc/11':[1517], 'bc/83':[2403], 'bc/401':[3318],
        'rules/47':[2907], 'rules/307':[1185], 'dapg/211':[4878],
        'rules/401':[2720,3268,3304,3376,4472,4540,4564,4764,5100,5364],
        'dapg/401':[2408,2428],
    }
    good = {'bc/211':[3164,3700,3912,3952], 'rules/607':[1213,2269,2305,2749],
            'dapg/211':[3926,4046,4078,5234], 'dapg/11':[3900,4020,4048]}
    counts = Counter()
    for folder in sorted(set(bad)|set(good)):
        rows,frames = replay(folder)
        for t in bad.get(folder,[]) + good.get(folder,[]):
            assert rows[t]['macro'] == 'attempt'
            target = rows[t]['detail']['target']
            why = distractor(frames[t],target)
            assert bool(why) == (t in bad.get(folder,[])), (folder,t,why)
            counts[why or 'prey_ok'] += 1
            assert not distractor(frames[t],dict(target,wolf=.92))
    print('Hand-reviewed swing fixtures',dict(counts))
    clear = Counter()
    loose_hints = 0
    for k in (9910,9911,9912,9913):
        with np.load(PAIRS / str(k) / 'pairs.npz') as z:
            for im,box,red,kind in zip(z['im'],z['box'],z['red'],z['kind']):
                if red or kind == 'wolf':
                    continue
                assert not distractor(im,dict(box=box,kind=kind)), (k,kind)
                clear[str(kind)] += 1
                loose_hints += int(drop_pixel(im,8) is not None)
    print('Preserved annotated non-red boxes, not detector results',dict(clear))
    print('Unconditional colour hints on living prey images',loose_hints,'of',sum(clear.values()))


def test_adapter():
    # No weight loading. Exercise both priority levels exactly as in joint_day:
    # reflex, inner hazard check, candidate veto and post-contact action.
    guard = lambda:NS(escape=[],hazard=lambda *args:'avoid')
    safety = NS(hp=20,detect_heat=lambda im:True)
    safety.reflex = lambda frame,s,t,hunt: 'avoid' if safety.detect_heat(frame) else None
    agent = NS(hazard=guard(),last_attack=-1000,drop_search=lambda *args:'original',
               pending=None,stuck=0)
    hunter = NS(agent=agent,check=NS(wolves=[]),detect=lambda im:[],
                choose=lambda obs,t:(rows[t]['detail'],None))
    day = NS(safety=safety,h= hunter,hazard=guard(),phase='hunt')
    hooks = install_hunt(day)
    assert hooks is install_hunt(day)
    assert agent.detector == hunter.detect
    rows,frames = replay('bc/211')
    for t in (3164,3952):
        agent.last_attack=t
        hunter.choose({},t)
        frame = frames[t+4]
        state = rows[t+4]['state']
        assert not safety.reflex(frame,state,t+4,True)
        assert safety.detect_heat(frame)  # scoped to the specific reflex call
        probe = {}
        assert not agent.hazard.hazard(None,state,t+4,probe)
        assert probe.get('heat_exception') == 'contact'
        assert safety.reflex(frame,state,t+4,False)
        assert safety.reflex(frame,state,t+12,True)
        assert safety.reflex(frame,dict(state,life=16),t+4,True)
        mixed = frame.copy()
        mixed[96:110,45:68] = (253,135,12)
        assert safety.reflex(mixed,state,t+4,True)
    rows,frames = replay('bc/47')
    for t in (1588,1600,1656,1760,5856):
        frame = frames[t]
        assert transient_heat(frame,1000) == 'distant_crop'
        mixed = frame.copy()
        mixed[100:107,58:68] = (196,124,18)
        assert not transient_heat(mixed,1000)
        mixed[100:107,58:68] = (241,107,7)
        assert not transient_heat(mixed,1000)
    print('Passed nested heat/flash, damage, near orange and crop controls')
    for folder,contact,observed in (('dapg/211',5238,5278),('rules/607',2753,2773)):
        rows,frames = replay(folder)
        s=rows[contact]['state']
        assert hooks.track(agent,s,contact,dict(feedback='flash'),[],None)=='original'
        hunter.view=frames[observed]
        s=rows[observed]['state']
        assert hooks.track(agent,s,observed,{},[(0,None,True)],None)=='original'
        hunter.check.wolves=[{}]
        assert hooks.track(agent,s,observed,{},[],None)=='original'
        hunter.check.wolves=[]
        assert hooks.track(agent,s,observed,{},[],lambda *a,**kw:a[0])=='collect_item'
        assert hooks.track(agent,dict(s,meat=1),observed+4,{},[],None)=='original'
        assert hooks.track(agent,s,contact+120,{},[],None)=='original'
    print('Passed post-hit item steering, linked-target / wolf veto, inventory and timeout')


if __name__=='__main__':
    test_adapter()
    test_vetoes()
