"""Offline integration tests on archived standard observations, no game interaction."""
from test_sprint import ROOT, signature
from vision_day import controller, DATA
import numpy as np
from collections import Counter
import torch, json

Day=controller()
from check_night import frame, MockSurviveEnv, AgentEnvView, Observer
from check_active import obs as make_obs
from joint_safe import hot
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
env=MockSurviveEnv(seed=9321,action_repeat=1,privileged=False)
o=frame(env.reset())
s=dict(Observer(o).last,dist=0,air=300,life=20,food=20,meat=0,log=0)
bot=Day()
assert bot.advance(0,s,False)=='explore'
bot.act(o,AgentEnvView(env),0,s)
assert bot.wood.batch_cue is bot.vision
assert bot.vision.net.training is False and bot.vision.cut==.40
assert bot.advance(12000,s,False)=='night'
assert bot.summary(12000,s)['trunk_sha'].startswith('33069f')
env.close()
print('VISION_INIT_OK',len(signature(True)),flush=True)

bot=Day()
bot.phase='hunt'
hits=Counter()
for seed in [58428,58429]:
    with np.load(DATA/'close01'/str(seed)/'samples.npz') as z:
        for im,k in zip(z['im'],z['kind']):
            bot.signals.begin(100,im)
            before=hot(im)
            after=bot.signals.heat_check(im)
            if k!='pumpkin':assert not before or after
            hits[k+'_suppressed']+=int(before and not after)
            hits[k]+=int(after and not before)
            hits[k+'_original']+=int(before)
assert bot.signals.count['confirmed_lava']>0
print('HAZARD',dict(hits),flush=True)
with np.load(ROOT/'experiments/hunt_20261214/native_128/hunt04/9913/pairs.npz') as z:
    from joint_day import LocalTrack
    from hunt_upgrade import HuntUpgrade
    from types import SimpleNamespace
    old=bot.h
    n=0
    for im,k in zip(z['im'],z['kind']):
        # Independent stills have no pending feedback, track, or missed swings.
        bot.h=type(old)(old.vision,(old.legacy,old.threshold),old.wood)
        bot.h.agent.drop_search=bot.h.check=LocalTrack()
        hook=SimpleNamespace(h=bot.h,phase='hunt',safety=type(bot.safety)(),hazard=type(bot.hazard)())
        upgrade=HuntUpgrade(hook)
        bot.signals.detect=upgrade.detect
        bot.h.detect=bot.h.agent.detector=bot.signals.verify
        bot.signals.begin(0,im)
        row,action=bot.h.choose(dict(make_obs(im),location_stats=dict(pitch=0)),0)
        if k=='wolf':assert not action.get('attack')
        n+=int(action.get('attack',0))
    print('DETECTOR_PATH',dict(bot.signals.count),n,flush=True)
    assert bot.signals.count['hunt_checks'] and n
bot.phase='mine'
bot.signals.begin(16,im)
assert bot.signals.count['ore_checks']==1
print('VISION_OK')
