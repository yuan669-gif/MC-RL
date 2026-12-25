"""Replay recorded observations only, without starting Minecraft."""
import json
import numpy as np
from return_home import Probe, HERE, torch
from wood_recovery import HoldCut, SurfaceSafety
from footing import canopy,scale_depth,Footing,trunk_base
from column_descent import footprint_clear,SplitColumn
from joint_safe import hot
from wood_batch_controller import BIG_YAW
from check_active import obs
from benchmark_wood import snapshot

def frames(folder):
    with np.load(folder/'frames.npz') as p:
        return dict(zip(p['ticks'],p['frames']))

def low(f):
    return ((f.astype('u2').reshape(64,2,64,2,3).sum((1,3))+2)//4).astype('u1')

def check():
    torch.set_num_threads(2)
    bot=Probe()
    assert BIG_YAW==30 and bot.log_target==3 and bot.wood.pick_target==1
    assert isinstance(bot.wood.batch,HoldCut)
    # The old filter mistook two layers of soil under the last birch log
    # for extra wood. Check both sunlit and shaded floor patches.
    crown=frames(HERE/'handoff12/211')
    for tick in (836,913,995):
        assert trunk_base(crown[tick][59:69,59:69])
    for tick in (1077,1113,1146):
        assert not trunk_base(crown[tick][59:69,59:69])
    for seed,begin,cracks in [(83,2171,2235),(503,2705,2769),(307,656,744)]:
        d=HERE/'probe02'/str(seed)
        f=frames(d)
        rows={r['tick']:r for r in map(json.loads,(d/'trace.jsonl').read_text().splitlines())}
        s=rows[begin]['state']
        b=HoldCut(lambda im:True)
        b.start(low(f[begin]),s,.7)
        if seed!=307:
            b.cut_chunks=8
            assert b.choose(low(f[cracks]),s)=='chop'
            b.cut_chunks=10
            assert b.choose(low(f[cracks]),s)=='noop' and b.phase=='verify'
            assert b.choose(low(f[cracks+8]),s)=='chop' and b.cut_chunks==1
            assert b.prior_chunks==10
        else:
            b.cut_chunks=9
            for t in [728,736,744,752,760,768]:
                b.choose(low(f[t]),s)
            assert b.phase=='pickup'
            b.choose(low(f[784]),dict(s,log=2))
            assert b.attempts[-1]['reason']=='log_collected' and b.active
            for t in [1608,1696]:
                assert hot(f[t]) and not SurfaceSafety.detect_heat(f[t])
        if seed==83:
            b.start(low(f[2540]),rows[2540]['state'],.7)
            b.cut_chunks=10
            for t in [2620,2628,2636]:
                b.choose(low(f[t]),rows[t]['state'])
            assert b.phase=='pickup'
        if seed==503:
            for t in range(792,1057,4):
                s=rows[t]['state']
                s['dist']=rows[t]['detail']['distance']
                if bot.early_exit('explore',t,s)=='stalled_exploration':break
            else:raise AssertionError('loop missed')
    f=frames(HERE.parents[1]/'experiments/hunt_20261214/native_128/joint08/401')
    assert all(SurfaceSafety.detect_heat(f[t]) for t in (4400,4432))
    f=frames(HERE/'probe02/149')
    w=bot.wood
    w.reset()
    im=f[1597]
    bot.vision.begin(im)
    o=obs(low(im))
    s=snapshot(o)
    s.update(pitch=-5,air=300,life=20,log=0,dist=10)
    w.mem.observe(s)
    w.phase='wood'
    from joint_chain import ChainLogs
    from unittest.mock import patch
    w.probe={}
    with patch.object(ChainLogs,'choose',return_value='turn_right'):
        assert w.choose(o,s)=='tree_aim' and -30<=w.batch.yaw_step<0
        assert w.choose(o,s)=='chop' and not w.batch.active
        assert w.choose(o,s)=='chop'
        assert w.choose(o,s)=='chop'
        assert w.choose(o,s)=='turn_right'
    assert bot.early_exit('explore',100,dict(log=3))=='three_logs_ready'
    f=frames(HERE/'sceneSurvey02/149')
    assert canopy(f[0])
    assert scale_depth(f[20],f[26],1.252)[0]==0
    assert scale_depth(f[100],f[106],1.252)[0]==1
    assert scale_depth(f[20],f[20],1.252)[0] is None
    yy,xx=np.mgrid[:128,:128]-63.5
    def texture(ratio):
        a=128+32*np.cos(xx/ratio*.61)+44*np.sin(yy/ratio*.72)+18*np.cos((xx+yy)/ratio*.4)
        return np.repeat(a.astype('uint8')[:,:,None],3,axis=2)
    for drop in range(7):
        height=1.54+drop
        estimated,_=scale_depth(texture(1),texture(height/(height+1.25)),1.25)
        assert estimated==(drop if drop<=2 else None),(drop,estimated)
    quiet=np.zeros_like(f[0])
    assert scale_depth(quiet,quiet,1.25)[0] is None
    g=Footing()
    z=dict(s,x=.5,y=91,z=.5,yaw=0,air=300)
    move=g.shield((dict(forward=1,jump=1,sprint=1),'explore',{}),z,4,True)[0]
    assert move['sneak'] and not move['jump'] and not move['sprint']
    assert g.shield(({},'turn_left',{}),z,5,True)[0]['sneak']
    def straight(end,sign=1,macro='explore',turn=0,fall=0,allow=True):
        guard=Footing()
        for i in range(5):
            state=dict(z,z=sign*(end-.06*(4-i)),pitch=8,yaw=0 if sign==1 else 180,
                       y=70-(fall if i==4 else 0))
            action=dict(forward=1,sprint=1,jump=1,camera=(0,turn if i==4 else 0))
            out=guard.shield((action,macro,None),state,20+i,allow)[0]
            assert not out['jump'] and not out['sprint']
        return out['sneak']
    for sign in (1,-1):
        assert not straight(.65,sign) and not straight(1.45,sign)
        assert straight(1.19,sign) and straight(1.29,sign)
    assert straight(.65,turn=30) and straight(.65,fall=.1)
    assert straight(.65,macro='tree_step') and straight(.65,allow=False)
    # Previously the agent removed the leaf that still supported its feet.
    assert not footprint_clear(dict(x=46.757,z=199.44),-90,68)
    assert footprint_clear(dict(x=48.5,z=199.44),0,68)
    z.update(z=.7,y=88)
    seam=SplitColumn(z,0)
    z.update(z=1.,pitch=90)
    def send(tag,**kw):return tag,kw
    for i in range(18):
        if seam.reason:break
        _,out=seam.step(quiet,z,i,send)
        assert not out.get('attack')
    assert seam.reason=='end_of_pair'
    b=HoldCut(lambda im:True)
    b.start(low(f[0]),s,.7)
    b.phase='pickup'
    for _ in range(5):
        assert b._finish('pickup_timeout',s)=='noop' and b.protect_pickup
    b.choose(low(f[0]),dict(s,log=1))
    assert b.attempts[-1]['reason']=='log_collected'
    safe=SurfaceSafety()
    z=dict(s,life=20,y=91,air=300,yaw=0,sky=1,light=15)
    safe.reflex(f[0],z,0,False)
    assert safe.reflex(f[0],dict(z,life=14,y=81),6,False)[0]=='landing_brake'
    assert safe.reflex(f[0],dict(z,life=13,y=81),7,False)[0]=='flee'
    # A landing can be the first reflex. Logging on a multiple of four
    # must not assume a flee/lava heading already exists.
    from joint_safe import Safe
    from types import SimpleNamespace
    bot.safety=SurfaceSafety()
    bot.safety.reflex(quiet,z,0,False)
    view=SimpleNamespace(action_space=SimpleNamespace(no_op=dict))
    action,tag,info=Safe.act(bot,dict(pov=quiet),view,8,dict(z,life=18,y=86,yaw=60))
    assert action['sneak'] and tag=='landing_brake' and info['heading']==60
    print('WOOD_REPLAY_OK')

if __name__=='__main__':
    check()
