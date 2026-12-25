"""Clock boundaries and pickup protection for the opening controller."""
import numpy as np
from open_scan import Opening

s=dict(log=0,yaw=0,x=0,z=0,dist=0)
near=[55,24,73,90,.8]
close=[40,10,88,120,.85]
far=[59,32,69,84,.95]

scan=Opening()
assert [scan.step(i,s,None) for i in range(12)]==['scan']*12
assert scan.turns*30==360
assert all(scan.step(i,s,None)=='wood' for i in range(12,1000))
assert scan.step(1000,s,None)=='explore'

# The old 307 clock returned to exploration at tick 406.
scan=Opening()
for i in range(6):assert scan.step(i,s,None)=='scan'
assert scan.step(6,s,near)=='wood' and scan.turns==6
assert all(scan.step(i,s,None)=='wood' for i in range(7,1000))
assert scan.step(1000,s,None,True)=='wood'
assert scan.step(1001,s,None)=='wood'
assert scan.step(1599,s,None)=='wood'
scan=Opening()
assert scan.step(1000,s,None)=='explore'
assert scan.step(1004,s,far)=='wood'
assert scan.step(1400,s,None)=='wood'
assert scan.step(1599,dict(s,log=2),None)=='wood'
assert Opening().step(1599,s,far)=='wood'
assert Opening().step(1564,s,None,material=True)=='wood'
assert Opening().step(1300,s,near)=='wood'
assert Opening().step(1300,dict(s,dist=30),near)=='wood'
assert Opening().step(1599,s,near,True)=='wood'
assert Opening().step(1600,s,None)=='wood'
assert Opening().step(1100,dict(s,dist=32),None)=='wood'
scan=Opening()
two=dict(s,log=2)
assert scan.step(900,two,None)=='wood'
assert scan.step(1000,two,None)=='explore'
assert scan.step(1510,two,close)=='wood'
assert scan.step(1540,two,None)=='wood'
assert scan.step(1541,dict(s,log=3),close)=='explore'
assert Opening().step(700,dict(s,log=3),near)=='explore'
from open_scan import TableGuard
from types import SimpleNamespace
guard=TableGuard()
wood=SimpleNamespace(queue=[dict(place='crafting_table')],prev_state=dict(y=72.))
ground=dict(x=-130.,y=69.,z=223.,pitch=50.,yaw=209.,air=300)
for t,y in enumerate([72.02,70.3,69.,69.,69.]):
    assert guard.prepare(t,dict(ground,y=y),wood)
assert not guard.prepare(5,ground,wood)
assert wood.prev_state['y']==69 and guard.hold_view(ground)
assert not guard.hold_view(dict(ground,y=68))
retry=TableGuard()
blocked=dict(ground,crafting_table=1)
wood.queue=[]
for miss in range(1,21):
    retry.pending_count=1
    step=retry.retry(miss,blocked,wood)
    assert wood.recipe_failures==0 and bool(step)==(miss%2==0)
    for j in range(14):
        if not step:break
        assert abs(step[1])<=30
        blocked['yaw']+=step[1]
        step=retry.retry(miss,blocked,wood)
    assert step is None
retry.pending_count=1
assert retry.retry(30,dict(blocked,crafting_table=0),wood) is None and retry.misses==0
print('OPEN_SCAN_OK')


def integrated():
    import run_open_scan  # Same import paths as the serial runner.
    from open_scan import controller
    Day=controller(local_mine='--legacy' not in sys.argv)
    from check_night import MockSurviveEnv,AgentEnvView,frame,Observer,torch
    torch.set_num_threads(1)
    env=MockSurviveEnv(seed=9321,action_repeat=1,privileged=False)
    try:
        view=AgentEnvView(env)
        obs=frame(env.reset())
        state=dict(Observer(obs).last,dist=0,life=20,food=20,air=300,log=0,meat=0)
        obs['pov'][:]=128
        a=Day()
        assert a.paths['explore'].blocked_ticks==80 and a.paths['hunt'].blocked_ticks==16
        from wood_recovery import SurfaceSafety
        safety=SurfaceSafety()
        dim=dict(state,light=4,sky=0)
        dark=np.zeros_like(obs['pov'])
        for t in range(60):
            assert safety.reflex(dark,dim,t,True) is None
        assert safety.reflex(dark,dict(dim,life=16),60,True)[0]=='flee'
        dark[90:118,44:86]=[245,100,12]
        assert safety.reflex(dark,dim,61,True)[0]=='lava_turn'
        for t in [*range(14),406,999,1000]:
            assert a.advance(t,state,False)=='explore'
            action,_,_=a.act(obs,view,t,state)
            if action.get('forward'):
                state['z']+=.1
                state['dist']+=.1
            if 12<=t<1000:assert a.opening.mode=='wood',a.opening.events
        assert a.opening.mode=='explore',a.opening.events
        a.wood.pending='chop'
        a.wood.queue=[dict(attack=1),dict(attack=1)]
        a.advance(1599,state,False)
        a.act(obs,view,1599,state)
        assert a.opening.mode=='wood' and a.wood.queue
        saved=list(a.wood.queue)
        assert a.advance(1600,state,False)=='wood'
        assert a.wood.queue==saved
        assert a.advance(1649,dict(state,log=3),False)=='wood'
        assert a.advance(1650,dict(state,log=4),False)=='craft'
        assert a.wood.pick_target==2
        a.wood.pending='place_table'
        a.wood.prev_state=dict(state,crafting_table=1)
        a.wood.queue=[dict(place='crafting_table')]
        table=dict(state,pitch=50.,crafting_table=1)
        for t in range(1650,1653):
            action,name,_=a.act(obs,view,t,table)
            assert name=='steady_table' and action.get('place')!='crafting_table'
        assert a.act(obs,view,1653,table)[0]['place']=='crafting_table'
        a.phase='tools'
        a.wood.pending='craft_sword'
        a.wood.queue=[dict(camera=np.array([-12.,5.],dtype='f')),dict(nearbyCraft='wooden_sword')]
        assert not a.act(obs,view,1654,table)[0]['camera'].any()
        assert a.act(obs,view,1655,table)[0]['nearbyCraft']=='wooden_sword'
        b=Day()
        b.advance(0,state,False)
        assert b.advance(800,dict(state,log=3,dist=9),False)=='explore'
        assert not b.resume
        assert b.advance(960,dict(state,log=3,dist=9),False)=='explore'
        assert b.resume and b.opening.reason=='three_logs'
        assert b.advance(961,dict(state,log=3,dist=32),False)=='craft'
        from pathlib import Path
        saved=Path(__file__).parent/'sprint05/149/frames.npz'
        if saved.exists():
            with np.load(saved) as z:
                rgb=z['frames'][list(z['ticks']).index(1564)]
            c=Day()
            c.advance(0,state,False)
            close_state=dict(state,yaw=208.725,pitch=8,dist=17.17)
            c.advance(1564,close_state,False)
            _,name,row=c.act(dict(obs,pov=rgb),view,1564,close_state)
            print('149_FRAME',c.opening.events,name,row)
            assert c.opening.mode=='wood' and c.opening.committed
        hs=dict(state,wooden_sword=1,wooden_pickaxe=1,hand='wooden_sword',dist=32)
        assert b.advance(1700,hs,True)=='hunt'
        armed=dict(obs,equipped_items=dict(mainhand=dict(type='wooden_sword')))
        action,name,_=b.act(armed,view,1700,hs)
        assert name=='hunt_out' and action['forward'],name
        cow=dict(kind='cow',score=.9,obj=.85,mass=.9,aux=.8,wolf=0.,crop_wolf=0.,
                 cx=64,cy=64,w=12,h=12,box=[58,58,70,70])
        for t,score in [(1752,.9),(1756,.42)]+[(t,0) for t in range(1760,1781,4)]:
            b.h.agent.predict=lambda im: [dict(cow,score=score)] if score else []
            action,name,_=b.act(armed,view,t,hs)
            print('HUNT_MOCK',t,name,b.line.mode,b.line.lost_checks)
            assert not action.get('attack')
            assert b.line.mode==('pursue' if t<1780 else 'search'),b.row
            if t==1756:assert b.row.get('track_hint'),b.row
            if t==1780:assert name=='hunt_out',b.row
        b.h.agent.predict=lambda im:[dict(cow)]
        b.act(armed,view,1784,hs)
        assert b.line.mode=='pursue'
        assert b.advance(1785,dict(hs,meat=1,beef=1),True)=='mine'
        assert any(e['phase']=='hunt' and e['reason']=='success' for e in b.events)
        if hasattr(b,'shaft') and '--legacy' not in sys.argv:
            _,name,_=b.act(armed,view,1786,hs)
            assert b.shaft.local_only and name!='return_home'
        elif hasattr(b,'shaft'):
            site=Day()
            spawn=dict(state,x=-119.5,z=237.5,y=72.,yaw=0.,pitch=0.)
            site.advance(0,spawn,False)
            assert site.home==(-119.5,237.5) and not hasattr(site,'routes')
            site.phase='mine'
            site.mine_start=6000
            start=dict(spawn,wooden_pickaxe=1,hand='wooden_pickaxe',x=-116.49,z=240.5)
            assert site.act(obs,view,6000,start)[1]=='return_home'
            assert site.act(obs,view,6001,dict(start,x=-116.5))[1]=='return_home'
            s2=dict(start,x=spawn['x'],z=spawn['z'],yaw=0.,pitch=90.)
            stone=np.full_like(obs['pov'],90)
            stone[:,::2]=120
            obs=dict(obs,pov=stone)
            for t in range(6002,6009):
                _,name,_=site.act(obs,view,t,s2)
            assert site.shaft.pick_reason=='stone_rgb',site.shaft.report
            assert name=='shaft_dig',(name,site.shaft.report)
            route=site.summary(6007,s2)['route']
            assert route['returned']==6001 and route['error_xz']==[0.,0.] and 'target' not in route
            site=site.shaft
            goal=(0,0)
            for i in range(17):assert not site.stalled(i*100,(20-i,0),goal)
            assert not site.stalled(1799,(4.1,0),goal)
            assert site.stalled(1800,(4.1,0),goal)
            face=dict(s2,yaw=90.,pitch=-18.,hand='air')
            assert site.clear_path(1620,face,(4,0),goal) is None
            assert site.clear_path(1630,face,(4,0),goal)['attack']
            assert site.clear_path(1631,dict(face,hand='wooden_sword'),(4,0),goal)['equip']=='air'
            assert site.clear_path(1632,dict(face,air=280),(4,0),goal) is None
            assert site.stalled(1800,(4,0),goal)
            assert not site.stalled(1801,(3,0),goal) and site.breaks==0
            site.pick_reason=None
            dirt=np.full_like(stone,[114,80,50])
            site.soil_sample=None
            raised=dict(s2,y=73.,dy=5.)
            assert site.dig_tool(0,raised,dirt)[0]=='soil_land'
            assert site.dig_tool(1,raised,dirt)[1]['equip']=='air'
            for t,y in [(2,73),(27,72)]:
                soil=dict(raised,hand='air',y=y)
                if t==27:assert site.dig_tool(26,soil,dirt)[0]=='soil_land'
                for i in range(t,t+24):assert site.dig_tool(i,soil,dirt)[0]=='punch_soil'
            assert site.dig_tool(51,soil,dirt) is None and site.pick_reason=='hard_block'
        print('OPEN_INTEGRATED_OK')
    finally:
        env.close()


if __name__=='__main__':
    import sys
    if '--integrated' in sys.argv:
        sys.argv.remove('--integrated')
        integrated()

