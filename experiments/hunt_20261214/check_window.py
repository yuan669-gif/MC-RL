"""No simulator. Check pulse duration, priorities, timing and tool prerequisites."""
from hunt_window import HuntWindow
import numpy as np

class Probe:
    def choose(self,obs,t):
        return dict(action='attempt',walk_ticks=2),dict(attack=1,forward=1)

def run():
    im=np.zeros((128,128,3),dtype=np.uint8)
    inv={'wooden_sword':1,'wooden_pickaxe':1}
    obs=dict(pov=im,inventory=inv)
    a=HuntWindow(Probe,budget=8)
    assert a.step(dict(obs,inventory={'wooden_sword':1}),40) is None and a.start is None
    moves=[a.step(obs,i) for i in range(41,49)]
    assert [m['attack'] for m in moves]==[1,0,0,0]*2
    assert [m['forward'] for m in moves]==[1,1,0,0]*2
    assert a.step(obs,49) is None and a.reason=='budget'
    for change,why in [(dict(inventory=dict(inv,porkchop=1)),'meat'),
                       (dict(life_stats={'life':11}),'recover'),
                       (dict(life_stats={'air':290}),'recover'),
                       (dict(inventory={}), 'lost_sword')]:
        a=HuntWindow(Probe)
        a.step(obs,702)
        assert a.step(dict(obs,**change),703) is None and a.reason==why
        assert a.step(obs,704) is None
    a=HuntWindow(Probe)
    a.step(obs,5999)
    assert a.step(obs,6000) is None and a.reason=='deadline'
    a=HuntWindow(Probe)
    a.step(obs,41)
    assert a.step(obs,43) is None and a.reason=='interrupted'
    print('HUNT WINDOW OK')

if __name__=='__main__':
    run()
