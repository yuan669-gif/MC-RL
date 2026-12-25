"""Local candidate. Require a new controller when an episode resets."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WEIGHTS=HERE/'event19'/'bc0.pt'
def build(path=WEIGHTS,*,learned_aim=False):
    for folder in (ROOT,ROOT/'experiments'/'hunt_20261214',HERE):
        if str(folder) not in sys.path:sys.path.insert(0,str(folder))
    from open_scan import controller
    base=controller()
    from student_opening import selector
    from event19 import checkpoint
    class StudentDay(base):
        def __init__(self):
            super().__init__()
            self.student=checkpoint(path)
            self.opening=selector(None,self.student)
            self.opening.goal=self.log_target
    if learned_aim:
        from aim_student19 import attach
        return attach(StudentDay,True)
    return StudentDay

def make_agent(path=WEIGHTS,*,learned_aim=False):
    cls=build(path,learned_aim=learned_aim)
    from joint_night import LocalAgent
    class EpisodeAgent(LocalAgent):
        def reset(self,*args,**kwargs):
            self.env=None
    return EpisodeAgent(cls)

if __name__=='__main__':
    a=make_agent()
    b=a.controller()
    s=dict(log=0,life=20,dist=0,air=300,pitch=0)
    assert b.opening.step(0,s,None)=='scan'
    assert b.opening.step(1000,s,[2,10,32,50,.8])=='wood'
    a.env=object()
    a.reset()
    c=a.controller()
    assert a.env is None and c.student is not b.student
    assert c.opening.step(0,s,None)=='scan'
    assert c.opening.step(1000,s,None)=='explore'
    assert b.opening.step(1001,s,None)=='wood'
    print('PASS isolated student memory, mode',c.mode,'use_dapg',c.use_dapg,'target',c.log_target)

