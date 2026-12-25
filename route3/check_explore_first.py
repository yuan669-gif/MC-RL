"""Offline schedule regressions using the actual phase loop with no JVM."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
from explore_first import ExploreFirst

root=Path(__file__).resolve().parents[1]
path=root/'experiments/hunt_20261214/joint_day.py'
cls=next(item for item in ast.parse(path.read_text(encoding='utf8')).body
         if isinstance(item,ast.ClassDef) and item.name=='Joint')
method=next(item for item in cls.body if isinstance(item,ast.FunctionDef) and item.name=='advance')
namespace={}
exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)


class Base:
    log_target=3
    def __init__(self):
        self.limits=dict(explore=1600,wood=3200,craft=3600,tools=4200,hunt=6000)
        self.radius=0
        self.home=(0.,0.)
        self.feet=NS(top=False,mode=None)
        self.early=dict(start=10)
        self.wood=NS(queue=[1],batch=NS(finish_episode=lambda s:None))
        self.refuge=NS(cancel=lambda:None)
        self.phase='explore'
        self.started=0
        self.events=[]
        self.ate=False

    make_course=staticmethod(lambda yaw:NS(main=yaw))

    def advance(self,t,s,placed):
        if self.feet.top and self.feet.mode:return self.phase
        if s['life']<=10 and s['air']==300:return 'night'
        return namespace['advance'](self,t,s,placed)

    def early_exit(self,phase,t,s):
        if phase=='explore' and s['log']>=3:return 'three_logs_ready'


class Check(ExploreFirst,Base):
    pass


def main():
    s=dict(log=3,dist=7,life=20,air=300,x=7,z=0,yaw=0,planks=0,meat=0,food=20,
           wooden_sword=0,wooden_pickaxe=0,hand='air')
    for phase in ['explore','wood']:
        for end,dist in ((900,32),(1600,29)):
            a=Check()
            if phase=='wood':
                a.phase='wood'
                a.events=[dict(phase='explore',reason='stalled_exploration')]
            assert a.advance(420,s,False)=='explore'
            assert a.course.main==s['yaw'] and not a.early and not a.wood.queue
            assert a.advance(end-1,dict(s,dist=31.9),False)=='explore'
            assert a.advance(end,dict(s,dist=dist),False)=='craft'
            assert len(a.events)==2 and a.wood.phase=='craft' and not a.wood.sword_only
    a=Check()
    a.radius=33
    assert a.advance(520,s,False)=='craft'
    a=Check()
    assert a.advance(1601,s,False)=='craft'
    a=Check()
    a.feet.top=a.feet.mode=True
    assert a.advance(740,s,False)=='explore' and a.resume is None
    a.feet.mode=None
    assert a.advance(780,s,False)=='explore' and a.resume
    assert a.advance(790,dict(s,life=8),False)=='night'
    print('EXPLORE_FIRST_OK')


if __name__=='__main__':main()
