"""Learn the opening skill selector. The existing motor skills and safety guards stay shared."""
from copy import copy
from pathlib import Path
import numpy as np
from open_scan import Opening
ACTIONS=('scan','wood','explore')
FEATURES=('time','outward','logs','goal','hp','air','pitch','scanning','turns','busy',
          'material','seen','x','y','width','height','score','prev_scan','prev_wood',
          'prev_explore','recent_tree','since_progress')
def features(agent,t,s,box,busy,material,last_tree,last_progress):
    geom=[0.]*5
    if box:
        x,y,u,v,score=map(float,box)
        geom=[(x+u)/256.,(y+v)/256.,(u-x)/128.,(v-y)/128.,score]
    v=np.array([t/1600.,s['dist']/32.,s['log']/4.,agent.goal/4.,s['life']/20.,
                s['air']/300.,s['pitch']/90.,agent.scanning,agent.turns/12.,
                bool(busy),bool(material),bool(box),*geom,*[agent.mode==a for a in ACTIONS],
                max(0,1-(t-last_tree)/160.),min(1,(t-last_progress)/160.)],np.float32)
    if not np.isfinite(v).all() or v.shape!=(len(FEATURES),):raise ValueError('features')
    # No teacher label, branch name, map ID, absolute position or future observation.
    return v,np.array([agent.scanning and t<12 and agent.turns<12,True,True],bool)

def oracle(agent,t,s,box,busy,material):
    # Label the state the student actually reached, with no mutation of student memory.
    expert=copy(agent)
    expert.events=[]
    return ACTIONS.index(Opening.step(expert,t,s,box,busy,material))

def selector(records,student=None,collect_labels=False):
    class Selector(Opening):
        def __init__(self):
            super().__init__()
            self.last_tree=-10000
            self.last_progress=0
            self.farthest=0.
        def step(self,t,s,box,busy=False,material=False):
            if s['log']>self.logs or s['dist']>self.farthest+1:
                self.last_progress=t
                self.farthest=max(self.farthest,float(s['dist']))
            if box or material:self.last_tree=t
            vec,mask=features(self,t,s,box,busy,material,self.last_tree,self.last_progress)
            if student is None:
                name=super().step(t,s,box,busy,material)
                chosen=label=ACTIONS.index(name)
            else:
                label=oracle(self,t,s,box,busy,material) if collect_labels else -1
                chosen=int(student(vec.copy(),mask.copy()))
                if not 0<=chosen<len(ACTIONS) or not mask[chosen]:raise ValueError('illegal selection')
                self.logs=int(s['log'])
                name=ACTIONS[chosen]
                if name=='scan':self.turns+=1
                else:
                    self.scanning=False
                    if self.start is None:self.start=t
                # Only the student's previous choices determine commitment.
                self.committed=bool(name=='wood' and t>=1000 and (busy or box or material or self.committed))
                self.select(t,name,'student')
            assert mask[chosen] and (label<0 or mask[label])
            if records is not None:records.append((int(t),vec,mask,label,chosen))
            return name
    return Selector()

def wrap(base,records,student=None,collect_labels=False):
    class Guided(base):
        def __init__(self):
            super().__init__()
            self.opening=selector(records,student,collect_labels)
            self.opening.goal=self.log_target
    return Guided

def make_agent(student):
    if student is None:raise ValueError('student required')
    from open_scan import controller
    from joint_night import LocalAgent
    return LocalAgent(wrap(controller(),None,student))

def export(records,path,seed):
    if seed in (11,23,47,83,149,211,307,401,503,607):raise ValueError('No course maps for training')
    if not records:raise ValueError('No decisions')
    t,v,m,y,a=map(np.asarray,zip(*records))
    assert (np.diff(t)>0).all() and (y>=0).all()
    np.savez_compressed(path,ticks=t,vec=v,mask=m,labels=y,actions=a,groups=np.full(len(t),seed),
                        feature_names=FEATURES,action_names=ACTIONS)

def check():
    import unittest.mock as mock
    rec=[]
    teacher=selector(rec)
    ref=Opening()
    s=dict(log=0,dist=0,life=20,air=300,pitch=0)
    for t in range(1600):
        s['log']=int(t>=1450)*3
        args=(t,s,[3,4,22,46,.8] if t in (5,1040) else None,False,False)
        assert teacher.step(*args)==ref.step(*args)
    assert set(r[3] for r in rec)==set(range(3))
    student=selector([],lambda v,m:2)
    with mock.patch.object(Opening,'step',side_effect=AssertionError('expert leaked')):
        assert student.step(0,dict(s,log=0),[3,4,22,46,.8])=='explore'
    data=[]
    dagger=selector(data,lambda v,m:2,True)
    assert dagger.step(0,dict(s,log=0),None)=='explore' and data[0][3:]==(0,2)
    print('PASS teacher parity, forced student disagreement, no inference oracle, DAgger label')
if __name__=='__main__':check()
