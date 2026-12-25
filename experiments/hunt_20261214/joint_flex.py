"""Bound the optional fourth log and separate vine clearing from log removal."""
from joint_trunk import (JointTrunk,HERE,run,guard,EVAL_SEEDS,sys,subprocess,
                         np,json,SHA,MODEL,torch,NEAR_TRUNK_WIDTH)
from joint_next import SearchLogs
from wood_single_controller import SingleWood
OUT=HERE/'native_128/joint07'
GRACE=160

def leaf_fraction(im):
    r,g,b=im[29:35,29:35].astype(float).transpose(2,0,1)
    return float(((g>r*1.08)&(g>b*1.15)).mean())

class VineCut(SingleWood):
    cleared=0
    def _start_cut(self,frame,state):
        self.minimum_chunks=8
        self.covered=leaf_fraction(frame)>=.55
        return super()._start_cut(frame,state)

    def choose(self,frame,state):
        if (self.phase=='cut' and self.covered and 1<=self.cut_chunks<=4
                and state['log']==self.start_logs and leaf_fraction(frame)<.1
                and self.confirm(frame)):
            # A thin green layer vanished before a bare hand could break wood.
            # Keep the pose and total 12-chunk cap, restart only the visual test.
            self.reference=frame.copy()
            self.minimum_chunks=self.cut_chunks+8
            self.covered=False
            self.cleared+=1
        return super().choose(frame,state)

class FlexLogs(SearchLogs):
    def reset(self):
        super().reset()
        assert isinstance(self.batch,SingleWood)
        self.batch.__class__=VineCut

class Flexible(JointTrunk):
    def __init__(self):
        super().__init__()
        self.wood.__class__=FlexLogs
        self.third=None
        self.last_approach=-100
        self.last_focus=-100

    def advance(self,t,s,placed):
        if self.third is None and s['log']>=3:self.third=t
        return super().advance(t,s,placed)

    def early_exit(self,phase,t,s):
        if phase in ('wood','explore') and self.third is not None:
            if s['log']>=4:return 'materials_ready'
            if s['log']==3 and t-self.third>=GRACE:return 'three_logs_ready'

    def recent_approach(self,t):
        return t-self.last_approach<=32 and t-self.last_focus<=16

    def act(self,obs,env,t,s):
        action,name,row=super().act(obs,env,t,s)
        if row is not None and self.early:
            target=row.get('target') or {}
            if row.get('wood_action')=='approach':self.last_approach=t
            if target and abs(target['x']-31.5)<5 and target['width']>=4:self.last_focus=t
        if row is not None and (self.phase=='wood' or self.early):
            batch=self.wood.batch
            row.update(batch_phase=batch.phase,cleared=batch.cleared,
                       attack_chunks=getattr(batch,'cut_chunks',0))
        return action,name,row

    def summary(self,t,s):
        return dict(super().summary(t,s),third_tick=self.third,grace=GRACE,
                    vine_clears=getattr(getattr(self.wood,'batch',None),'cleared',0))

def check():
    from audit_cut import episodes
    from check_active import obs
    from benchmark_wood import snapshot
    a=Flexible()
    a.wood.reset()
    assert isinstance(a.wood.batch,VineCut)
    o=obs(np.zeros((128,128,3),np.uint8))
    s=snapshot(o)
    s.update(dist=12,log=3,meat=0,food=20,air=300,planks=0)
    a.early=dict(start=0)
    assert a.advance(1196,s,False)=='explore'
    assert a.advance(1355,s,False)=='explore'
    a.wood.queue.append(dict(attack=1))
    assert a.advance(1356,s,False)=='craft'
    assert not a.wood.queue and not a.wood.sword_only
    assert a.events[-1]['reason']=='three_logs_ready'
    assert a.advance(1400,s,True)=='tools'
    for start,finish,n in [(2000,2100,4),(3150,3200,3),(2200,2360,3)]:
        a.phase='wood'
        a.events=[dict(phase='explore')]
        a.third=None
        s['log']=3
        assert a.advance(start,s,False)=='wood'
        s['log']=n
        assert a.advance(finish,s,False)=='craft'
    a.last_approach,a.last_focus=477,478
    assert a.recent_approach(480) and not a.recent_approach(512)
    # Compare only identical observations up to the first changed decision.
    changed=[]
    for seed,seq in episodes(None):
        base=SingleWood(a.wood.batch.confirm)
        new=VineCut(a.wood.batch.confirm)
        for j,(frame,state,row) in enumerate(seq):
            if j==0:
                for ctrl in (base,new):ctrl.start(frame,state,.9)
                continue
            if not base.active:break
            old=base.choose(frame,state.copy())
            action=new.choose(frame,state.copy())
            if old!=action:
                changed.append((seed,row['tick'],old,action))
                break
    print('REPLAY_DIFFERENCES',changed)
    assert changed==[(149,1938,'noop','chop')]
    print('FLEX_OK')

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--worker' in sys.argv:run(int(sys.argv[sys.argv.index('--worker')+1]),Flexible,OUT)
    elif '--check' in sys.argv:check()
    else:
        guard()
        summary=json.loads((MODEL/'frozen_scores.json').read_text())
        assert summary['sha256']==SHA and all(summary[s]['pass'] for s in ('val','test'))
        OUT.mkdir(exist_ok=True)
        for seed in (149,211,11,401,23):
            assert seed in EVAL_SEEDS
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
