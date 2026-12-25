"""Same-tree recovery after pickup. Only standard observations and frozen models."""
import math,cv2
from joint_flex import (Flexible,FlexLogs,VineCut,HERE,run,guard,EVAL_SEEDS,sys,
                        subprocess,np,json,SHA,MODEL,torch)
from wood_batch_controller import xyz,matches_bark
from wood_single_controller import ground_at_crosshair
OUT=HERE/'native_128/joint08'

def end_face(frame):
    # Exposed tan end grain on the lower stump. A hint only, never a cut command.
    r,g,b=frame.astype(float).transpose(2,0,1)
    mask=(r>90)&(r>1.09*g)&(r<1.32*g)&(g>1.22*b)&(g<2.1*b)
    count,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    choices=[]
    for i in range(1,count):
        x,y,w,h,n=stats[i]
        u,v=centers[i]
        if n<65 or min(w,h)<7 or not .48<w/h<3 or n<.32*w*h:continue
        if not 6<u<58 or not 6<v<58:continue
        choices.append((n/(12+math.hypot(u-31.5,v-31.5)),u,v))
    return max(choices)[1:] if choices else None

class ChainCut(VineCut):
    yaw_step=0.
    event=None
    def start(self,frame,state,standoff):
        self.turns=0
        self.retry=False
        self.anchor=None
        return super().start(frame,state,standoff)

    def _start_cut(self,frame,state):
        self.yaw=state['yaw']
        self.extra=0
        return super()._start_cut(frame,state)

    def refocus(self,frame,s):
        if self.turns>=3 or not 25<s['pitch']<85 or self.cut_offset<=0:return None
        xy=end_face(frame)
        if xy is None:return None
        u,v=xy
        if abs(u-31.5)<4 and abs(v-31.5)<4:
            if self.confirm(frame) and not ground_at_crosshair(frame):
                self.event='confirmed_stump'
                return self._start_cut(frame,s)
            return None
        # Vertical look angles amplify yaw. Apply small corrections and reobserve.
        p=math.radians(s['pitch'])
        along=32*math.cos(p)-(v-31.5)*math.sin(p)
        down=32*math.sin(p)+(v-31.5)*math.cos(p)
        turn=math.degrees(math.atan2(u-31.5,along))
        pitch=math.degrees(math.atan2(down,math.hypot(u-31.5,along)))
        self.yaw_step=float(np.clip(turn,-30,30))
        s['_tree_target_pitch']=float(np.clip(pitch,15,84))
        self.turns+=1
        self.event='recenter_stump'
        return 'tree_aim'

    def choose(self,frame,s):
        self.event=None
        self.yaw_step=0.
        if s['life']<8 or s['air']<290:return self._finish('unsafe',s)
        dist=math.dist(xyz(s),self.cut_pose)
        if self.phase!='scan' and s['log']>self.start_logs:
            # Preserve the identity of the tree, update the camera origin after pickup.
            if dist<1.55 and abs(s['y']-self.cut_pose[1])<.45:
                self.anchor=xyz(s)
                self.trunk_pose=self.anchor
                self.turns=0
                self.event='anchor_pickup'
                if dist>.45:
                    self.pitches.extend([(-1,-73.),(-2,-82.),(-3,-89.)])
            return super().choose(frame,s)
        if self.phase=='scan' and self.anchor is not None:
            if math.dist(xyz(s),self.anchor)>.45:return self._finish('anchor_lost',s)
            if self.cut_offset>0 and (ground_at_crosshair(frame) or
                    not matches_bark(np.median(frame[30:34,30:34],axis=(0,1)),self.bark_rgb)):
                cmd=self.refocus(frame,s)
                if cmd:return cmd
        if self.phase=='pickup' and self.removed and self.waits>=4 and self.extra<12 and dist<1.5:
            self.extra+=1
            self.pickup_key='forward'
            if self.extra<=8 and dist<1.22:
                self.event='extra_pickup_step'
                self.pickup_moves+=1
                return 'tree_step'
            self.event='wait_inventory'
            return 'noop'
        if (self.phase=='cut' and self.cut_chunks>=12 and dist<.22 and not self.retry
                and abs(s['pitch'])<=20 and abs((s['yaw']-self.yaw+180)%360-180)<.5
                and np.abs(frame[29:35,29:35].astype(float)-self.reference[29:35,29:35]).mean()<6):
            # No change at the crosshair after a complete attempt. Change pitch once.
            self.retry=True
            self.phase='scan'
            self.event='static_reaim'
            s['_tree_target_pitch']=s['pitch']-15
            return 'tree_aim'
        return super().choose(frame,s)

class ChainLogs(FlexLogs):
    def reset(self):
        super().reset()
        self.batch.__class__=ChainCut

    def _emit(self,steps,repeat):
        actions=super()._emit(steps,repeat)
        if self.pending=='tree_aim' and self.batch.yaw_step:
            for action in actions:
                action['camera']=np.array(action['camera'],dtype=np.float32,copy=True)
                action['camera'][1]=self.batch.yaw_step/len(actions)
        return actions

class Chain(Flexible):
    def __init__(self):
        super().__init__()
        self.wood.__class__=ChainLogs
        self.counts={}

    def act(self,obs,env,t,s):
        action,name,row=super().act(obs,env,t,s)
        if row is not None and (self.phase=='wood' or self.early):
            b=self.wood.batch
            event=b.event if b.active else None
            if event:
                self.counts[event]=self.counts.get(event,0)+1
                row['chain']=event
                row['turn']=b.yaw_step if name=='tree_aim' else 0
            if b.active:row['pickup_moves']=b.pickup_moves
        return action,name,row

    def summary(self,t,s):
        attempts=json.loads(json.dumps(self.wood.batch.attempts,default=lambda x:np.asarray(x).tolist()))
        return dict(super().summary(t,s),chain=self.counts,attempts=attempts)

def check():
    a=Chain()
    a.wood.reset()
    def replay(seed,indices):
        d=OUT.parent/'joint07'/str(seed)
        rows=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
        with np.load(d/'frames.npz') as f:frames=dict(zip(f['ticks'],f['frames']))
        b=ChainCut(a.wood.batch.confirm)
        for j,i in enumerate(indices):
            r=rows[i]
            im=cv2.resize(frames[r['tick']],(64,64),interpolation=cv2.INTER_AREA)
            s=r['state']
            if not j:cmd=b.start(im,s,r['detail']['target']['standoff'])
            else:cmd=b.choose(im,s)
        print(seed,r['tick'],cmd,b.event,b.yaw_step)
        return b,cmd
    b,cmd=replay(149,range(314,335))
    assert cmd=='tree_aim' and 0<b.yaw_step<=30 and b.phase=='scan'
    a.wood.batch=b
    a.wood.probe={}
    a.wood.pending='tree_aim'
    act=a.wood._emit([dict(camera=np.array([1,0],np.float32))],1)
    assert abs(sum(x['camera'][1] for x in act)-b.yaw_step)<.01
    b,cmd=replay(211,range(70,90))
    assert cmd=='tree_step' and b.event=='extra_pickup_step'
    b,cmd=replay(211,range(445,458))
    assert cmd=='tree_aim' and b.retry
    b,cmd=replay(211,range(566,587))
    assert cmd=='tree_step'
    assert b.choose(None,dict(life=20,air=200,log=0))=='noop' and not b.active
    print('CHAIN_OK')

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--worker' in sys.argv:run(int(sys.argv[sys.argv.index('--worker')+1]),Chain,OUT)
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
