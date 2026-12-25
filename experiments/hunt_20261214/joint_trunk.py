"""Frozen trunk proposals for exploration and far approach, joint06 only."""
import hashlib,json
from joint_forest import (Forest,guard,run,HERE,EVAL_SEEDS,sys,subprocess,
                          np,cv2,lava_pixels,shore_features)
from wood_single_controller import NEAR_TRUNK_WIDTH
sys.path.insert(0,str(HERE.parent))
from wood_yolo_01.trunk import TrunkYOLO,predict,torch
MODEL=HERE.parent/'wood_yolo_01'
OUT=HERE/'native_128/joint06'
SHA='cd6f4cdd6ad4718c4271cae95d4cba19389a7c82973ff612e93d1b80d934232f'

class Proposals:
    def __init__(self,original):
        self.original=original
        path=MODEL/'best.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('Unverified checkpoint')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.net=TrunkYOLO()
        self.net.load_state_dict(ck['state_dict'],strict=True)
        self.net.eval().requires_grad_(False)
        self.cut=ck['val']['cut']
        assert self.cut==.40 and ck['epoch']==22
        self.calls=self.guided=0

    def __getattr__(self,name):
        return getattr(self.original,name)

    def begin(self,rgb):
        self.rgb=rgb
        self.box=None
        self.checked=False

    def look(self,frame):
        if not self.checked:
            self.checked=True
            if shore_features(frame)[0]<=.18 and lava_pixels(frame)<10:
                self.calls+=1
                detections=predict(self.net,torch.from_numpy(np.ascontiguousarray(self.rgb)[None]),self.cut)[0]
                if len(detections):self.box=detections[0].tolist()
        return self.box

    def first_target(self,frame,close_range=False):
        existing=self.original.first_target(frame,close_range=close_range)
        if existing is not None:return existing
        box=self.look(frame)
        if not box:return None
        x,y,u,v,score=box
        width=(u-x)/2
        # Never allow an unconfirmed detection to reach batch.start().
        if width>=NEAR_TRUNK_WIDTH:return None
        self.guided+=1
        return dict(x=(x+u)/4-.5,y=(y+v)/4-.5,width=width,height=(v-y)/2,
                    cue='yolo_far',confidence=score)

class JointTrunk(Forest):
    use_trunk=True
    def __init__(self):
        super().__init__()
        if not self.use_trunk:return
        self.vision=Proposals(self.wood.batch_cue)
        self.wood.batch_cue=self.vision

    def early_signal(self,frame):
        if not self.use_trunk:return super().early_signal(frame)
        if self.vision.look(frame):return 'yolo_trunk'

    def act(self,obs,env,t,s):
        if not self.use_trunk:return super().act(obs,env,t,s)
        self.vision.begin(obs['pov'])
        action,name,detail=super().act(obs,env,t,s)
        if detail is not None and self.vision.checked:
            detail['yolo_trunk']=self.vision.box
        return action,name,detail

    def summary(self,t,s):
        if not self.use_trunk:return dict(super().summary(t,s),trunk_checks=0,trunk_guided=0)
        return dict(super().summary(t,s),trunk_sha=SHA,trunk_cut=self.vision.cut,
                    trunk_checks=self.vision.calls,trunk_guided=self.vision.guided)

def check():
    from check_active import obs
    from benchmark_wood import snapshot
    class Space:
        def no_op(self):return {}
    class View:
        action_space=Space()
        action_repeat=1
    a=JointTrunk()
    cue=a.vision
    f=np.zeros((64,64,3),np.uint8)
    cue.begin(np.zeros((128,128,3),np.uint8))
    cue.checked=True
    cue.box=[45,5,83,120,.91]
    assert cue.first_target(f,True)['width']<NEAR_TRUNK_WIDTH
    cue.box=[44,5,84,120,.91]
    assert cue.first_target(f,True) is None
    assert cue.confirm(f)==cue.original.confirm(f)
    samples=np.load(MODEL/'frames.npy',mmap_mode='r')
    rows=json.loads((MODEL/'manifest.json').read_text())
    count=0
    for im,m in zip(samples,rows):
        if m['split']!='val':continue
        cue.begin(im.copy())
        low=cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA)
        if not a.early_signal(low):continue
        count+=1
        if count==1:
            o=obs(im.copy())
            o['inventory']={}
            o['equipped_items']['mainhand']['type']='air'
            s=snapshot(o)
            s.update(dist=0,log=0,meat=0,air=300,pitch=0)
            a.advance(0,s,False)
            _,_,row=a.act(o,View(),0,s)
            assert row['skill']=='early_wood' and row['signal']=='yolo_trunk'
    assert count==33
    print('JOINT_TRUNK_OK',count,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    if '--worker' in sys.argv:run(int(sys.argv[sys.argv.index('--worker')+1]),JointTrunk,OUT)
    elif '--check' in sys.argv:check()
    else:
        guard()
        summary=json.loads((MODEL/'frozen_scores.json').read_text())
        if summary['sha256']!=SHA or not all(summary[s]['pass'] for s in ('val','test')):
            raise RuntimeError('Gate failed')
        OUT.mkdir(exist_ok=True)
        for seed in (149,211,11,401,23):
            assert seed in EVAL_SEEDS
            if (OUT/str(seed)/'result.json').exists():continue
            guard()
            print('START',seed,flush=True)
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
            guard()
            print('CLOSED',seed,flush=True)
