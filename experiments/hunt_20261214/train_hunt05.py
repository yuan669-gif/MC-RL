"""YOLO05: train-only hard replay, map-separated calibration, no test inputs."""
from probe_near03 import *
from active_hunt import WEIGHT,digest
from yolo03_data import aug_new
from yolo02_data import CLASSES,local_train_records,local_eval_records
from yolo02_model import TinyYolo02Aux,losses,total_loss
from yolo02_eval import object_target_scores,select_threshold
from collections import defaultdict
import torch,cv2,hashlib,time

OLD=HERE/'native_128/hunt04'
DEST=HERE/'native_128/hunt05'
HARD=OLD/'hard_v1'
WEIGHT=OLD/'best.pt'
from yolo02_data import OLD_TRAIN_ANIMAL, TRAIN_LOCAL
FIT=set(OLD_TRAIN_ANIMAL+TRAIN_LOCAL)|set(range(9860,9867))|{9910,9911,9940,9941}
VALID={9412,9413,9867,9868,9912,9942}
assert not FIT&VALID and not (FIT|VALID)&(set(EVAL_SEEDS)|{9913,9943})
TRAIN=[9910,9911]
CAL=[9912]
GROUPS=['water_empty']*2+['other_empty','water_prey','land_prey','wolf_other','chicken','chicken',
        'wolf','wolf','red','red','large','old','old','paired','hard_birch','hard_dirt','hard_grass','hard_sky']
assert not set(EVAL_SEEDS)&set(TRAIN+CAL+list(range(9860,9869)))
def pools():
    train=defaultdict(list)
    val=local_eval_records((9412,9413),())
    hashes={'train':set(),'cal':set()}
    def add(seed,im,boxes,group,split,n):
        hashes[split].add(hashlib.sha256(im.tobytes()).digest())
        if split=='train':train[group].append((im,boxes))
        else:val.append(dict(image=im,objects=boxes,group=group,map=str(seed),sequence=str(n),source='hunt04',background=not boxes))
    for seed in range(9860,9869):
        split='train' if seed<=9866 else 'cal'
        with np.load(RUN/'data/new'/f'{seed}.npz') as z:
            assert set(z['frame_split'].tolist())=={split} and set(map(int,z['frame_map']))=={seed}
            labels=defaultdict(list)
            for i,k,b in zip(z['object_frame'],z['object_species'],z['object_box']):
                labels[int(i)].append((list(map(int,b)),CLASSES.index(str(k))))
            for i,(im,g) in enumerate(zip(z['pov'],z['frame_group'])):
                add(seed,im,labels[i],str(g),split,i)
    for seed in TRAIN+CAL:
        split='train' if seed in TRAIN else 'cal'
        with np.load(OLD/str(seed)/'pairs.npz') as z:
            for im,bg,k,b,red,n in zip(*[z[x] for x in ['im','bg','kind','box','red','seq']]):
                group='red' if red else str(k) if k in ('chicken','wolf') else 'large'
                add(seed,im,[(list(map(int,b)),CLASSES.index(str(k)))],group,split,n)
                if not red:add(seed,bg,[],'paired',split,n)
    assert not hashes['train']&hashes['cal']
    old,_=local_train_records()
    train['old']=[x for key in old for x in old[key] if x[1]]
    # Use only training-map indices mined by frozen YOLO04.
    indices=json.loads((DEST/'indices.json').read_text())
    for seed in (9940,9941,9942):
        p=HARD/str(seed)
        rows=list(map(json.loads,(p/'trace.jsonl').read_text().splitlines()))
        with np.load(p/'empty.npz') as z:
            frames=z['frames']
            assert len(frames)==len(rows)==192
            for i,(r,im) in enumerate(zip(rows,frames)):
                assert r['seed']==seed and r['split']==('cal' if seed==9942 else 'train')
                if seed==9942 or i in indices[str(seed)]:
                    add(seed,im,[],'hard_'+r['group'],r['split'],i)
    assert sum(len(train[k]) for k in GROUPS if k.startswith('hard_'))==46
    train_hashes={hashlib.sha256(im.tobytes()).digest() for pool in train.values() for im,_ in pool}
    assert not train_hashes.intersection(hashlib.sha256(f['image'].tobytes()).digest() for f in val)
    assert set(int(f['map']) for f in val)==VALID
    assert all(train[k] for k in GROUPS)
    return train,val

def batch(train,e,s):
    rng=np.random.default_rng([4071,e,s])
    ims,labs=[],[]
    for k in GROUPS:
        p=train[k]
        im,labels=p[int(rng.integers(len(p)))]
        x,y=aug_new(im.copy(),[(list(b),c) for b,c in labels],rng)
        ims.append(x)
        labs.append([tuple(map(int,b))+(int(c),) for b,c in y])
    return torch.from_numpy(np.stack(ims)),labs

def evaluate(net,val,vis,legacy,wood):
    net.eval()
    with torch.no_grad():
        obj,bg=object_target_scores(net,val)
    m=select_threshold(obj,bg)
    for k in ('red','wolf','chicken','large'):
        part=[x for x in obj if x['group']==k]
        m[k]=[sum(x['score']>=m['threshold'] for x in part),len(part)]
    hard=[b for b in bg if b['group'].startswith('hard_')]
    m['hard_fp']=sum(b['score']>=m['threshold'] for b in hard)
    m['hard_n']=len(hard)
    from bark04 import BarkHunter
    from check_active import obs
    vis.new.model=net
    counts=defaultdict(int)
    poses=list(map(json.loads,(HARD/'9942/trace.jsonl').read_text().splitlines()))
    for f in val:
        if int(f['map']) not in (9912,9942):continue
        hard_map=int(f['map'])==9942
        pitch=poses[int(f['sequence'])]['pitch'] if hard_map else 0.
        row,act=BarkHunter(vis,legacy,wood).choose(dict(obs(f['image']),location_stats=dict(pitch=pitch)),0)
        if act.get('attack'):
            counts['empty' if f['background'] else 'wolf' if f['group']=='wolf' else 'prey']+=1
    m['actions']={k:counts[k] for k in ('prey','empty','wolf')}
    return m

def save(name,obj):
    tmp=DEST/(name+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(DEST/name)

def main():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(4071)
    cv2.setNumThreads(1)
    assert digest(WEIGHT)=='0f901ae662939b9b0083fc96e1aef0335f715ebf77476918d76be5fc235a2ad2'
    train,val=pools()
    net=TinyYolo02Aux()
    net.load_state_dict(torch.load(WEIGHT,map_location='cpu',weights_only=False)['state_dict'])
    from bark04 import FrozenTrunkSignal,WOOD
    from cross04 import load_legacy
    from validate_hunt04 import NewVision
    vis,legacy,wood=NewVision(),load_legacy(),FrozenTrunkSignal(WOOD)
    files=[Path(__file__),HERE/'collect_hunt04.py',WEIGHT,RUN/'src/yolo03_data.py',BASE2/'yolo02_model.py',BASE2/'yolo02_data.py']
    files+=[OLD/str(s)/'pairs.npz' for s in TRAIN+CAL]+[RUN/'data/new'/f'{s}.npz' for s in range(9860,9869)]
    files+=[DEST/'indices.json']+[HARD/str(s)/file for s in (9940,9941,9942) for file in ('empty.npz','trace.jsonl')]
    info=dict(fit=sorted(FIT),valid=sorted(VALID),holdout=[9913,9943],train_counts={k:len(v) for k,v in train.items()},cal=len(val),batch=GROUPS,hashes={str(p):digest(p) for p in files})
    pre=DEST/'preflight.json'
    if '--check' in sys.argv:
        baseline=evaluate(net,val,vis,legacy,wood)
        (DEST/'baseline04.json').write_text(json.dumps(baseline,indent=2))
        net.train()
        x,y=batch(train,1,1)
        loss=total_loss(losses(net(x),y,True),True)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        print('CHECK OK',float(loss),info['train_counts'],len(val),baseline)
        pre.write_text(json.dumps(info,indent=2))
        return
    assert info==json.loads(pre.read_text())
    assert not (DEST/'last.pt').exists()
    epochs,steps=12,100
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0001,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    best=None
    start=time.monotonic()
    for e in range(1,epochs+1):
        guard()
        net.train()
        for s in range(1,steps+1):
            x,y=batch(train,e,s)
            opt.zero_grad(set_to_none=True)
            loss=total_loss(losses(net(x),y,True),True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            if s==1 or s%20==0:print(f'TRAIN epoch {e}/{epochs} step {s}/{steps} loss {loss.item():.4f} elapsed {time.monotonic()-start:.1f}s',flush=True)
        m=evaluate(net,val,vis,legacy,wood)
        print('CAL',e,json.dumps(m),flush=True)
        rank=(int(m['feasible']),-m['wolf_fp'],m['prey_recall']+.15*m['chicken'][0]/max(1,m['chicken'][1])+.1*m['red'][0]/max(1,m['red'][1])-.1*m['other_fp']/max(1,m['other_n']),-m['hard_fp'])
        actions=m['actions']
        rank=(-actions['wolf'],*rank[:2],rank[2]+.002*actions['prey']-.012*actions['empty'],rank[3])
        ck=dict(epoch=e,state_dict=net.state_dict(),metrics=m)
        save('last.pt',dict(ck,optimizer=opt.state_dict(),schedule=sched.state_dict(),rng=torch.get_rng_state()))
        if best is None or rank>best:
            save('best.pt',ck)
            best=rank
            (DEST/'best.json').write_text(json.dumps(dict(epoch=e,metrics=m),indent=2))
    print('TRAIN_COMPLETE',flush=True)

if __name__=='__main__':
    BASE2=HERE/'native_128/yolo_02_prep'
    main()
