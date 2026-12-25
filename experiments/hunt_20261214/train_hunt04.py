"""Map-isolated detector fine tune, trained from B_final. Never loads held-out 9913."""
from probe_near03 import *
from active_hunt import WEIGHT,digest
from yolo03_data import aug_new
from yolo02_data import CLASSES,local_train_records,local_eval_records
from yolo02_model import TinyYolo02Aux,losses,total_loss
from yolo02_eval import object_target_scores,select_threshold
from collections import defaultdict
import torch,cv2,hashlib,time

DEST=HERE/'native_128/hunt04'
TRAIN=[9910,9911]
CAL=[9912]
GROUPS=['water_empty']*2+['other_empty','water_prey','land_prey','wolf_other','chicken','chicken',
        'wolf','wolf','red','red','large','old','old','paired']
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
        with np.load(DEST/str(seed)/'pairs.npz') as z:
            for im,bg,k,b,red,n in zip(*[z[x] for x in ['im','bg','kind','box','red','seq']]):
                group='red' if red else str(k) if k in ('chicken','wolf') else 'large'
                add(seed,im,[(list(map(int,b)),CLASSES.index(str(k)))],group,split,n)
                if not red:add(seed,bg,[],'paired',split,n)
    assert not hashes['train']&hashes['cal']
    old,_=local_train_records()
    train['old']=[x for key in old for x in old[key] if x[1]]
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

def evaluate(net,val):
    net.eval()
    with torch.no_grad():
        obj,bg=object_target_scores(net,val)
    m=select_threshold(obj,bg)
    for k in ('red','wolf','chicken','large'):
        part=[x for x in obj if x['group']==k]
        m[k]=[sum(x['score']>=m['threshold'] for x in part),len(part)]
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
    assert digest(WEIGHT)=='42b4aad1eb1f78442c70a8f15a1fcf35ea2731aa11b89bec068529699e581830'
    train,val=pools()
    net=TinyYolo02Aux()
    net.load_state_dict(torch.load(WEIGHT,map_location='cpu',weights_only=False)['state_dict'])
    files=[Path(__file__),HERE/'collect_hunt04.py',WEIGHT,RUN/'src/yolo03_data.py',BASE2/'yolo02_model.py',BASE2/'yolo02_data.py']
    files+=[DEST/str(s)/'pairs.npz' for s in TRAIN+CAL]+[RUN/'data/new'/f'{s}.npz' for s in range(9860,9869)]
    info=dict(train_counts={k:len(v) for k,v in train.items()},cal=len(val),batch=GROUPS,hashes={str(p):digest(p) for p in files})
    pre=DEST/'preflight.json'
    if '--check' in sys.argv:
        x,y=batch(train,1,1)
        loss=total_loss(losses(net(x),y,True),True)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        print('CHECK OK',float(loss),info['train_counts'],len(val),evaluate(net,val))
        pre.write_text(json.dumps(info,indent=2))
        return
    assert info==json.loads(pre.read_text())
    assert not (DEST/'last.pt').exists()
    epochs,steps=16,120
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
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
        m=evaluate(net,val)
        print('CAL',e,json.dumps(m),flush=True)
        rank=(int(m['feasible']),-m['wolf_fp'],m['prey_recall']+.15*m['chicken'][0]/max(1,m['chicken'][1])+.1*m['red'][0]/max(1,m['red'][1])-.1*m['other_fp']/max(1,m['other_n']))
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
