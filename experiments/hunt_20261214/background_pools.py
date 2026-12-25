"""Mine mistakes from fit maps only, keeping the previous training replay."""
import hashlib
import json
import numpy as np
import torch
from PIL import Image, ImageDraw
from hunt_probe import HERE
from collect_background import OUT,FIT,CAL,FRESH
from flock_data import TRAIN, FIELD, VALID, RETAIN, training_pools
from species_calibration import prepare,predict,NAMES

PARENT = HERE/'flock_train_01/candidate.pt'


def split_information(original):
    splits = dict(training=sorted(original+list(TRAIN+FIELD+FIT)),calibration=list(CAL),
                  validation=list(VALID+RETAIN),fresh=list(FRESH))
    all_seeds = sum(splits.values(),[])
    assert len(all_seeds)==len(set(all_seeds))
    return splits


def sample_mistakes(model,crops,label):
    # A separate pool of hard cow/pig examples, kept in addition to uniform
    # replay. Do not train entirely on the worst (potentially noisy) tail.
    with torch.inference_mode():
        prob = torch.cat([model(x).softmax(-1)[:,label]
                          for x in torch.from_numpy(crops).split(256)]).numpy()
    order = np.argsort(prob)
    return crops[order[len(order)//50:len(order)//4]],int((prob<.5).sum())


def build(visual,save_review=True):
    from mc_rl.hunt_local_verifier import local_crop
    pools,original = training_pools()
    splits = split_information(original)
    confusions = {}
    for label in (1,2):
        name = NAMES[label]
        pools[name+'_hard'],confusions[name] = sample_mistakes(visual.verifier,pools[name],label)
    cache = prepare(visual,FIT)
    pred = predict(visual.verifier,cache)
    sheet = Image.new('RGB',(8*104,6*128),'#172036')
    draw = ImageDraw.Draw(sheet)
    examples = []
    extra = {k:[] for k in ('cow','pig','sheep')}
    for i,(seed,frame,kind,im,mask) in enumerate(cache['data']):
        if kind!='empty':
            y,x = np.nonzero(mask)
            extra[kind].append(local_crop(im,((x.mean()+.5)/64,(y.mean()+.5)/64)))
            continue
        j = pred['best'][i]
        if j<0:
            continue
        x,y = cache['xy'][j]
        examples.append(dict(seed=seed,frame=frame,candidate=int(j),x=int(x),y=int(y),i=i,
                             score=float(pred['score'][i]),predicted=NAMES[pred['kind'][i]]))
    selected = []
    for n,seed in enumerate(FIT):
        rows = sorted([e for e in examples if e['seed']==seed],key=lambda e:-e['score'])
        assert len(rows)>=16
        selected.extend(rows[:max(24,sum(e['score']>=.17 for e in rows))])
        for j,row in enumerate(rows[:16]):
            x,y = 104*(j%8),128*(n*2+j//8)
            sheet.paste(Image.fromarray(cache['data'][row['i']][3]).resize((104,104),0),(x,y))
            a,b = x+row['x']*104/64,y+row['y']*104/64
            draw.rectangle((max(x,a-6),max(y,b-6),min(x+103,a+6),min(y+103,b+6)),outline='orange',width=2)
            draw.text((x,y+104),f"{seed} #{row['frame']}",fill='white')
            draw.text((x,y+115),f"{row['predicted']} {row['score']:.3f}",fill='white')
    if save_review:
        sheet.save(OUT/'fit_mistakes.png')
        (OUT/'fit_mistakes.json').write_text(json.dumps(selected,indent=2))
    else:
        assert selected==json.loads((OUT/'fit_mistakes.json').read_text())
    pools['mined'] = cache['patches'][[r['candidate'] for r in selected]].numpy()
    for k,values in extra.items():
        pools[k+'_new'] = np.stack(values)
    meta = dict(splits=splits,counts={k:len(v) for k,v in pools.items()},
                fit_false_positives=sum(e['score']>=.17 for e in examples),
                fit_empty=int((pred['truth']==0).sum()),low_confidence_replay=confusions,
                source_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
                hashes={s:hashlib.sha256((OUT/f'world_{s}.npz').read_bytes()).hexdigest()
                        for s in FIT+CAL+FRESH})
    return pools,meta


def batch(pools,rng):
    groups = [('background',14,0),('paired',6,0),('field',2,0),('mined',10,0),
              ('cow',8,1),('cow_hard',4,1),('cow_new',1,1),
              ('pig',8,2),('pig_hard',4,2),('pig_new',1,2),
              ('early',2,3),('small',5,3),('near',2,3),('later',2,3),('sheep_new',1,3)]
    images,labels = [],[]
    for name,n,label in groups:
        images.append(pools[name][rng.integers(len(pools[name]),size=n)])
        labels.extend([label]*n)
    x = np.concatenate(images).astype(np.float32)
    flip = rng.random(len(x))<.5
    x[flip] = x[flip,:,::-1]
    x *= rng.uniform(.85,1.15,(len(x),1,1,1))
    return torch.from_numpy(x.clip(0,255).astype(np.uint8)),torch.tensor(labels)


def loss_for(logits,y):
    from torch.nn import functional as F
    # Require correct class as well as foreground on cow/pig examples.
    mask = (y==1)|(y==2)
    fine = F.cross_entropy(logits[mask,1:],y[mask]-1)
    return F.cross_entropy(logits,y) + .3*fine
