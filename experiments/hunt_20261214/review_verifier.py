"""Decompose frozen scores on natural attempts and separate labeled validation maps."""
import csv
import json
import cv2
import numpy as np
import torch
from decision_review import OUT,frames
from hunt_probe import guard
from field_hard import fixed_model,CHECKPOINT,SHA,field
from compare_resolution import crop,overlaps,LABELS
from native_rgb import proposals,records,REPLAY
from train_native import TEST
from edge_samples import scenes,edge


@torch.inference_mode()
def inspect(net,head,im):
    heat = net.base.scores(torch.from_numpy(im[None]))[0].numpy()
    proposals_found = list(proposals(heat))
    if not proposals_found:
        return dict(x=-1,y=-1,base=0.,verifier=0.,score=0.,kind='none',proposals=0)
    patches = torch.from_numpy(np.stack([crop(im,x,y,1) for x,y,_ in proposals_found]))
    check = net.verifier(patches).sigmoid().reshape(-1).numpy()
    scores = check*np.array([p**net.alpha for _,_,p in proposals_found])
    j = scores.argmax()
    x,y,base = proposals_found[j]
    kind = LABELS[head(patches[j:j+1]).argmax(1).item()]
    return dict(x=x,y=y,base=base,verifier=float(check[j]),score=float(scores[j]),
                kind=kind,proposals=len(check))


def main():
    guard()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    assert field.digest(CHECKPOINT)==SHA
    net,head,cut = fixed_model(CHECKPOINT)
    data=[]
    def add(im,group,seed,truth,mask=None,attempt=0):
        item=inspect(net,head,im)
        x,y=item['x'],item['y']
        localized = group!='labeled' or overlaps(mask,x,y)
        flip=False
        if item['score']>=cut:
            other=inspect(net,head,np.ascontiguousarray(im[:,::-1]))
            flip=other['score']>=cut and abs(128-other['x']-x)<=12 and abs(other['y']-y)<=12
        data.append(dict(group=group,seed=seed,truth=truth,attempt=attempt,
                         localized=localized,mirror=flip,**item))
        return item
    for i,(meta,im,xy) in enumerate(frames(),1):
        label=meta['review']
        group=label if label in ('background','unclear') else 'animal'
        r=add(im,group,meta['seed'],label,attempt=i)
        assert xy==[r['x'],r['y']] and abs(meta['score']-r['score'])<1e-5 and r['kind']==meta['kind']
    for seed in TEST+REPLAY:
        for label,im,mask,_ in records(seed):
            add(im,'empty' if label=='empty' else 'labeled',seed,label,mask)
    for seed in edge.TEST:
        ims,bands=scenes((seed,))
        for im,band in zip(ims,bands):
            add(im,'hard',seed,str(band))
    with (OUT/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    result={}
    for group in ('animal','background','labeled','empty','hard'):
        subset=[r for r in data if r['group']==group]
        passing=[r for r in subset if r['localized'] and r['score']>=cut]
        result[group]=dict(n=len(subset),passing=len(passing),
            medians={k:round(float(np.median([r[k] for r in passing])),4)
                     for k in ('base','verifier','score')},
            verifier90=sum(r['verifier']>=.90 for r in passing),
            mirror=sum(r['mirror'] for r in passing),
            kept={str(t):sum(r['score']>=t for r in passing) for t in (.45,.5,.6,.7,.8,.9)})
        print(group,result[group])
    assert result['labeled']['passing']==390 and result['hard']['passing']==85
    (OUT/'frozen.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
