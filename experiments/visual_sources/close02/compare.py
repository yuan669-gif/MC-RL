"""Compare identical images and fixed threshold. Course regression is in-sample."""
from pathlib import Path
from collections import Counter
import json, sys, hashlib
import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'aliyun_a10'))
from review import tr, classes, dataset, predict, run, data
task='close01'
examples=list(dataset(task))
meta=json.loads((here/'run01/manifest.json').read_text())
course={r['sha256'] for r in meta['course_rows']}
assert {hashlib.sha256(x.tobytes()).hexdigest() for src,g,x,b in examples if src=='course' and b[0][0] in ('lava','pumpkin')}==course
assert not any(hashlib.sha256(x.tobytes()).hexdigest() in course for src,g,x,b in examples if src!='course')
extra=0
for path in sorted((data/'ray').glob('*/manifest.json')):
    images=np.load(path.parent/'frames.npy',mmap_mode='r')
    for x,m in zip(images,json.loads(path.read_text())):
        regions=[]
        for b in m['targets']:
            l,t,r,v=b['box']
            if b['kind'] in ('lava','pumpkin') and min(r-l,v-t)>=7 and b['density']>=.4:
                regions.append((b['kind'],b['box']))
        if regions:
            examples.append(('ray_proxy',m['capture'],x,regions))
            extra+=1
results={}
for name,path in [('01',run/'results/close01/best.pt'),('02',here/'run01/best_tuned.pt')]:
    model=tr.network(task)
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['classes']==classes[task]
    model.load_state_dict(ck['state_dict'],strict=True)
    stats={}
    for (src,g,x,boxes),out in zip(examples,list(predict(task,model,[e[2] for e in examples]))):
        k=classes[task][int(out[5])] if out[4]>=.35 else '-'
        for target in set(b[0] for b in boxes) or ['empty']:
            hits=[]
            for kind,b in boxes:
                if target!=kind or k!=kind:continue
                l,t,r,d=b
                inter=max(0,min(out[2],r)-max(out[0],l))*max(0,min(out[3],d)-max(out[1],t))
                hits.append(3*inter>=(r-l)*(d-t)+(out[2]-out[0])*(out[3]-out[1]))
            key=src+'_'+target
            v=stats.setdefault(key,dict(n=0,hits=0,top=Counter()))
            v['n']+=1
            v['hits']+=int(any(hits))
            v['top'][k]+=1
    results[name]=dict(epoch=ck['epoch'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),stats=stats)
    print(name,ck['epoch'],results[name]['sha256'],flush=True)
    (here/'run01/comparison.json').write_text(json.dumps(results,indent=2))
