"""Diagnose a frozen candidate. Threshold curves are development analysis only."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from train_wood_crosshair import CrosshairNet,targets,ROOT

torch.set_num_threads(1)
run=ROOT/'experiments/wood_crosshair_20261210/training_supplemented'
out=ROOT/'diagnostics/wood_crosshair_score_audit_20261210';out.mkdir(exist_ok=False)
checkpoint=torch.load(run/'best.pt',map_location='cpu');model=CrosshairNet();model.load_state_dict(checkpoint['state_dict']);model.eval()
config=checkpoint['config'];report={'selected_epoch':checkpoint['metrics']['epoch'],
    'note':'All threshold curves use reused training/development maps. No threshold selected here may be claimed as independent validation.'}
for split in ('train','development'):
    all_y=[];all_p=[];all_frames=[];indices=[];per_map=[]
    for entry in config[split]:
        folder=Path(entry['source'])/str(entry['seed'])
        rows=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()]
        with np.load(folder/'student.npz') as d:frames=d['pov'].copy()
        y=targets(rows)
        with torch.no_grad():p=torch.cat([model(torch.from_numpy(frames[i:i+128])).sigmoid() for i in range(0,len(y),128)]).numpy()
        all_y.append(y);all_p.append(p);all_frames.extend(frames)
        indices.extend([dict(seed=entry['seed'],row=i,ray=rows[i]['provenance']['ray']) for i in range(len(y))])
        per_map.append(dict(seed=entry['seed'],positive=int(y.sum()),max_positive=float(p[y==1].max()) if y.any() else None,
                            max_negative=float(p[y==0].max()) if (y==0).any() else None))
    y=np.concatenate(all_y);p=np.concatenate(all_p)
    curve=[]
    for threshold in np.arange(.1,.951,.05):
        predicted=p>=threshold;tp=int(((y==1)&predicted).sum());fp=int(((y==0)&predicted).sum())
        curve.append(dict(threshold=round(float(threshold),2),tp=tp,fp=fp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/int(y.sum())))
    auc=float(((p[y==1,None]>p[None,y==0])+.5*(p[y==1,None]==p[None,y==0])).mean())
    report[split]=dict(samples=len(y),positive=int(y.sum()),positive_quantiles=np.quantile(p[y==1],[0,.25,.5,.75,1]).tolist(),
        negative_quantiles=np.quantile(p[y==0],[0,.25,.5,.75,1]).tolist(),auc=auc,curve=curve,per_map=per_map)
    np.savez_compressed(out/(split+'.npz'),labels=y,probabilities=p)
    # Highest-confidence negatives and weakest positives make failure modes reviewable.
    ids=list(np.where(y==0)[0][np.argsort(p[y==0])[-10:][::-1]])+list(np.where(y==1)[0][np.argsort(p[y==1])[:10]])
    canvas=Image.new('RGB',(5*192,4*222),'white');draw=ImageDraw.Draw(canvas)
    for j,i in enumerate(ids):
        x,z=j%5*192,j//5*222;canvas.paste(Image.fromarray(all_frames[i]).resize((192,192)),(x,z))
        draw.text((x+2,z+193),'%d row%d y%d p%.3f'%(indices[i]['seed'],indices[i]['row'],y[i],p[i]),fill='black')
        draw.text((x+2,z+206),str(indices[i]['ray']),fill='black')
    canvas.save(out/(split+'_errors.jpg'))
    print('CROSSHAIR_SCORES',split,'auc',auc,'positive_quantiles',report[split]['positive_quantiles'],flush=True)
    print('CROSSHAIR_CURVE',split,json.dumps(curve),flush=True)
(out/'report.json').write_text(json.dumps(report,indent=2))
