from pathlib import Path
import torch,numpy as np,json,hashlib
p=Path('/home/nxz/mc_hw/experiments/food_tools');r=p/'runs/hunting_detection_03';w=r/'baseline';m=torch.load(w/'mask.pt',map_location='cpu');m['baseline_checkpoint']=str(w/'baseline.pt');torch.save(m,w/'mask.pt');d=torch.load(w/'detector.pt',map_location='cpu');d['baseline_checkpoint']=str(w/'baseline.pt');d['mask_checkpoint']=str(w/'mask.pt');torch.save(d,w/'detector.pt');entries=json.loads((r/'background/audit_frames.json').read_text());report={}
for split,seeds in [('train',[1410,3400]),('validation',[3401])]:
 images=[];origins=[];seen=set();cache={}
 for e in entries:
  if e['seed'] not in seeds:continue
  if e['seed'] not in cache:cache[e['seed']]=np.load(p/f"runs/hunting_natural_01/evaluation/replays/natural_{e['seed']}.npz")['frames']
  image=cache[e['seed']][e['index']];key=hashlib.sha256(image.tobytes()).hexdigest()
  if key in seen:continue
  seen.add(key);images.append(image);origins.append(dict(e,sha256=key))
 np.savez_compressed(r/f'background/{split}.npz',pov=np.stack(images));report[split]=dict(worlds=seeds,unique_frames=len(images),origins=origins)
report.update(label='manually visually audited no visible cow or pig; only animal channel is supervised negative; item channel unknown',validation_is_different_world=True,limited_background_diversity=True);(r/'background/manifest.json').write_text(json.dumps(report,indent=2));print('BACKGROUND_UNIQUE', {k:report[k]['unique_frames'] for k in ['train','validation']})
