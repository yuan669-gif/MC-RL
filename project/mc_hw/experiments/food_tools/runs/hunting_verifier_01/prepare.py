from pathlib import Path
import sys,json,hashlib,numpy as np,torch
p=Path('/home/nxz/mc_hw/experiments/food_tools');r=p/'runs/hunting_verifier_01';sys.path.insert(0,str(r/'runtime'));from mc_rl.hunt_detection import HuntDetector
w=r/'baseline';m=torch.load(w/'mask.pt',map_location='cpu');m['baseline_checkpoint']=str(w/'baseline.pt');torch.save(m,w/'mask.pt');base=torch.load(w/'detector.pt',map_location='cpu');base.update(baseline_checkpoint=str(w/'baseline.pt'),mask_checkpoint=str(w/'mask.pt'),controller_version=3);torch.save(base,w/'detector.pt');net=HuntDetector().eval();net.load_state_dict(base['state_dict']);torch.set_num_threads(1);candidates=json.loads((r/'data/audit/candidates.json').read_text());selected_train=[1,2,3,4,5,6,8,9,10,11,12,16,17,18];selected_val=[21,22,23,24,26,29,31];manifest={};world_sets={}
for split,selected in [('train',selected_train),('validation',selected_val)]:
 images=[];centers=[];labels=[];domains=[];origins=[]
 def add(image,center,label,domain,origin):images.append(image.copy());centers.append(center);labels.append(label);domains.append(domain);origins.append(origin)
 for index in selected:
  row=candidates[index];folder='natural_train' if split=='train' else 'natural_validation';e=np.load(p/f"runs/hunting_detection_04/{folder}/natural_{row['seed']}.npz");add(e['pov'][row['frame']],row['center'],1,'natural',dict(world=row['seed'],frame=row['frame'],source='visually audited natural animal region',audit_index=index))
 for file in sorted((p/'runs/hunting_reference_01'/split).glob('reference_*.npz')):
  e=np.load(file);seed=int(file.stem.split('_')[-1]);add(e['goal'],[.5,.5],1,'flat',dict(world=seed,source='visually audited goal image; teacher ray-confirmed attack'))
 bgroot=p/'runs/hunting_detection_03/background';bg=np.load(bgroot/f'{split}.npz')['pov'];info=json.loads((bgroot/'manifest.json').read_text())[split]['origins']
 for j,image in enumerate(bg):
  with torch.no_grad():heat=net(torch.as_tensor(image[None])).sigmoid()[0,0].numpy().copy()
  for k in range(3):
   y,x=np.unravel_index(heat.argmax(),heat.shape);add(image,[(x+.5)/16,(y+.5)/16],0,'background',dict(world=info[j]['seed'],frame=info[j]['index'],source='visually audited background-only frame; hard detector proposal',rank=k));heat[max(0,y-2):y+3,max(0,x-2):x+3]=-1
 world_sets[split]=set(o['world'] for o in origins);np.savez_compressed(r/f'data/{split}.npz',pov=np.stack(images),center=np.array(centers,np.float32),label=np.array(labels,np.int64),domain=np.array(domains));manifest[split]=dict(samples=len(labels),positive=int(sum(labels)),negative=int(len(labels)-sum(labels)),natural_positive=int(sum(d=='natural' for d in domains)),worlds=sorted(world_sets[split]),origins=origins)
assert not world_sets['train']&world_sets['validation'];manifest.update(world_disjoint=True,manually_curated=True,pilot_dataset=True,small_sample_limitation=True);(r/'data/manifest.json').write_text(json.dumps(manifest,indent=2));print('DATA', {k:{kk:v for kk,v in manifest[k].items() if kk not in ['origins','worlds']} for k in ['train','validation']})
