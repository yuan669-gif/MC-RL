import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_detection import HuntDetector

def load(spatial,reference):
 frames=[];centers=[];known=[]
 for f in sorted(Path(spatial).glob('spatial_*.npz')):
  e=dict(np.load(f))
  for j,image in enumerate(e['pov']):
   if e['present'][j]<0:continue
   rows=[[],[]]
   if e['present'][j]==1:rows[int(e['kind'][j])].append(e['center'][j].tolist())
   frames.append(image);centers.append(rows);known.append([True,True])
 for f in sorted(Path(reference).glob('reference_*.npz')):
  e=dict(np.load(f))
  for j,image in enumerate(e['pov']):
   targets=[]
   if e['visible'][j]==1:targets.append(e['center'][j].tolist())
   if e['alt_visible'][j]==1:targets.append(e['alt_center'][j].tolist())
   frames.append(image);centers.append([targets,[]]);known.append([bool(e['visible'][j]>=0 and e['alt_visible'][j]>=0),False])
 known=np.array(known);return dict(pov=np.stack(frames),centers=centers,known=known,pixel_known=np.broadcast_to(known[:,:,None,None],(len(known),2,16,16)).copy())

def append_natural(data,path):
 if not path:return data
 frames=[];centers=[];known=[];pixel_masks=[]
 for f in sorted(Path(path).glob('natural_*.npz')):
  e=dict(np.load(f))
  for j,image in enumerate(e['pov']):
   if not e['known'][j].any():continue
   frames.append(image);centers.append([e['centers'][j,k][e['center_valid'][j,k]].tolist() for k in range(2)]);known.append(e['known'][j]);pixel_masks.append(e['pixel_known'][j] if 'pixel_known' in e else np.broadcast_to(e['known'][j,:,None,None],(2,16,16)))
 if frames:
  data=dict(pov=np.concatenate((data['pov'],np.stack(frames))),centers=data['centers']+centers,known=np.concatenate((data['known'],np.stack(known))),pixel_known=np.concatenate((data['pixel_known'],np.stack(pixel_masks))))
 return data

def make_targets(centers):
 grid=np.array([[(x+.5)/16,(y+.5)/16] for y in range(16) for x in range(16)])
 maps=[]
 for frame in centers:
  channels=[]
  for points in frame:
   value=np.zeros(256)
   for center in points:value=np.maximum(value,np.exp(-np.sum((grid-center)**2,axis=1)/(2*.045**2)))
   channels.append(value.reshape(16,16))
  maps.append(channels)
 return np.array(maps,dtype=np.float32)

def measure(prob,data,channel,threshold):
 tp=fp=positive=0
 for j,p in enumerate(prob[:,channel]):
  if not data['known'][j,channel]:continue
  points=data['centers'][j][channel];positive+=bool(points)
  if 'pixel_known' in data:p=np.where(data['pixel_known'][j,channel],p,-1.)
  y,x=np.unravel_index(p.argmax(),p.shape)
  if p[y,x]>=threshold:
   matched=bool(points) and min(np.linalg.norm(np.array([(x+.5)/16,(y+.5)/16])-q) for q in points)<=.1;tp+=matched;fp+=not matched
 return dict(precision=float(tp/max(1,tp+fp)),recall=float(tp/max(1,positive)),detections=int(tp+fp),positive_frames=int(positive),threshold=float(threshold))

def background_probability(net,path):
 if not path:return None
 data=np.load(path);images=data['pov'];probs=[]
 with torch.no_grad():
  for start in range(0,len(images),128):probs.extend(net(torch.as_tensor(images[start:start+128])).sigmoid()[:,0].flatten(1).max(-1).values.tolist())
 return np.asarray(probs)

def main():
 ap=argparse.ArgumentParser()
 for key in ['spatial-train','spatial-validation','reference-train','reference-validation','baseline','mask-checkpoint','out']:ap.add_argument('--'+key,required=True)
 ap.add_argument('--natural-train');ap.add_argument('--natural-validation');ap.add_argument('--background-train');ap.add_argument('--background-validation');ap.add_argument('--controller-version',type=int,default=1);ap.add_argument('--epochs',type=int,default=50);ap.add_argument('--init');ap.add_argument('--lr',type=float,default=3e-4);ap.add_argument('--epoch-offset',type=int,default=0);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(427);rng=np.random.default_rng(427);train=load(a.spatial_train,a.reference_train);val=load(a.spatial_validation,a.reference_validation);natural_start=len(val['pov']);train=append_natural(train,a.natural_train);val=append_natural(val,a.natural_validation);targets=make_targets(train['centers']);net=HuntDetector();parent=torch.load(a.init,map_location='cpu') if a.init else None
 if parent is not None:net.load_state_dict(parent['state_dict'])
 if a.background_validation and parent is not None:
  net.eval();bg_before=background_probability(net,a.background_validation);(out/'background_before.json').write_text(json.dumps(dict(frames=len(bg_before),threshold=parent['threshold'][0],false_positive_frames=int(np.sum(bg_before>=parent['threshold'][0])),false_positive_rate=float(np.mean(bg_before>=parent['threshold'][0]))),indent=2))
 opt=torch.optim.Adam(net.parameters(),lr=a.lr);best=None;history=[];background=np.load(a.background_train)['pov'] if a.background_train else None
 (out/'data_summary.json').write_text(json.dumps(dict(train_frames=len(train['pov']),validation_frames=len(val['pov']),weak_projection_labels=True,validation_by_episode=True,initial_checkpoint=a.init,learning_rate=a.lr,additional_epochs=a.epochs,epoch_offset=a.epoch_offset,background_train=a.background_train,background_validation=a.background_validation,background_unique_train_frames=len(background) if background is not None else 0),indent=2))
 for epoch in range(a.epochs):
  net.train();ids=rng.permutation(len(train['pov']))
  for start in range(0,len(ids),64):
   ix=ids[start:start+64];image=train['pov'][ix].copy();target=targets[ix].copy();pixel_mask=train['pixel_known'][ix].copy()
   if rng.random()<.5:image=image[:,:,::-1].copy();target=target[:,:,:,::-1].copy();pixel_mask=pixel_mask[:,:,:,::-1].copy()
   logits=net(torch.as_tensor(image));label=torch.as_tensor(target);valid=torch.as_tensor(pixel_mask)&torch.as_tensor(train['known'][ix])[:,:,None,None];weight=1+24*label;loss=(F.binary_cross_entropy_with_logits(logits,label,reduction='none')*weight)[valid].mean()
   if background is not None:
    hard=background[rng.integers(0,len(background),16)].copy()
    if rng.random()<.5:hard=hard[:,:,::-1].copy()
    negative=net(torch.as_tensor(hard))[:,0];loss+=.3*F.binary_cross_entropy_with_logits(negative,torch.zeros_like(negative))
   opt.zero_grad();loss.backward();opt.step()
  net.eval();prob=[]
  with torch.no_grad():
   for start in range(0,len(val['pov']),128):prob.append(net(torch.as_tensor(val['pov'][start:start+128])).sigmoid().numpy())
  prob=np.concatenate(prob);metrics=[];bg_prob=background_probability(net,a.background_validation)
  for channel in range(2):
   candidates=[measure(prob,val,channel,float(t)) for t in np.arange(.25,.91,.05)];
   if channel==0 and a.natural_validation:
    subset=dict(known=val['known'][natural_start:],centers=val['centers'][natural_start:],pixel_known=val['pixel_known'][natural_start:])
    for metric in candidates:metric['natural']=measure(prob[natural_start:],subset,0,metric['threshold'])
   if channel==0 and bg_prob is not None:
    for metric in candidates:metric['background_false_positive_rate']=float(np.mean(bg_prob>=metric['threshold']))
   qualified=[m for m in candidates if m.get('background_false_positive_rate',0)<=.1 and m.get('natural',{}).get('precision',1)>=.75 and m.get('natural',{}).get('recall',1)>=.4 and m['precision']>=(.85 if channel==0 else .8) and m['recall']>=((.75 if bg_prob is not None else .4) if channel==0 else .3)];metric=max(qualified,key=lambda m:m['recall']) if qualified else max(candidates,key=lambda m:2*m['precision']*m['recall']/max(1e-6,m['precision']+m['recall']));metrics.append(metric)
  animal,item=metrics;passed=animal.get('natural',{}).get('precision',1)>=.75 and animal.get('natural',{}).get('recall',1)>=.4 and animal.get('background_false_positive_rate',0)<=.1 and animal['precision']>=.85 and animal['recall']>=(.75 if bg_prob is not None else .4) and item['precision']>=.8 and item['recall']>=.3;row=dict(epoch=a.epoch_offset+epoch+1,continuation_epoch=epoch+1,passed=bool(passed),animal=animal,item=item);history.append(row);print('DETECTOR_TRAIN',row,flush=True);rank=(int(passed),min(animal['precision'],item['precision']),animal['recall']+item['recall'])
  if best is None or rank>best:
   best=rank;(out/'result.json').write_text(json.dumps(row,indent=2));payload=dict(state_dict=net.state_dict(),baseline_checkpoint=a.baseline,mask_checkpoint=a.mask_checkpoint,controller_version=a.controller_version,parent_checkpoint=a.init,learning_rate=a.lr,threshold=[m['threshold'] for m in metrics],validation=row,method='RGB detector + per-call optical flow + RGB/mask BC guarded control');torch.save(payload,out/'candidate.pt')
   if passed:torch.save(payload,out/'model.pt')
  (out/'history.json').write_text(json.dumps(history,indent=2))
 torch.save(dict(state_dict=net.state_dict(),baseline_checkpoint=a.baseline,mask_checkpoint=a.mask_checkpoint,controller_version=a.controller_version,threshold=[m['threshold'] for m in metrics],validation=history[-1]),out/'last.pt')
 (out/'gate.txt').write_text('PASS' if json.loads((out/'result.json').read_text())['passed'] else 'FAIL')
if __name__=='__main__':main()
