"""World-disjoint calibration and holdout; test never selects weights/thresholds."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_curriculum import CurriculumNet

def load(path):
    return [dict(np.load(f)) for f in sorted(Path(path).glob('world_*.npz'))]

def assess(net,episodes,threshold):
    threshold=float(threshold)
    pos=[];neg=[]
    with torch.no_grad():
        for e in episodes:
            hidden=None
            for start in range(0,len(e['pov']),64):
                heat,_,hidden=net(torch.as_tensor(e['pov'][None,start:start+64]),torch.as_tensor(e['scalars'][None,start:start+64]),hidden)
                prob=heat.sigmoid().numpy()[0]
                for j,q in enumerate(prob,start):
                    if e['confirmed'][j]:pos.append(float(q[6:10,6:10].max()))
                    elif e['mask'][j].all():neg.append(float(q.max()))
    tp=int(sum(x>=threshold for x in pos));fp=int(sum(x>=threshold for x in neg))
    return dict(confirmed_positive_frames=len(pos),background_frames=len(neg),positive_recall=tp/max(1,len(pos)),background_false_positive_rate=fp/max(1,len(neg)),sample_precision=tp/max(1,tp+fp),threshold=float(threshold),scope='ray-confirmed views and conservative fully-unmasked backgrounds; not full natural-world detection accuracy')

def gate(m):
    return bool(m['confirmed_positive_frames']>=20 and m['background_frames']>=40 and m['positive_recall']>=.6 and m['background_false_positive_rate']<=.1 and m['sample_precision']>=.85)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--epochs',type=int,default=25);a=ap.parse_args();run=Path(a.run);out=run/'training';out.mkdir(exist_ok=True);torch.set_num_threads(2);torch.manual_seed(20261201);rng=np.random.default_rng(20261201)
    train=load(run/'train');validation=load(run/'validation');test=load(run/'test')
    counts=np.bincount(np.concatenate([e['action'] for e in train]),minlength=8);weights=np.minimum(5.,np.sqrt(counts.sum()/np.maximum(counts,1)));weights/=weights.mean()
    net=CurriculumNet();opt=torch.optim.Adam(net.parameters(),lr=2e-4);history=[];best=None
    windows=[(i,j) for i,e in enumerate(train) for j in range(0,len(e['pov'])-7,4)]
    if not windows:raise RuntimeError('No training windows')
    for epoch in range(a.epochs):
        net.train();losses=[]
        for offset in range(0,len(windows),24):
            if offset==0:order=rng.permutation(len(windows))
            selected=[windows[k] for k in order[offset:offset+24]]
            images=np.stack([train[i]['pov'][j:j+8] for i,j in selected]);scalars=np.stack([train[i]['scalars'][j:j+8] for i,j in selected]);target=np.stack([train[i]['target'][j:j+8] for i,j in selected]);mask=np.stack([train[i]['mask'][j:j+8] for i,j in selected]);actions=np.stack([train[i]['action'][j:j+8] for i,j in selected])
            heat,logits,_=net(torch.as_tensor(images),torch.as_tensor(scalars));label=torch.as_tensor(target);valid=torch.as_tensor(mask);heatloss=(F.binary_cross_entropy_with_logits(heat,label,reduction='none')*(1+24*label))[valid].mean()
            # Translation prevents a spurious center-only detector. BC actions stay on unshifted images.
            dx=int(rng.integers(-3,4));dy=int(rng.integers(-2,3))
            shifted=np.roll(images,(dy*4,dx*4),axis=(2,3));tm=np.roll(target,(dy,dx),axis=(2,3));vm=np.roll(mask,(dy,dx),axis=(2,3))
            if dy>0:vm[:,:,:dy]=False
            elif dy<0:vm[:,:,dy:]=False
            if dx>0:vm[:,:,:,:dx]=False
            elif dx<0:vm[:,:,:,dx:]=False
            shiftedheat,_,_=net(torch.as_tensor(shifted.copy()),torch.as_tensor(scalars));tl=torch.as_tensor(tm.copy());mv=torch.as_tensor(vm.copy());aug=(F.binary_cross_entropy_with_logits(shiftedheat,tl,reduction='none')*(1+24*tl))[mv].mean()
            # Only imitate action windows with a recent ray-confirmed animal, avoiding hidden-target imitation.
            bcvalid=np.stack([np.convolve(train[i]['confirmed'].astype(int),np.ones(17,dtype=int),mode='same')[j:j+8]>0 for i,j in selected])
            bc=F.cross_entropy(logits.reshape(-1,8),torch.as_tensor(actions).long().reshape(-1),weight=torch.as_tensor(weights,dtype=torch.float32),reduction='none').reshape(actions.shape)
            bmask=torch.as_tensor(bcvalid);bcloss=bc[bmask].mean() if bmask.any() else logits.sum()*0
            loss=heatloss+aug+.5*bcloss;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss))
        net.eval();candidates=[assess(net,validation,t) for t in np.arange(.3,.91,.1)];eligible=[m for m in candidates if gate(m)];m=max(eligible or candidates,key=lambda m:(int(gate(m)),m['positive_recall']-2*m['background_false_positive_rate']))
        row=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=m,passed=gate(m));history.append(row);rank=(int(gate(m)),m['positive_recall']-2*m['background_false_positive_rate'])
        if best is None or rank>best:
            best=rank;torch.save(dict(state_dict=net.state_dict(),threshold=m['threshold'],validation=m,epoch=epoch+1,architecture='natural_curriculum_v1',external_pretrained_weights=False),out/'candidate.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2));print('CURRICULUM_TRAIN',row,flush=True)
    checkpoint=torch.load(out/'candidate.pt',map_location='cpu');net.load_state_dict(checkpoint['state_dict']);net.eval();holdout=assess(net,test,checkpoint['threshold']);passed=gate(checkpoint['validation']) and gate(holdout)
    report=dict(passed=passed,selected_epoch=checkpoint['epoch'],validation=checkpoint['validation'],holdout=holdout,class_counts=counts.tolist(),holdout_used_for_selection=False,labels='center ray-confirmed positive, uncertain animal regions ignored',bc_scope='within 8 frames of ray-confirmed animal only',limitation='Small supplied-animal curriculum; not normal-spawn success rate')
    (out/'result.json').write_text(json.dumps(report,indent=2));(out/'gate.txt').write_text('PASS' if passed else 'FAIL');print('GROUNDING_GATE',report,flush=True)
if __name__=='__main__':main()
