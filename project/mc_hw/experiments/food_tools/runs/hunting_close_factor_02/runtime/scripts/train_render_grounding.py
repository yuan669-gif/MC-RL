"""Stagewise RGB-only detection. Validation selects checkpoints; test never selects."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_render_grounding import RenderGroundingNet
STAGES=['flat','clutter','slope','natural']

def dataset(root,stages,split):
    result=[]
    for stage in stages:
        for f in sorted((root/'data'/stage/split).glob('world_*.npz')):
            e=dict(np.load(f));e['stage']=stage;e['world']=f.stem;result.append(e)
    return result

def arrays(episodes):
    if not episodes:raise RuntimeError('No episodes')
    return {k:np.concatenate([e[k] for e in episodes]) for k in ['pov','mask','boxes','present']}

def compute_scores(net,episodes):
    result=[]
    with torch.no_grad():
        for e in episodes:
            q=[]
            for start in range(0,len(e['pov']),64):q.append(net.scores(torch.as_tensor(e['pov'][start:start+64])).numpy())
            result.append((e,np.concatenate(q)))
    return result

def metrics(scored,threshold):
    tp=fp=positives=negatives=bgfp=0;worlds=[]
    for e,scores in scored:
        local=dict(world=e['world'],stage=e['stage'],positive=0,negative=0,tp=0,background_fp=0)
        for j,q in enumerate(scores):
            y,x=np.unravel_index(q.argmax(),q.shape);active=bool(q[y,x]>=float(threshold));truth=bool(e['present'][j]);positives+=int(truth);negatives+=int(not truth);local['positive' if truth else 'negative']+=1
            matched=False
            if truth:
                x1,y1,x2,y2=e['boxes'][j];px=(x+.5)*2;py=(y+.5)*2;matched=bool(x1-1<=px<=x2+1 and y1-1<=py<=y2+1)
            tp+=int(active and truth and matched);fp+=int(active and not (truth and matched));bgfp+=int(active and not truth);local['tp']+=int(active and truth and matched);local['background_fp']+=int(active and not truth)
        worlds.append(local)
    return dict(threshold=float(threshold),positive_samples=int(positives),negative_samples=int(negatives),true_positive=int(tp),false_positive=int(fp),recall=float(tp/max(1,positives)),precision=float(tp/max(1,tp+fp)),background_false_positive_rate=float(bgfp/max(1,negatives)),worlds=worlds)

def passed(m):return bool(m['positive_samples']>=20 and m['negative_samples']>=20 and m['recall']>=.7 and m['precision']>=.9 and m['background_false_positive_rate']<=.1)

def stage_metrics(scored,threshold):return {s:metrics([(e,q) for e,q in scored if e['stage']==s],threshold) for s in STAGES if any(e['stage']==s for e,q in scored)}

def rank(m,perstage):
    ok=passed(m) and all(passed(v) for v in perstage.values())
    worst=min(v['recall']-2*v['background_false_positive_rate'] for v in perstage.values())
    return (int(ok),worst,m['recall']-2*m['background_false_positive_rate'])

def loss_value(heat,presence,target,present):
    target=F.max_pool2d(target[:,None].float(),2)[:,0];bce=F.binary_cross_entropy_with_logits(heat,target,reduction='none');positive=target>.5;negative=~positive
    pos=bce[positive].mean() if positive.any() else heat.sum()*0
    neg=bce[negative];hard=neg.topk(max(1,len(neg)//10)).values.mean()
    return pos+.5*neg.mean()+.5*hard+F.binary_cross_entropy_with_logits(presence,present.float())

def train_stage(run,stage,epochs):
    index=STAGES.index(stage);stages=STAGES[:index+1];out=run/'training'/stage;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(20261202+index);rng=np.random.default_rng(20261202+index)
    train_episodes=dataset(run,stages,'train')
    if not any(e['stage']==stage for e in train_episodes):raise RuntimeError('No training images in current curriculum stage')
    train=arrays(train_episodes);validation=dataset(run,stages,'validation');test=dataset(run,stages,'test');net=RenderGroundingNet()
    if index:
        parent=torch.load(run/'training'/STAGES[index-1]/'candidate.pt',map_location='cpu');net.load_state_dict(parent['state_dict'])
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4 if index==0 else 1e-4,weight_decay=1e-4);positive=np.flatnonzero(train['present']);negative=np.flatnonzero(~train['present'])
    if len(positive)<20 or len(negative)<20:raise RuntimeError('Insufficient paired training positives/negatives; inspect collector report')
    history=[];best=None
    for epoch in range(epochs):
        net.train();losses=[]
        for step in range(max(8,math.ceil(len(train['pov'])/48))):
            ids=np.r_[rng.choice(positive,24),rng.choice(negative,24)];images=train['pov'][ids].copy();target=train['mask'][ids].copy()
            if rng.random()<.5:images=images[:,:,::-1].copy();target=target[:,:,::-1].copy()
            images=np.clip(images.astype(np.float32)*rng.uniform(.85,1.15),0,255).astype(np.uint8)
            heat,presence,energy=net(torch.as_tensor(images));loss=loss_value(heat,presence,torch.as_tensor(target),torch.as_tensor(train['present'][ids]));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss))
        net.eval();scored=compute_scores(net,validation);choices=[]
        for threshold in np.arange(.1,.96,.05):
            m=metrics(scored,threshold);perstage=stage_metrics(scored,threshold);choices.append((rank(m,perstage),m,perstage))
        score,m,perstage=max(choices,key=lambda x:x[0]);row=dict(stage=stage,epoch=epoch+1,loss=float(np.mean(losses)),passed=bool(score[0]),validation=m,per_stage_validation=perstage);history.append(row)
        if best is None or score>best:
            best=score;torch.save(dict(state_dict=net.state_dict(),architecture='paired_render_grounding_v1',threshold=m['threshold'],epoch=epoch+1,stage=stage,validation=m,per_stage_validation=perstage),out/'candidate.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2));print('RENDER_GROUNDING_TRAIN',stage,epoch+1,'loss',row['loss'],'recall',m['recall'],'precision',m['precision'],'bgfp',m['background_false_positive_rate'],'gate',bool(score[0]),flush=True)
    c=torch.load(out/'candidate.pt',map_location='cpu');net.load_state_dict(c['state_dict']);net.eval();scored=compute_scores(net,test);test_result=metrics(scored,c['threshold']);perstage=stage_metrics(scored,c['threshold']);coverage=bool({e['stage'] for e in validation}==set(stages) and {e['stage'] for e in test}==set(stages))
    passed_all=coverage and passed(c['validation']) and all(passed(v) for v in c['per_stage_validation'].values()) and passed(test_result) and all(passed(v) for v in perstage.values())
    report=dict(stage=stage,stage_coverage_complete=coverage,passed=passed_all,selected_epoch=c['epoch'],threshold=c['threshold'],validation=c['validation'],validation_by_stage=c['per_stage_validation'],test=test_result,test_by_stage=perstage,train_metrics=metrics(compute_scores(net,dataset(run,stages,'train')),c['threshold']),zero_feature_confidence=0.,test_used_for_selection=False,not_hunting_success_rate=True,limitations=['Static NoAI supplied animals; moving animals and full hunting untested','Rendered foreground masks may include shadows; automatic quality filtering is not full manual annotation','Only nearby-entity observer range is checked for negatives in natural terrain'])
    (out/'result.json').write_text(json.dumps(report,indent=2));print('RENDER_STAGE_RESULT',stage,'passed',passed_all,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--stage',choices=STAGES);ap.add_argument('--epochs',type=int,default=25);ap.add_argument('--finish',action='store_true');a=ap.parse_args();run=Path(a.run)
    if a.finish:
        reports={s:json.loads((run/'training'/s/'result.json').read_text()) for s in STAGES};(run/'summary.json').write_text(json.dumps(reports,indent=2));(run/'status.txt').write_text('COMPLETE_RENDER_CURRICULUM' if reports['natural']['passed'] else 'COMPLETE_NEEDS_GROUNDING_IMPROVEMENT');return
    train_stage(run,a.stage,a.epochs)
if __name__=='__main__':main()
