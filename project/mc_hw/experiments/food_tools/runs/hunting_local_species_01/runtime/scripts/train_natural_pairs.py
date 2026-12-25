"""Natural-heavy paired RGB training. Frozen slope initialization; validation-only selection."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_render_grounding import RenderGroundingNet
from train_render_grounding import compute_scores,metrics,passed,stage_metrics,loss_value,STAGES

def read_episodes(folder,stage):
    rows=[]
    for file in sorted(Path(folder).glob('world_*.npz')):
        e=dict(np.load(file));e.update(stage=stage,world=file.stem,path=str(file));rows.append(e)
    return rows

def episodes(run,split,fresh=False):
    manifest=json.loads((run/'experiment.json').read_text());base=Path(manifest['base_run']);result=[]
    for stage in STAGES:
        if stage=='natural' and fresh:continue
        result+=read_episodes(base/'data'/stage/split,stage)
    result+=read_episodes(run/'additional'/('fresh_test' if fresh else split),'natural')
    worlds=[e['world'] for e in result]
    if len(worlds)!=len(set(worlds)):raise ValueError('Duplicate world identity in dataset')
    return result

def paired_data(data):
    positives=[];backgrounds=[];masks=[];domains=[];worlds=[]
    for e in data:
        path=Path(e['path']);seed=path.stem.split('_')[-1];metadata=json.loads((path.parent/f'metadata_{seed}.json').read_text())
        if len(metadata)!=len(e['pov']):raise ValueError('Frame metadata length mismatch')
        empty={int(r['pose']):j for j,r in enumerate(metadata) if r['kind']=='empty'}
        for j,r in enumerate(metadata):
            if not e['present'][j]:continue
            if int(r['pose']) not in empty:raise ValueError('Positive has no same-pose background')
            k=empty[int(r['pose'])]
            if e['present'][k] or e['mask'][k].any() or not e['mask'][j].any():raise ValueError('Invalid foreground/background labels')
            positives.append(e['pov'][j]);backgrounds.append(e['pov'][k]);masks.append(e['mask'][j]);domains.append(e['stage']);worlds.append(e['world'])
    if not positives:raise ValueError('No paired samples')
    return dict(positive=np.stack(positives),background=np.stack(backgrounds),mask=np.stack(masks),domain=np.array(domains),world=np.array(worlds))

def pair_loss(positive_heat,negative_heat,positive_presence,negative_presence,masks):
    foreground=F.max_pool2d(masks[:,None].float(),2)[:,0]>.5
    if not foreground.any():raise ValueError('Empty foreground in paired loss')
    margin=F.softplus(1.-(positive_heat-negative_heat))[foreground].mean()
    absent=F.binary_cross_entropy_with_logits(negative_heat,torch.zeros_like(negative_heat),reduction='none')[foreground].mean()
    presence=F.softplus(.5-(positive_presence-negative_presence)).mean()
    return margin+.5*absent+.25*presence

def selection_rank(overall,bystage):
    natural=bystage.get('natural',{});r=float(natural.get('recall',0));p=float(natural.get('precision',0));f1=2*p*r/max(1e-8,p+r)
    complete=set(bystage)==set(STAGES)
    full=complete and passed(overall) and all(passed(v) for v in bystage.values())
    recall_floor=complete and r>=.5 and all(bystage[s]['recall']>=.6 for s in STAGES if s!='natural')
    detected=int(natural.get('true_positive',0)>0)
    # A nonzero detection ranks ahead of total abstention; precision/FPR gates remain unchanged.
    return (int(full),detected,int(recall_floor),float(f1),-float(natural.get('background_false_positive_rate',1)),float(overall['recall']))

def choose(net,validation):
    scored=compute_scores(net,validation);choices=[]
    for threshold in np.arange(.05,.96,.05):
        m=metrics(scored,threshold);by=stage_metrics(scored,threshold);choices.append((selection_rank(m,by),m,by))
    return max(choices,key=lambda x:x[0])

def sample_pairs(pairs,rng):
    ids=[]
    for natural,n in [(True,16),(False,8)]:
        mask=(pairs['domain']=='natural') if natural else (pairs['domain']!='natural')
        world_ids=np.unique(pairs['world'][mask])
        if not len(world_ids):raise ValueError('Missing natural/replay world pool')
        for world in rng.choice(world_ids,n):ids.append(int(rng.choice(np.flatnonzero(mask&(pairs['world']==world)))))
    return np.array(ids)

def train(run,epochs):
    out=run/'training';out.mkdir(exist_ok=True);manifest=json.loads((run/'experiment.json').read_text());torch.set_num_threads(2);torch.manual_seed(20261203);rng=np.random.default_rng(20261203);train=episodes(run,'train');validation=episodes(run,'validation');pairs=paired_data(train)
    # Select difficult background frames from TRAINING worlds only, never validation/test.
    negative=np.concatenate([e['pov'][~e['present']] for e in train if e['stage']=='natural']);net=RenderGroundingNet();parent=torch.load(manifest['initial_checkpoint'],map_location='cpu');net.load_state_dict(parent['state_dict']);opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4)
    base_score,base_metrics,base_by=choose(net.eval(),validation);(out/'slope_baseline_validation.json').write_text(json.dumps(dict(threshold=base_metrics['threshold'],validation=base_metrics,by_stage=base_by),indent=2))
    summary=dict(pairs=len(pairs['positive']),pairs_by_stage={s:int((pairs['domain']==s).sum()) for s in STAGES},pair_worlds=len(np.unique(pairs['world'])),natural_pair_count_per_batch=16,replay_pair_count_per_batch=8,additional_natural_backgrounds_per_batch=8,natural_image_fraction=40/56,world_balanced_sampling=True)
    (out/'data_summary.json').write_text(json.dumps(summary,indent=2));best=None;history=[]
    for epoch in range(epochs):
        net.eval();hard_scores=[]
        with torch.no_grad():
            for start in range(0,len(negative),64):hard_scores.extend(net.scores(torch.as_tensor(negative[start:start+64])).flatten(1).max(1).values.tolist())
        hard_pool=np.argsort(hard_scores)[-max(16,len(negative)//4):];net.train();losses=[];pair_losses=[]
        for step in range(max(12,math.ceil(len(pairs['positive'])/24))):
            ids=sample_pairs(pairs,rng);positive=pairs['positive'][ids].copy();background=pairs['background'][ids].copy();mask=pairs['mask'][ids].copy();bgids=np.r_[rng.choice(hard_pool,4),rng.integers(0,len(negative),4)];extra=negative[bgids].copy()
            if rng.random()<.5:positive=positive[:,:,::-1].copy();background=background[:,:,::-1].copy();mask=mask[:,:,::-1].copy();extra=extra[:,:,::-1].copy()
            # Identical photometric transforms preserve each foreground/background pair.
            factor=rng.uniform(.85,1.15);images=np.concatenate([positive,background,extra]);images=np.clip(images.astype(np.float32)*factor,0,255).astype(np.uint8);target=np.concatenate([mask,np.zeros_like(mask),np.zeros((8,64,64),np.uint8)]);truth=np.r_[np.ones(24),np.zeros(32)].astype(np.float32)
            heat,presence,energy=net(torch.as_tensor(images));ordinary=loss_value(heat,presence,torch.as_tensor(target),torch.as_tensor(truth));paired=pair_loss(heat[:24],heat[24:48],presence[:24],presence[24:48],torch.as_tensor(mask));loss=ordinary+paired;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss));pair_losses.append(float(paired))
        net.eval();score,m,by=choose(net,validation);row=dict(epoch=epoch+1,loss=float(np.mean(losses)),pair_loss=float(np.mean(pair_losses)),passed=bool(score[0]),validation=m,by_stage=by);history.append(row)
        if best is None or score>best:
            best=score;torch.save(dict(state_dict=net.state_dict(),architecture='natural_paired_contrast_v1',epoch=epoch+1,threshold=m['threshold'],validation=m,by_stage=by,initial_checkpoint=manifest['initial_checkpoint']),out/'candidate.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2));nat=by['natural'];print('NATURAL_PAIR_TRAIN',epoch+1,'loss',row['loss'],'pair',row['pair_loss'],'natural_recall',nat['recall'],'precision',nat['precision'],'bgfp',nat['background_false_positive_rate'],'threshold',m['threshold'],'passed',bool(score[0]),flush=True)
    c=torch.load(out/'candidate.pt',map_location='cpu');(out/'selection.json').write_text(json.dumps(dict(epoch=c['epoch'],threshold=c['threshold'],validation=c['validation'],by_stage=c['by_stage'],test_used_for_selection=False),indent=2))

def evaluate(run):
    torch.set_num_threads(2);out=run/'training';manifest=json.loads((run/'experiment.json').read_text());data=episodes(run,'test',fresh=True);validation=episodes(run,'validation');models={};chosen=None
    for name,path in [('candidate',out/'candidate.pt'),('slope_baseline',Path(manifest['initial_checkpoint'])),('previous_natural',Path(manifest['previous_natural_checkpoint']))]:
        c=torch.load(path,map_location='cpu');net=RenderGroundingNet().eval();net.load_state_dict(c['state_dict'])
        if name=='candidate':threshold=c['threshold']
        else:_,calibrated,_=choose(net,validation);threshold=calibrated['threshold']
        scored=compute_scores(net,data);by=stage_metrics(scored,threshold);m=metrics(scored,threshold);natural_worlds=sum(e['stage']=='natural' for e in data);gate=natural_worlds>=2 and set(by)==set(STAGES) and passed(m) and all(passed(v) for v in by.values())
        models[name]=dict(threshold=threshold,original_checkpoint_threshold=float(c['threshold']),all_metrics=m,by_stage=by,gate_passed=bool(gate),fresh_natural_worlds=natural_worlds,threshold_selection='validation only; same new rule for all compared models')
        if name=='candidate':chosen=models[name]
    report=dict(models=models,passed=chosen['gate_passed'],test_used_for_selection=False,retention_test_reused_from_previous_run=True,natural_test_newly_collected_after_checkpoint_selection=True,not_hunting_success_rate=True,adopted=False,limitations=['Static supplied NoAI animals; moving-target approach and hunting remain untested','Paired render masks may include animal shadows and partially visible targets','Additional unsafe worlds may be skipped; at least two effective fresh natural test worlds required'])
    (run/'result.json').write_text(json.dumps(report,indent=2));(run/'status.txt').write_text('COMPLETE_NATURAL_PAIR_PILOT' if report['passed'] else 'COMPLETE_NEEDS_GROUNDING_IMPROVEMENT');print('NATURAL_PAIR_RESULT',json.dumps(report),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--epochs',type=int,default=25);ap.add_argument('--evaluate',action='store_true');a=ap.parse_args();run=Path(a.run)
    if a.evaluate:evaluate(run)
    else:train(run,a.epochs)
if __name__=='__main__':main()
