"""Train-only local hard-negative mining around frozen detector proposals."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_render_grounding import RenderGroundingNet
from mc_rl.hunt_local_verifier import LocalVerifier,LocalGroundingScorer,local_crop,proposals,load_local_checkpoint
from train_natural_pairs import episodes as old_episodes,read_episodes,choose
from train_render_grounding import compute_scores,metrics,stage_metrics,passed,STAGES

def episodes(run,split,fresh=False):
    manifest=json.loads((run/'experiment.json').read_text());parent=Path(manifest['parent_run']);rows=old_episodes(parent,split,fresh=False)
    if fresh:rows=[e for e in rows if e['stage']!='natural']
    rows+=read_episodes(run/'additional'/('fresh_test' if fresh else split),'natural')
    if len({e['world'] for e in rows})!=len(rows):raise ValueError('Duplicate world identity')
    forbidden=set(manifest.get('excluded_previous_test_worlds',[]))
    if any(int(e['world'].split('_')[-1]) in forbidden for e in rows):raise ValueError('Previous natural test world leaked into new experiment')
    return rows

def patch_label(mask,box,center):
    x,y=[int(round(v*64)) for v in center];x1,y1,x2,y2=box
    if x1<=x<=x2 and y1<=y<=y2:return 1
    # Never turn a crop containing a partly visible animal into a negative.
    if mask[max(0,y-10):min(64,y+10),max(0,x-10):min(64,x+10)].any():return -1
    return 0

def mine(run,base,training):
    rng=np.random.default_rng(20261204);crops=[];labels=[];domains=[];worlds=[];sources=[]
    def add(image,center,label,episode,source):
        crops.append(local_crop(image,center));labels.append(label);domains.append(episode['stage']);worlds.append(episode['world']);sources.append(source)
    for e in training:
        path=Path(e['path']);metadata=json.loads((path.parent/f"metadata_{path.stem.split('_')[-1]}.json").read_text());empty={r['pose']:j for j,r in enumerate(metadata) if r['kind']=='empty'}
        with torch.no_grad():heat=base.scores(torch.as_tensor(e['pov'])).numpy()
        for j,image in enumerate(e['pov']):
            if e['present'][j]:
                ys,xs=np.nonzero(e['mask'][j]);centers=[((float(xs.mean())+.5)/64,(float(ys.mean())+.5)/64)]
                k=int(rng.integers(len(xs)));centers.append(((float(xs[k])+.5)/64,(float(ys[k])+.5)/64))
                bg=empty[metadata[j]['pose']]
                if e['present'][bg]:raise ValueError('Pair background label is positive')
                for center in centers:add(image,center,1,e,'actual_foreground');add(e['pov'][bg],center,0,e,'same_view_background')
            for proposal in proposals(heat[j]):
                label=patch_label(e['mask'][j],e['boxes'][j],proposal['center']) if e['present'][j] else 0
                if label>=0:add(image,proposal['center'],label,e,'frozen_proposal')
        print('LOCAL_MINE',e['stage'],e['world'],'total_patches',len(labels),flush=True)
    data=dict(crop=np.stack(crops),label=np.array(labels,np.float32),domain=np.array(domains),world=np.array(worlds),source=np.array(sources));out=run/'training';out.mkdir(exist_ok=True);np.savez_compressed(out/'patches.npz',**data)
    summary=dict(patches=len(labels),positive=int(np.sum(data['label']==1)),negative=int(np.sum(data['label']==0)),worlds=len(set(worlds)),training_worlds_only=True,ambiguous_crops_containing_animals_ignored=True,by_stage={s:dict(positive=int(np.sum((data['domain']==s)&(data['label']==1))),negative=int(np.sum((data['domain']==s)&(data['label']==0)))) for s in STAGES});(out/'data_summary.json').write_text(json.dumps(summary,indent=2))
    from PIL import Image,ImageDraw
    selected=[]
    for label in [1,0]:
        ids=np.flatnonzero((data['label']==label)&(data['domain']=='natural'));selected.extend(ids[np.linspace(0,len(ids)-1,min(24,len(ids))).astype(int)].tolist())
    sheet=Image.new('RGB',(6*192,math.ceil(len(selected)/6)*120))
    for j,k in enumerate(selected):
        ox=j%6*192;oy=j//6*120;sheet.paste(Image.fromarray(data['crop'][k,:,:,:3]).resize((96,96),Image.NEAREST),(ox,oy));sheet.paste(Image.fromarray(data['crop'][k,:,:,3:]).resize((96,96),Image.NEAREST),(ox+96,oy));ImageDraw.Draw(sheet).text((ox,oy+98),f"{data['world'][k]} animal={int(data['label'][k])}",fill='white')
    sheet.save(out/'patch_review.png');return data

def balanced_ids(data,rng,hard):
    ids=[]
    for natural,count in [(True,24),(False,8)]:
        domain=(data['domain']=='natural') if natural else (data['domain']!='natural')
        for positive in (True,False):
            eligible=np.flatnonzero(domain&(data['label']==int(positive)))
            if not len(eligible):raise ValueError('Missing positive/negative domain pool')
            worlds=np.unique(data['world'][eligible])
            for world in rng.choice(worlds,count):
                candidates=eligible[data['world'][eligible]==world]
                if not positive and rng.random()<.5:
                    candidates=candidates[np.argsort(hard[candidates])[-max(1,len(candidates)//4):]]
                ids.append(int(rng.choice(candidates)))
    return np.array(ids)

def train(run,epochs):
    torch.set_num_threads(2);torch.manual_seed(20261204);rng=np.random.default_rng(20261204);manifest=json.loads((run/'experiment.json').read_text());base=RenderGroundingNet().eval();base.load_state_dict(torch.load(manifest['base_checkpoint'],map_location='cpu')['state_dict']);verifier=LocalVerifier();scorer=LocalGroundingScorer(base,verifier);validation=episodes(run,'validation');training=episodes(run,'train');data=mine(run,base,training);out=run/'training';optimizer=torch.optim.AdamW(verifier.parameters(),lr=3e-4,weight_decay=1e-4);best=None;history=[]
    # Retained detector remains a separate fallback; no verifier checkpoint is automatically promoted.
    _,baseline,baseline_by=choose(base,validation);(out/'baseline_validation.json').write_text(json.dumps(dict(validation=baseline,by_stage=baseline_by),indent=2))
    for epoch in range(epochs):
        verifier.eval();hard=[]
        with torch.no_grad():
            for start in range(0,len(data['crop']),256):hard.extend(verifier(torch.as_tensor(data['crop'][start:start+256])).sigmoid().tolist())
        hard=np.asarray(hard);verifier.train();losses=[]
        for step in range(max(30,math.ceil(len(data['crop'])/128))):
            ids=balanced_ids(data,rng,hard);image=data['crop'][ids].copy()
            if rng.random()<.5:image=image[:,:,::-1].copy()
            image=np.clip(image.astype(np.float32)*rng.uniform(.85,1.15),0,255).astype(np.uint8);logits=verifier(torch.as_tensor(image));loss=F.binary_cross_entropy_with_logits(logits,torch.as_tensor(data['label'][ids]));optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(verifier.parameters(),5.);optimizer.step();losses.append(float(loss))
        scorer.eval();score,m,by=choose(scorer,validation);row=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=m,by_stage=by,passed=bool(score[0]));history.append(row)
        if best is None or score>best:
            best=score;torch.save(dict(verifier_state_dict=verifier.state_dict(),base_checkpoint=manifest['base_checkpoint'],architecture='frozen_detector_local_verifier_v1',epoch=epoch+1,threshold=m['threshold'],validation=m,by_stage=by),out/'candidate.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2));nat=by['natural'];print('LOCAL_TRAIN',epoch+1,'loss',row['loss'],'natural_recall',nat['recall'],'precision',nat['precision'],'bgfp',nat['background_false_positive_rate'],'threshold',m['threshold'],flush=True)
    c=torch.load(out/'candidate.pt',map_location='cpu');(out/'selection.json').write_text(json.dumps(dict(epoch=c['epoch'],threshold=c['threshold'],validation=c['validation'],by_stage=c['by_stage'],test_used_for_selection=False),indent=2))

def evaluate(run):
    torch.set_num_threads(2);manifest=json.loads((run/'experiment.json').read_text());net,data=load_local_checkpoint(run/'training/candidate.pt');validation=episodes(run,'validation');test=episodes(run,'test',fresh=True);base=net.base.eval();_,baseline,_=choose(base,validation);models={}
    for name,model,threshold in [('candidate',net,data['threshold']),('retained_original_threshold',base,.25),('retained_calibrated',base,baseline['threshold'])]:
        scored=compute_scores(model,test);by=stage_metrics(scored,threshold);m=metrics(scored,threshold);nworld=sum(e['stage']=='natural' for e in test);gate=nworld>=2 and set(by)==set(STAGES) and passed(m) and all(passed(v) for v in by.values());models[name]=dict(threshold=float(threshold),metrics=m,by_stage=by,passed=bool(gate),fresh_natural_worlds=nworld)
    report=dict(models=models,passed=models['candidate']['passed'],retained_baseline_preserved=True,detector_weights_frozen=True,test_used_for_selection=False,old_test_worlds_not_used_for_training=True,not_hunting_success_rate=True,adopted=False,limitations=['Static supplied animals; moving-target approach and hunting remain untested','Automatic paired-render masks can include shadows','Old flat/clutter/slope tests are retention diagnostics; natural worlds are new'])
    (run/'result.json').write_text(json.dumps(report,indent=2));(run/'status.txt').write_text('COMPLETE_LOCAL_GROUNDING_PILOT' if report['passed'] else 'COMPLETE_NEEDS_GROUNDING_IMPROVEMENT');print('LOCAL_RESULT',json.dumps(report),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--evaluate',action='store_true');a=ap.parse_args();run=Path(a.run)
    if a.evaluate:evaluate(run)
    else:train(run,a.epochs)
if __name__=='__main__':main()
