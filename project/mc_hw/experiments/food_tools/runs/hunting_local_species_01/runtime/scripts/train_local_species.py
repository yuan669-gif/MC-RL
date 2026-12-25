"""Warm-start cow/pig/background verifier with expanded candidate coverage."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_render_grounding import RenderGroundingNet
from mc_rl.hunt_local_verifier import LocalVerifier,load_local_checkpoint,local_crop,proposals
from mc_rl.hunt_local_species import SpeciesVerifier,SpeciesScorer,load_species,animal_probability
from train_local_grounding import episodes as previous_episodes,patch_label
from train_natural_pairs import read_episodes,selection_rank
from train_render_grounding import compute_scores,metrics,stage_metrics,passed,STAGES
THRESHOLDS=np.unique(np.r_[np.arange(.01,.21,.01),np.arange(.25,.96,.05)])

def episodes(run,split,fresh=False):
    m=json.loads((run/'experiment.json').read_text());rows=previous_episodes(Path(m['parent_run']),split,fresh=False)
    if fresh:rows=[e for e in rows if e['stage']!='natural']
    rows+=read_episodes(run/'additional'/('fresh_test' if fresh else split),'natural')
    if len({e['world'] for e in rows})!=len(rows):raise ValueError('Duplicate worlds')
    if any(int(e['world'].split('_')[-1]) in m['excluded_natural_test_worlds'] for e in rows):raise ValueError('Old natural test world reused')
    return rows

def cache_episodes(model,data):
    output=[]
    for e in data:
        chunks=[]
        for start in range(0,len(e['pov']),64):chunks.append(model.cache(torch.as_tensor(e['pov'][start:start+64])))
        output.append((e,chunks))
    return output

def cached_scores(cache,alpha):return [(e,np.concatenate([SpeciesScorer.from_cache(c,alpha) for c in chunks])) for e,chunks in cache]

def calibrate_cache(cache):
    best=None
    for alpha in [1.,.5,.25,0.]:
        scored=cached_scores(cache,alpha)
        for threshold in THRESHOLDS:
            m=metrics(scored,threshold);by=stage_metrics(scored,threshold);rank=selection_rank(m,by)
            if best is None or rank>best[0]:best=(rank,m,by,alpha)
    return best

def calibrate_fixed(scored):
    best=None
    for threshold in THRESHOLDS:
        m=metrics(scored,threshold);by=stage_metrics(scored,threshold);rank=selection_rank(m,by)
        if best is None or rank>best[0]:best=(rank,m,by)
    return best

def mine(run,base,data):
    rng=np.random.default_rng(20261205);crops=[];labels=[];worlds=[];domains=[]
    def add(image,center,label,e):crops.append(local_crop(image,center));labels.append(label);worlds.append(e['world']);domains.append(e['stage'])
    for e in data:
        file=Path(e['path']);meta=json.loads((file.parent/f"metadata_{file.stem.split('_')[-1]}.json").read_text());empty={r['pose']:j for j,r in enumerate(meta) if r['kind']=='empty'}
        with torch.no_grad():heat=base.scores(torch.as_tensor(e['pov'])).numpy()
        for j,image in enumerate(e['pov']):
            species=0
            if e['present'][j]:
                species={'cow':1,'pig':2}[meta[j]['kind']];ys,xs=np.nonzero(e['mask'][j]);centers=[((xs.mean()+.5)/64,(ys.mean()+.5)/64)];k=int(rng.integers(len(xs)));centers.append(((xs[k]+.5)/64,(ys[k]+.5)/64));bg=empty[meta[j]['pose']]
                for center in centers:add(image,center,species,e);add(e['pov'][bg],center,0,e)
            for c in proposals(heat[j],limit=16,minimum=.005):
                label=patch_label(e['mask'][j],e['boxes'][j],c['center']) if species else 0
                if label>=0:add(image,c['center'],species if label else 0,e)
        print('SPECIES_MINE',e['stage'],e['world'],'patches',len(labels),flush=True)
    d=dict(crop=np.stack(crops),label=np.array(labels,np.int64),world=np.array(worlds),domain=np.array(domains));out=run/'training';np.savez_compressed(out/'patches.npz',**d);summary=dict(patches=len(labels),class_counts={name:int((d['label']==k).sum()) for k,name in enumerate(['background','cow','pig'])},worlds=len(set(worlds)),natural_fraction=.75,only_training_worlds=True,candidate_limit=16,candidate_minimum=.005);(out/'data_summary.json').write_text(json.dumps(summary,indent=2));return d

def sample(data,rng,prob):
    out=[]
    for natural,n in [(True,24),(False,8)]:
        domain=(data['domain']=='natural') if natural else (data['domain']!='natural')
        for label,count in [(0,n),(1,n//2),(2,n//2)]:
            eligible=np.flatnonzero(domain&(data['label']==label))
            if not len(eligible):raise ValueError('Missing class/domain in training pool')
            worlds=np.unique(data['world'][eligible])
            for world in rng.choice(worlds,count):
                ids=eligible[data['world'][eligible]==world]
                if rng.random()<.5:
                    difficulty=prob[ids,1:].sum(1) if label==0 else 1-prob[ids,label];ids=ids[np.argsort(difficulty)[-max(1,len(ids)//4):]]
                out.append(int(rng.choice(ids)))
    return np.array(out)

def train(run,epochs):
    torch.set_num_threads(2);torch.manual_seed(20261205);rng=np.random.default_rng(20261205);m=json.loads((run/'experiment.json').read_text());out=run/'training';out.mkdir(exist_ok=True);base=RenderGroundingNet().eval();base.load_state_dict(torch.load(m['base_checkpoint'],map_location='cpu')['state_dict']);parent=torch.load(m['parent_verifier_checkpoint'],map_location='cpu');verifier=SpeciesVerifier(parent['verifier_state_dict']);model=SpeciesScorer(base,verifier);validation=episodes(run,'validation');data=mine(run,base,episodes(run,'train'));optimizer=torch.optim.AdamW([dict(params=verifier.features.parameters(),lr=5e-5),dict(params=verifier.pool.parameters(),lr=5e-5),dict(params=verifier.kind.parameters(),lr=2e-4)],weight_decay=1e-4);best=None;history=[]
    for epoch in range(epochs):
        verifier.eval();prob=[]
        with torch.no_grad():
            for start in range(0,len(data['crop']),256):prob.extend(verifier(torch.as_tensor(data['crop'][start:start+256])).softmax(-1).numpy())
        prob=np.array(prob)
        for parameter in list(verifier.features.parameters())+list(verifier.pool.parameters()):parameter.requires_grad_(epoch>=3)
        verifier.train();losses=[]
        for step in range(max(30,math.ceil(len(data['crop'])/128))):
            ids=sample(data,rng,prob);image=data['crop'][ids].copy()
            if rng.random()<.5:image=image[:,:,::-1].copy()
            image=np.clip(image.astype(np.float32)*rng.uniform(.85,1.15),0,255).astype(np.uint8);logits=verifier(torch.as_tensor(image));loss=F.cross_entropy(logits,torch.as_tensor(data['label'][ids]));optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(verifier.parameters(),5.);optimizer.step();losses.append(float(loss))
        model.eval();rank,overall,by,alpha=calibrate_cache(cache_episodes(model,validation));row=dict(epoch=epoch+1,loss=float(np.mean(losses)),alpha=alpha,threshold=overall['threshold'],validation=overall,by_stage=by,passed=bool(rank[0]));history.append(row)
        if best is None or rank>best:
            best=rank;torch.save(dict(verifier_state_dict=verifier.state_dict(),base_checkpoint=m['base_checkpoint'],architecture='expanded_species_local_v1',alpha=alpha,threshold=overall['threshold'],epoch=epoch+1,validation=overall,by_stage=by),out/'candidate.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2));nat=by['natural'];print('SPECIES_TRAIN',epoch+1,'loss',row['loss'],'recall',nat['recall'],'precision',nat['precision'],'bgfp',nat['background_false_positive_rate'],'alpha',alpha,'threshold',overall['threshold'],flush=True)
    c=torch.load(out/'candidate.pt',map_location='cpu');(out/'selection.json').write_text(json.dumps(dict(epoch=c['epoch'],alpha=c['alpha'],threshold=c['threshold'],validation=c['validation'],by_stage=c['by_stage'],test_used_for_selection=False),indent=2))

def evaluate(run):
    torch.set_num_threads(2);manifest=json.loads((run/'experiment.json').read_text());data=episodes(run,'test',fresh=True);validation=episodes(run,'validation');model,c=load_species(run/'training/candidate.pt');retained,old=load_local_checkpoint(manifest['parent_verifier_checkpoint']);old_scored=compute_scores(retained,data);_,calibrated,_=calibrate_fixed(compute_scores(retained,validation));expanded=SpeciesScorer(retained.base,retained.verifier).eval();_,expanded_m,_,alpha=calibrate_cache(cache_episodes(expanded,validation));expanded.alpha=alpha
    cases=[('candidate',compute_scores(model,data),c['threshold'],c['alpha']),('retained_original',old_scored,old['threshold'],1.),('retained_fine_calibrated',old_scored,calibrated['threshold'],1.),('expanded_binary_control',compute_scores(expanded,data),expanded_m['threshold'],alpha)];models={}
    for name,scored,threshold,a in cases:
        m=metrics(scored,threshold);by=stage_metrics(scored,threshold);nworld=sum(e['stage']=='natural' for e in data);ok=nworld>=2 and set(by)==set(STAGES) and passed(m) and all(passed(v) for v in by.values());models[name]=dict(threshold=float(threshold),alpha=float(a),metrics=m,by_stage=by,fresh_natural_worlds=nworld,passed=bool(ok))
    report=dict(models=models,passed=models['candidate']['passed'],base_detector_frozen=True,previous_models_preserved=True,test_used_for_selection=False,old_natural_test_worlds_excluded=True,not_hunting_success_rate=True,adopted=False,limitations=['Static supplied animals only; no actual hunting or approach validation','Original paired masks may include shadows','Old flat/clutter/slope tests are retention diagnostics; new natural tests collected after selection'])
    (run/'result.json').write_text(json.dumps(report,indent=2));(run/'status.txt').write_text('COMPLETE_SPECIES_GROUNDING_PILOT' if report['passed'] else 'COMPLETE_NEEDS_GROUNDING_IMPROVEMENT');print('SPECIES_RESULT',json.dumps(report),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--evaluate',action='store_true');a=ap.parse_args();run=Path(a.run)
    if a.evaluate:evaluate(run)
    else:train(run,a.epochs)
if __name__=='__main__':main()
