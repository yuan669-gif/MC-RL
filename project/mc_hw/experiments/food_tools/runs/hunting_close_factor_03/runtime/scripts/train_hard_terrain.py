"""Warm-start cow/pig/background verifier with expanded candidate coverage."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from mc_rl.hunt_render_grounding import RenderGroundingNet
from mc_rl.hunt_local_verifier import LocalVerifier,load_local_checkpoint,local_crop,proposals
from mc_rl.hunt_local_species import SpeciesVerifier,SpeciesScorer,load_species,animal_probability
from train_local_species import episodes as previous_episodes
from train_local_grounding import patch_label
from train_natural_pairs import read_episodes,selection_rank
from train_render_grounding import compute_scores,metrics,stage_metrics,passed,STAGES
THRESHOLDS=np.unique(np.r_[np.arange(.01,.21,.01),np.arange(.25,.96,.05)])

def episodes(run,split,fresh=False):
    m=json.loads((run/'experiment.json').read_text())
    if fresh:
        cursor=Path(m['parent_run']);base=None
        for _ in range(8):
            ancestor=json.loads((cursor/'experiment.json').read_text())
            if 'base_run' in ancestor:base=Path(ancestor['base_run']);break
            cursor=Path(ancestor['parent_run'])
        if base is None:raise ValueError('Cannot find retention dataset root')
        rows=[]
        for stage in STAGES:
            if stage!='natural':rows+=read_episodes(base/'data'/stage/split,stage)
    else:rows=previous_episodes(Path(m['parent_run']),split,fresh=False)
    for e in rows:e['source_role']='real' if e['stage']=='natural' else 'replay'
    for e in read_episodes(run/'additional_natural'/('fresh_test' if fresh else split),'natural'):e['source_role']='real';rows.append(e)
    for e in read_episodes(run/'additional_hard'/('fresh_test' if fresh else split),'natural'):
        e['source_role']='snow' if int(e['world'].split('_')[-1])%2==0 else 'rock';rows.append(e)
    if len({e['world'] for e in rows})!=len(rows):raise ValueError('Duplicate worlds')
    if any(int(e['world'].split('_')[-1]) in m['excluded_natural_test_worlds'] for e in rows):raise ValueError('Old test world reused')
    return rows

def source_metrics(scored,threshold):
    return {role:metrics([(e,q) for e,q in scored if e['source_role']==role],threshold) for role in ['real','replay','snow','rock'] if any(e['source_role']==role for e,q in scored)}

def terrain_rank(overall,by,groups):
    real=groups.get('real',{});valid_roles=all(role in groups for role in ['real','snow','rock'])
    def f1(m):return 2*m.get('recall',0)*m.get('precision',0)/max(1e-8,m.get('recall',0)+m.get('precision',0))
    complete=set(by)==set(STAGES) and valid_roles
    passed_all=complete and passed(overall) and all(passed(v) for v in by.values()) and all(passed(groups[role]) for role in ['real','snow','rock'])
    recall_floor=complete and all(groups[role]['recall']>=.5 for role in ['real','snow','rock']) and all(by[stage]['recall']>=.6 for stage in STAGES if stage!='natural')
    return (int(passed_all),int(real.get('true_positive',0)>0),int(recall_floor),min(f1(groups.get(role,{})) for role in ['real','snow','rock']),f1(real),-float(real.get('background_false_positive_rate',1)))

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
        scored=cached_scores(cache,alpha);real_scored=[(e,q) for e,q in scored if e['source_role'] not in ('snow','rock')]
        for threshold in THRESHOLDS:
            m=metrics(real_scored,threshold);by=stage_metrics(real_scored,threshold);rank=terrain_rank(m,by,source_metrics(scored,threshold))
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
        print('HARD_TERRAIN_MINE',e['stage'],e['world'],'patches',len(labels),flush=True)
    d=dict(crop=np.stack(crops),label=np.array(labels,np.int64),world=np.array(worlds),domain=np.array(domains));out=run/'training';np.savez_compressed(out/'patches.npz',**d);summary=dict(patches=len(labels),class_counts={name:int((d['label']==k).sum()) for k,name in enumerate(['background','cow','pig'])},worlds=len(set(worlds)),non_replay_fraction=.8,controlled_hard_fraction=.5,real_natural_fraction=.3,replay_fraction=.2,only_training_worlds=True,candidate_limit=16,candidate_minimum=.005);(out/'data_summary.json').write_text(json.dumps(summary,indent=2));return d

def sample(data,rng,prob):
    out=[]
    for role,n in [('snow',10),('rock',10),('real',12),('replay',8)]:
        domain=data['role']==role
        for label,count in [(0,n),(1,n//2),(2,n//2)]:
            eligible=np.flatnonzero(domain&(data['label']==label))
            if not len(eligible):raise ValueError('Missing class or terrain training pool: '+role)
            worlds=np.unique(data['world'][eligible])
            for world in rng.choice(worlds,count):
                ids=eligible[data['world'][eligible]==world]
                if rng.random()<.5:
                    difficulty=prob[ids,1:].sum(1) if label==0 else 1-prob[ids,label];ids=ids[np.argsort(difficulty)[-max(1,len(ids)//4):]]
                out.append(int(rng.choice(ids)))
    return np.array(out)

def train(run,epochs):
    torch.set_num_threads(2);torch.manual_seed(20261205);rng=np.random.default_rng(20261205);m=json.loads((run/'experiment.json').read_text());out=run/'training';out.mkdir(exist_ok=True);base=RenderGroundingNet().eval();base.load_state_dict(torch.load(m['base_checkpoint'],map_location='cpu')['state_dict']);parent=torch.load(m['parent_species_checkpoint'],map_location='cpu');verifier=SpeciesVerifier();verifier.load_state_dict(parent['verifier_state_dict']);model=SpeciesScorer(base,verifier);validation=episodes(run,'validation');training=episodes(run,'train');data=mine(run,base,training);role_map={e['world']:e['source_role'] for e in training};data['role']=np.array([role_map[w] for w in data['world']]);np.savez_compressed(out/'patches.npz',**data);(out/'terrain_summary.json').write_text(json.dumps({role:dict(patches=int((data['role']==role).sum()),worlds=len(set(data['world'][data['role']==role]))) for role in ['real','replay','snow','rock']},indent=2));optimizer=torch.optim.AdamW([dict(params=verifier.features.parameters(),lr=5e-5),dict(params=verifier.pool.parameters(),lr=5e-5),dict(params=verifier.kind.parameters(),lr=1e-4)],weight_decay=1e-4);best=None;history=[]
    for epoch in range(epochs):
        verifier.eval();prob=[]
        with torch.no_grad():
            for start in range(0,len(data['crop']),256):prob.extend(verifier(torch.as_tensor(data['crop'][start:start+256])).softmax(-1).numpy())
        prob=np.array(prob)
        for parameter in list(verifier.features.parameters())+list(verifier.pool.parameters()):parameter.requires_grad_(True)
        verifier.train();losses=[]
        for step in range(max(30,math.ceil(len(data['crop'])/128))):
            ids=sample(data,rng,prob);image=data['crop'][ids].copy()
            if rng.random()<.5:image=image[:,:,::-1].copy()
            image=np.clip(image.astype(np.float32)*rng.uniform(.85,1.15),0,255).astype(np.uint8);logits=verifier(torch.as_tensor(image));loss=F.cross_entropy(logits,torch.as_tensor(data['label'][ids]));optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(verifier.parameters(),5.);optimizer.step();losses.append(float(loss))
        model.eval();cache=cache_episodes(model,validation);rank,overall,by,alpha=calibrate_cache(cache);groups=source_metrics(cached_scores(cache,alpha),overall['threshold']);row=dict(epoch=epoch+1,loss=float(np.mean(losses)),alpha=alpha,threshold=overall['threshold'],validation=overall,by_stage=by,by_source=groups,passed=bool(rank[0]));history.append(row)
        if best is None or rank>best:
            best=rank;torch.save(dict(verifier_state_dict=verifier.state_dict(),base_checkpoint=m['base_checkpoint'],architecture='expanded_species_local_v1',alpha=alpha,threshold=overall['threshold'],epoch=epoch+1,validation=overall,by_stage=by,by_source=groups),out/'candidate.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2));nat=by['natural'];print('HARD_TERRAIN_TRAIN',epoch+1,'loss',row['loss'],'recall',nat['recall'],'precision',nat['precision'],'bgfp',nat['background_false_positive_rate'],'alpha',alpha,'threshold',overall['threshold'],flush=True)
    c=torch.load(out/'candidate.pt',map_location='cpu');(out/'selection.json').write_text(json.dumps(dict(epoch=c['epoch'],alpha=c['alpha'],threshold=c['threshold'],validation=c['validation'],by_stage=c['by_stage'],by_source=c['by_source'],test_used_for_selection=False),indent=2))

def evaluate(run):
    torch.set_num_threads(2);m=json.loads((run/'experiment.json').read_text());data=episodes(run,'test',fresh=True);validation=episodes(run,'validation');model,c=load_species(run/'training/candidate.pt');parent,p=load_species(m['parent_species_checkpoint']);_,pm,_,pa=calibrate_cache(cache_episodes(parent,validation));cases=[('candidate',model,c['threshold'],c['alpha']),('parent_original',parent,p['threshold'],p['alpha']),('parent_recalibrated',parent,pm['threshold'],pa)];models={}
    for name,net,threshold,alpha in cases:
        cache=cache_episodes(net,data);scored=cached_scores(cache,alpha);real_scored=[(e,q) for e,q in scored if e['source_role'] not in ('snow','rock')];overall=metrics(real_scored,threshold);by=stage_metrics(real_scored,threshold);groups=source_metrics(scored,threshold);nworld=sum(e['source_role']=='real' for e in data);ok=nworld>=2 and bool(terrain_rank(overall,by,groups)[0]);models[name]=dict(threshold=float(threshold),alpha=float(alpha),metrics=overall,by_stage=by,by_source=groups,fresh_natural_worlds=nworld,passed=bool(ok))
    report=dict(models=models,passed=models['candidate']['passed'],controlled_hard_terrain_reported_separately=True,previous_checkpoints_preserved=True,test_used_for_selection=False,old_test_worlds_excluded=True,not_hunting_success_rate=True,adopted=False,limitations=['Controlled snow/stone scenes do not establish real snowy-world hunting success','Static supplied animals only, moving targets and attacks untested','Paired render masks can include shadows; old scene tests are retention diagnostics'])
    (run/'result.json').write_text(json.dumps(report,indent=2));(run/'status.txt').write_text('COMPLETE_HARD_TERRAIN_PILOT' if report['passed'] else 'COMPLETE_NEEDS_GROUNDING_IMPROVEMENT');print('HARD_TERRAIN_RESULT',json.dumps(report),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--epochs',type=int,default=25);ap.add_argument('--evaluate',action='store_true');a=ap.parse_args();run=Path(a.run)
    if a.evaluate:evaluate(run)
    else:train(run,a.epochs)
if __name__=='__main__':main()
