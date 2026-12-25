"""Audit-only wood collection. Student inputs and privileged provenance stay separate.
Every decision is saved, including labels outside the wood training subset.
sys.settrace observes the existing expert's executed return lines without a
second expert call or a rewritten copy of its decision logic.
"""
import argparse,copy,hashlib,json,linecache,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/mnt/d/2027-1/AI/Assignment2');CODE=ROOT/'experiments/wood_feedback_20261210/code'
sys.path.insert(0,'/home/nxz/mc_upstream');sys.path.insert(0,str(CODE))
from final_bc_wood.expert import Expert,target_angles,wrap
from final_bc_wood.task_env import TaskEnv,make_base_factory
from final_bc_wood.tasks import get_task
from final_bc_wood.skill_chain import load_skill_agent
from final_bc_wood.macros import MACROS,MACRO_INDEX
from final_bc_wood.models import to_tensors
from PIL import Image,ImageDraw
from wood_sensor_schema import audited_factory,spatial_targets

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,set)):return [plain(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x
def digest(frame):return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()
def memory(teacher):
    keys=('target','best_dist','no_progress','chops','blacklist','attempts','wander_steps','turn_dir','last_gain','hazard_turns','hazard_cooldown')
    return {k:plain(getattr(teacher,k,None)) for k in keys}
def query(env):
    filename=str(Path(sys.modules[Expert.__module__].__file__).resolve());events=[]
    def trace(frame,event,arg):
        if event=='return' and frame.f_code.co_filename==filename:
            selected=frame.f_locals.get('best') if frame.f_code.co_name=='chop_toward' else None
            events.append(dict(function=frame.f_code.co_name,line=frame.f_lineno,
                source=linecache.getline(filename,frame.f_lineno).strip(),result=plain(arg),
                selected_relative_log=plain(selected)))
        return trace
    previous=sys.gettrace();sys.settrace(trace)
    try:label=env.expert_action()
    finally:sys.settrace(previous)
    return label,events
def provenance(env,events):
    priv=env.priv or {};ray=priv.get('ray')
    selected=next((e['selected_relative_log'] for e in events if e['selected_relative_log'] is not None),None)
    target=None
    if selected is not None:
        yaw,pitch,horizontal=target_angles(*selected)
        # Angular location is only a geometric indicator, NOT an occlusion test.
        target=dict(relative=selected,yaw_delta=wrap(yaw-env.state['yaw']),pitch_delta=pitch-env.state['pitch'],
                    horizontal_distance=horizontal,
                    within_rough_view=abs(wrap(yaw-env.state['yaw']))<45 and abs(pitch-env.state['pitch'])<35)
    capture=copy.deepcopy(getattr(env.base,'audit_capture',{}))
    return dict(ray=plain(ray),full_ray_available=bool(capture.get('available',False)),
                full_ray=capture.get('full_ray'),raw_sensor_pose=capture.get('raw_pose'),
                sensor_rgb_sha256=capture.get('rgb_sha256'),
                spatial_targets=spatial_targets(capture.get('full_ray'),capture.get('available',False)),
                selected_target=target,nearby_logs=plain(priv.get('logs',[])),
                evidence_note='rough_view does not prove visible; ray is a crosshair hit only')

class BaseObserver:
    def __init__(self,base):self.base=base;self.steps=[];self.initial=None
    def __getattr__(self,k):return getattr(self.base,k)
    def reset(self,*a,**kw):
        raw=self.base.reset(*a,**kw);self.initial=digest(raw['pov']);return raw
    def step(self,action):
        raw,r,done,info=self.base.step(action)
        from final_bc_wood.features import snapshot
        from final_bc_wood.privileged import extract
        self.steps.append(dict(action=plain(action),pov_sha256=digest(raw['pov']),
            state=plain(snapshot(raw)),ray=plain((extract(raw) or {}).get('ray')),
            full_ray_capture=plain(copy.deepcopy(getattr(self.base,'audit_capture',{}))),survival_steps=info.get('survival_steps')))
        return raw,r,done,info

def collect(out,seeds,ticks,kind,expert_fraction=.4,stop_logs=3):
    assert 0<=expert_fraction<=1 and stop_logs>=1
    out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(812);torch.set_num_threads(1)
    source=CODE/'final_bc_wood/expert.py'
    manifest=dict(seeds=seeds,ticks=ticks,kind=kind,action_repeat=8,policy_seed=0,expert_execution_fraction=expert_fraction,stop_logs=stop_logs,
        student_input_keys=['vec','pov','mask'],schema=61,expert_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),training=False,
        final_holdout_used=False,notes='Every decision saved; label and student proposal both refer to pre-action observation.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    teacher=Expert(seed=812);student=load_skill_agent('/home/nxz/mc_work/submission_frozen_20261209/weights/best.pt')
    factory=audited_factory(kind,action_repeat=8)
    env=TaskEnv(lambda seed:BaseObserver(factory(seed)),expert=teacher);results=[]
    try:
        for seed in seeds:
            folder=out/str(seed);folder.mkdir();task=copy.deepcopy(get_task('wood'));task.horizon=ticks;task.stop_on_success=False
            obs=env.reset(task,seed);student.reset();student.mem=env.mem
            expected=env.base.initial;records=[];frames=[];vectors=[];masks=[];labels=[];actual=[];started=time.time()
            with (folder/'records.jsonl').open('w',buffering=1) as stream:
                for step in range(1000):
                    before=copy.deepcopy(env.state);frame=obs['pov'].copy();frame_hash=digest(frame)
                    assert frame_hash==expected,'observation/previous-step RGB mismatch'
                    teacher_before=memory(teacher);label,events=query(env);teacher_after=memory(teacher)
                    audit=provenance(env,events)
                    if audit['full_ray_available']:
                        assert audit['sensor_rgb_sha256']==frame_hash,'raw sensor capture/RGB mismatch'
                    assert set(obs)=={'vec','pov','mask'} and obs['vec'].shape==(61,)
                    frames.append(frame);vectors.append(obs['vec'].copy());masks.append(obs['mask'].copy());labels.append(label)
                    student._observe_safety(env.state)
                    proposal=student._recover_water(env.state) if env.state['air']<290 else student._learned_wood_action({'pov':frame},env.state)
                    student_index=MACRO_INDEX.get(proposal,MACRO_INDEX['forward_jump'])
                    use_expert=label>=0 and rng.random()<expert_fraction
                    action=label if use_expert else student_index;student.pending=MACROS[action];actual.append(action)
                    env.base.steps=[];next_obs,_,done,info=env.step(action)
                    expected=env.base.steps[-1]['pov_sha256'];assert digest(next_obs['pov'])==expected
                    row=dict(row=step,tick_before=before['ticks'],tick_after=env.state['ticks'],frame_sha256=frame_hash,
                        post_frame_sha256=expected,label=MACROS[label],label_index=label,student_proposal=proposal,
                        execution_source='expert' if use_expert else 'student',executed_macro=MACROS[action],
                        state_before=plain(before),state_after=plain(env.state),expert_before=teacher_before,
                        expert_after=teacher_after,expert_return_trace=events,provenance=audit,
                        low_level_steps=env.base.steps,done=bool(done))
                    stream.write(json.dumps(row)+'\n');records.append(row);obs=next_obs
                    if step%25==0:
                        np.savez_compressed(folder/'student_partial.tmp.npz',pov=np.stack(frames),vec=np.stack(vectors),mask=np.stack(masks),
                            labels=np.array(labels),executed=np.array(actual),ticks=np.array([r['tick_before'] for r in records]))
                        (folder/'student_partial.tmp.npz').replace(folder/'student_partial.npz')
                        print('AUDITED_WOOD_PROGRESS',seed,step,env.mem.ticks,env.state['log'],flush=True)
                    if done or env.state['log']>=stop_logs:break
            np.savez_compressed(folder/'student.npz',pov=np.stack(frames),vec=np.stack(vectors),mask=np.stack(masks),
                labels=np.array(labels),executed=np.array(actual),ticks=np.array([r['tick_before'] for r in records]))
            result=dict(seed=seed,decisions=len(records),ticks=env.mem.ticks,logs=env.state['log'],elapsed=time.time()-started,
                        alignment_checks_passed=True,expert_execution_count=sum(r['execution_source']=='expert' for r in records))
            (folder/'result.json').write_text(json.dumps(result,indent=2));results.append(result)
            (out/'results.json').write_text(json.dumps(results,indent=2));print('AUDITED_WOOD_EPISODE',json.dumps(result),flush=True)
    except BaseException as exc:
        (out/'failure.json').write_text(json.dumps(dict(error=repr(exc))));raise
    finally:env.close()
    analyze(out);(out/'complete.json').write_text(json.dumps(dict(episodes=len(results),status='complete')))

def category(row):
    ray=row['provenance']['ray'];trace=row['expert_return_trace']
    if row['label']=='chop':
        if ray and ray['hit']=='block' and ray['type']=='log' and ray['distance']<=4:return 'chop_ray_log'
        if ray and ray['hit']=='block' and ray['type'] in ('leaves','dirt','sand') and ray['distance']<=2:return 'chop_close_obstacle'
        return 'chop_unconfirmed_crosshair'
    if row['label'].startswith('turn_'):
        t=row['provenance']['selected_target']
        if t:return 'turn_target_in_rough_view' if t['within_rough_view'] else 'turn_target_outside_rough_view'
        return 'turn_search_hazard_or_memory'
    return 'other'

def analyze(out):
    from collections import Counter
    total=[]
    for folder in sorted(out.iterdir()):
        if not folder.is_dir() or not (folder/'student.npz').exists():continue
        rows=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()]
        with np.load(folder/'student.npz') as d:frames=d['pov'];y=d['labels'];ticks=d['ticks']
        for i,row in enumerate(rows):
            assert digest(frames[i])==row['frame_sha256'] and y[i]==row['label_index'] and ticks[i]==row['tick_before']
            if i:assert rows[i-1]['post_frame_sha256']==row['frame_sha256']
            assert row['tick_after']>row['tick_before']
            row['audit_category']=category(row)
        counts=Counter(r['audit_category'] for r in rows);total.extend(rows)
        ids=[]
        for cat in counts:
            if cat=='other':continue
            choices=[i for i,r in enumerate(rows) if r['audit_category']==cat]
            ids.extend(choices[j] for j in np.linspace(0,len(choices)-1,min(6,len(choices)),dtype=int))
        canvas=Image.new('RGB',(5*224,max(1,(len(ids)+4)//5)*266),'white');draw=ImageDraw.Draw(canvas)
        for j,i in enumerate(ids):
            x,z=j%5*224,j//5*266;canvas.paste(Image.fromarray(frames[i]).resize((224,224)),(x,z))
            ray=rows[i]['provenance']['ray']
            draw.text((x+2,z+225),'row%d t%d %s'%(i,ticks[i],rows[i]['label']),fill='black')
            draw.text((x+2,z+238),'ray='+str(ray and (ray['type'],round(ray['distance'],1))),fill='black')
            draw.text((x+2,z+251),rows[i]['audit_category'],fill='black')
        canvas.save(folder/'audit.jpg')
    summary=dict(decisions=len(total),categories=dict(Counter(r['audit_category'] for r in total)),
        chop_outcomes=dict(Counter(r['provenance']['ray']['type'] if r['provenance']['ray'] else 'none' for r in total if r['label']=='chop')),
        alignment='all saved RGB hashes, labels, timestamps, and post-to-next-pre chains verified',
        caveats='crosshair confirmation is not segmentation; rough view is not visibility; mixed teacher/student episodes are not policy scores')
    (out/'analysis.json').write_text(json.dumps(summary,indent=2));print('AUDITED_ANALYSIS',json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[33401,33402]);p.add_argument('--ticks',type=int,default=1200)
    p.add_argument('--kind',choices=['mock','minerl'],default='minerl');p.add_argument('--analyze',action='store_true')
    p.add_argument('--expert-fraction',type=float,default=.4);p.add_argument('--stop-logs',type=int,default=3);a=p.parse_args()
    if a.analyze:analyze(a.out)
    else:collect(a.out,a.seeds,a.ticks,a.kind,a.expert_fraction,a.stop_logs)
