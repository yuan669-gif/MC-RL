"""Bounded DAgger-style wood corrections. Privileged expert labels only;
student inputs stay RGB + the fixed standard-state schema. No survival training.
"""
import copy,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/mnt/d/2027-1/AI/Assignment2');EXP=ROOT/'experiments/wood_feedback_20261210'
sys.path.insert(0,'/home/nxz/mc_upstream');sys.path.insert(0,str(EXP/'code'))
from final_bc_wood.expert import Expert
from final_bc_wood.task_env import TaskEnv,make_base_factory
from final_bc_wood.tasks import get_task
from final_bc_wood.macros import MACROS,MACRO_INDEX
from final_bc_wood.skill_chain import load_skill_agent
from final_bc_wood.features import core_vector_size

ALLOWED={'forward','forward_jump','back','turn_left','turn_right','turn_left_big',
         'turn_right_big','look_up','look_down','look_level','chop','attack'}

def main():
    torch.set_num_threads(1);rng=np.random.default_rng(611)
    out=EXP/'corrections';out.mkdir(exist_ok=False)
    teacher=Expert(seed=611)
    student=load_skill_agent('/home/nxz/mc_work/submission_frozen_20261209/weights/best.pt')
    env=TaskEnv(make_base_factory('minerl',privileged=True,action_repeat=8),expert=teacher)
    episodes=[];parts=[]
    try:
        for seed in range(33001,33007):
            task=copy.deepcopy(get_task('wood'));task.horizon=3000;task.stop_on_success=False
            obs=env.reset(task,seed);student.reset();student.mem=env.mem
            data={k:[] for k in ('vec','pov','mask','labels')}
            for step in range(900):
                label=env.expert_action()
                if 0<=label<len(MACROS) and MACROS[label] in ALLOWED:
                    for k in ('vec','pov','mask'):data[k].append(obs[k].copy())
                    data['labels'].append(label)
                student._observe_safety(env.state)
                proposed=(student._recover_water(env.state) if env.state['air']<290 else
                          student._learned_wood_action({'pov':obs['pov']},env.state))
                action=MACRO_INDEX.get(proposed,MACRO_INDEX['forward_jump'])
                if label>=0 and rng.random()<.4:action=label
                student.pending=MACROS[action]
                obs,_,done,info=env.step(action)
                if step%50==0:print('WOOD_CORRECTION_PROGRESS',seed,step,env.mem.ticks,env.state['log'],flush=True)
                if done or env.state['log']>=3:break
            if not data['labels']:raise RuntimeError('No usable expert labels for seed %s'%seed)
            d={k:np.stack(v) for k,v in data.items()}
            d['mask'] &= np.array([n in ALLOWED for n in MACROS])
            assert d['vec'].shape[1]==61
            np.savez_compressed(out/('wood_%d.npz'%seed),**d);parts.append(d)
            episodes.append(dict(seed=seed,samples=len(d['labels']),ticks=env.mem.ticks,logs=env.state['log'],
                                 split='train' if seed<33005 else 'development'))
            (out/'episodes.json').write_text(json.dumps(episodes,indent=2))
            print('WOOD_CORRECTION_EPISODE',json.dumps(episodes[-1]),flush=True)
    finally:env.close()
    audit=ROOT/'diagnostics/wood_input_audit_20261210';merged=out/'merged';merged.mkdir()
    metadata=json.loads((audit/'audit.json').read_text())
    for split,add in (('train',parts[:4]),('heldout',parts[4:])):
        with np.load(audit/(split+'_diagnostic_data.npz')) as old:
            d={k:np.concatenate([old[k]]+[x[k] for x in add]) for k in ('vec','pov','mask','labels')}
        np.savez_compressed(merged/(split+'_diagnostic_data.npz'),**d)
    metadata['train']['episodes'] += [dict(path=str(out/('wood_%d.npz'%e['seed'])),samples=e['samples']) for e in episodes[:4]]
    (merged/'audit.json').write_text(json.dumps(metadata,indent=2))
    (out/'complete.json').write_text(json.dumps(dict(episodes=episodes,student_fraction=.6,expert_fraction=.4,
        privileged_data_in_student_inputs=False,final_holdout_used=False)))
    print('WOOD_CORRECTIONS_COMPLETE',flush=True)

if __name__=='__main__':main()
