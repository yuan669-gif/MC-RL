"""Small nonparametric prior from successful team demonstrations.

Only pre-seal actions are relevant while the roof is open. Each source map
gets one vote per depth. Unknown situations leave the frozen policy alone.
"""
from collections import Counter
from pathlib import Path
import json
import math

HERE=Path(__file__).resolve().parent
DATA=HERE/'shelter_cases.json'


def adjust(scores,depth,cases,bc=None):
    key=str(min(3,max(0,int(depth))))
    votes=Counter(row[key] for row in cases.values() if key in row and row[key] in scores)
    if sum(votes.values())<2:
        return scores
    # Consult the original imitation policy only for open-roof placement.
    # Average probabilities rather than comparing two different logit scales.
    if bc is not None and votes['seal_above']>=2:
        def probabilities(values):
            shift=max(values.values())
            exps={k:math.exp(x-shift) for k,x in values.items()}
            return {k:x/sum(exps.values()) for k,x in exps.items()}
        p,q=probabilities(scores),probabilities(bc)
        scores={k:math.log(max(1e-12,(p[k]+q[k])/2)) for k in scores}
    return {name:score+math.log1p(votes[name]) for name,score in scores.items()}


def demos():
    import numpy as np
    from mc_rl.features import task_of_vectors
    from mc_rl.tasks import TASK_INDEX
    from mc_rl.macros import MACROS
    from survive_day.constants import EVAL_SEEDS
    folder=HERE.parent/'project/mc_hw/runs/full_run/demo'
    episodes=(folder/'demo_0_episodes.jsonl').read_text().splitlines()
    with np.load(folder/'demo_0.npz') as d:
        vec,labels,mask=d['vec'],d['labels'],d['mask']
    task=task_of_vectors(vec)
    start=0
    for line in episodes:
        row=json.loads(line)
        end=start+row['decisions']
        assert (task[start:end]==TASK_INDEX[row['task']]).all()
        if row['task']=='shelter':
            assert row['seed'] not in EVAL_SEEDS
            steps=[]
            for i in range(start,end):
                assert mask[i,labels[i]]
                if vec[i,12]>0:continue
                steps.append((i,min(3,max(0,int(-8*vec[i,9]))),MACROS[labels[i]]))
            yield str(row['seed']),row['success'],steps
        start=end


def extract():
    cases={}
    for seed,success,steps in demos():
        if not success:continue
        votes={}
        for _,depth,name in steps:
            votes.setdefault(str(depth),Counter())[name]+=1
        cases[seed]={key:v.most_common(1)[0][0] for key,v in votes.items()}
    assert len(cases)>=3
    DATA.write_text(json.dumps(cases,indent=2)+'\n')


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(HERE.parent/'upstream'))
    extract()
