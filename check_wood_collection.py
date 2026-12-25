"""Exercise expert labeling, standard student input and TaskEnv action path without Minecraft."""
import copy
import numpy as np
import torch
from collect_wood_corrections import Expert,TaskEnv,make_base_factory,get_task,load_skill_agent,MACROS,MACRO_INDEX
torch.set_num_threads(1)
env=TaskEnv(make_base_factory('mock',privileged=True,action_repeat=8),expert=Expert(seed=611))
agent=load_skill_agent('/home/nxz/mc_work/submission_frozen_20261209/weights/best.pt')
task=copy.deepcopy(get_task('wood'));task.horizon=3000;task.stop_on_success=False
obs=env.reset(task,33001);agent.reset();agent.mem=env.mem
try:
    for i in range(24):
        label=env.expert_action()
        assert 0<=label<len(MACROS)
        assert obs['vec'].shape==(61,)
        assert set(obs)=={'vec','pov','mask'}
        agent._observe_safety(env.state)
        name=agent._learned_wood_action({'pov':obs['pov']},env.state)
        action=label if i%3==0 else MACRO_INDEX[name]
        agent.pending=MACROS[action]
        obs,_,done,_=env.step(action)
        if done:break
    print('WOOD_COLLECTION_SMOKE_OK',i+1,'steps; standard-only 61-column student inputs')
finally:env.close()
