"""Prove logging does not query/mutate the expert twice or alter transitions."""
import copy,json,sys
import numpy as np
from collect_wood_audited import Expert,TaskEnv,make_base_factory,get_task,BaseObserver,query,memory,digest
task=copy.deepcopy(get_task('wood'));task.horizon=1000;task.stop_on_success=False
a=TaskEnv(make_base_factory('mock',privileged=True,action_repeat=8),expert=Expert(seed=812))
b=TaskEnv(lambda seed:BaseObserver(make_base_factory('mock',privileged=True,action_repeat=8)(seed)),expert=Expert(seed=812))
try:
    oa=a.reset(task,33401);ob=b.reset(task,33401)
    for i in range(32):
        np.testing.assert_array_equal(oa['pov'],ob['pov'])
        np.testing.assert_array_equal(oa['vec'],ob['vec'])
        expected=a.expert_action();actual,events=query(b)
        assert expected==actual and memory(a.expert)==memory(b.expert)
        assert json.dumps(a.expert.rng.bit_generator.state)==json.dumps(b.expert.rng.bit_generator.state)
        assert events and sys.gettrace() is None
        b.base.steps=[]
        oa,_,da,_=a.step(expected);ob,_,db,_=b.step(actual)
        assert da==db and digest(ob['pov'])==b.base.steps[-1]['pov_sha256']
        if da:break
    print('AUDIT_EQUIVALENCE_OK',i+1,'decisions; actions/memory/RNG/transitions identical')
finally:a.close();b.close()
