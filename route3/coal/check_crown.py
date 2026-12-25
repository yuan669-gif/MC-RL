"""Sample adjacent leaves and landing scale at the archived canopy spawn."""
import sys,subprocess,json
import numpy as np
from return_home import HERE,guard,run,torch

def spawn(seed,action_repeat,strip_reward,resolution):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero.handlers import AgentStartPlacement
    with (HERE/'wood01'/str(seed)/'trace.jsonl').open() as f:
        s=json.loads(next(f))['state']
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [AgentStartPlacement(**{k:s[k] for k in ('x','y','z','pitch','yaw')})]
    return SurviveDayWrapper(Field(world_seed=seed,resolution=resolution).make(),
                             action_repeat=action_repeat,strip_reward=strip_reward,
                             max_episode_steps=24000)

class Survey:
    ate=False
    def advance(self,t,s,placed):
        self.phase='explore'
        self.events=[]
        self.limits={}
        return 'explore' if t<150 else 'end'
    def act(self,obs,env,t,s):
        a=env.action_space.no_op()
        p=t%40
        a.update(sneak=1,camera=np.array([np.clip((57 if 0<=p<14 and t<120 else 90)-s['pitch'],-30,30),
                                         30 if t in (40,41,42,80,81,82) else 0],np.float32),
                 attack=int(t<120 and 6<=p<13),jump=int(p==20))
        return a,'inspect',{}

if __name__=='__main__':
    folder=HERE/'sceneSurvey02'
    folder.mkdir(exist_ok=True)
    if '--worker' in sys.argv:
        torch.set_num_threads(1)
        run(149,Survey,folder,spawn)
    else:
        guard()
        print('START 149',flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker'],check=True)
        guard()
        print('CLOSED 149',flush=True)
