"""Isolated map survey only. Never count this supplied pick as a survival result."""
import argparse
import subprocess
import sys
from return_home import Probe, HERE, run, guard, torch

def equipment_fixture(seed,action_repeat,strip_reward,resolution):
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero.handlers import SimpleInventoryAgentStart
    class Field(SurviveDayEnvSpec):
        def create_agent_start(self):
            return [SimpleInventoryAgentStart([dict(type='wooden_pickaxe',quantity=1),
                                               dict(type='stick',quantity=1)])]
    return SurviveDayWrapper(Field(seed,resolution=resolution).make(),
                             action_repeat=action_repeat,strip_reward=strip_reward)

class Site(Probe):
    def advance(self,t,s,placed):
        if t==0:
            assert s['wooden_pickaxe']==s['stick']==1 and not s['coal'] and not s['torch']
            self.phase='mine'
            self.mine_start=0
        if t>=1800 or self.failed:
            self.reason=self.failed or 'site_timeout'
            return 'end'
        return super().advance(t,s,placed)

    def summary(self,t,s):
        return dict(super().summary(t,s),fixture='one_pick_one_stick',official=False)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('seeds',nargs='+',type=int)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--folder',default='sites01')
    args=parser.parse_args()
    assert args.folder.isalnum()
    folder=HERE/args.folder
    folder.mkdir(exist_ok=True)
    if args.worker:
        torch.set_num_threads(2)
        return run(args.seeds[0],Site,folder,equipment_fixture)
    for seed in args.seeds:
        guard()
        print('START',seed,flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,str(seed),
                        '--worker','--folder',args.folder],check=True)
        guard()
        print('CLOSED',seed,flush=True)
if __name__=='__main__':main()
