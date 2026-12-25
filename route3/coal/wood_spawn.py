"""Paired wood-only test with identical initial poses to the wood01 diagnostics."""
import argparse,json,random,subprocess,sys
import numpy as np
from return_home import Probe, HERE, torch, guard, run
from check_crown import spawn

class Wood(Probe):
    def advance(self,t,s,placed):
        p=super().advance(t,s,placed)
        return p if p in ('explore','wood') else 'end'

    def summary(self,t,s):
        return dict(super().summary(t,s),fixture='wood01_spawn',official=False)


class ThroughTools(Wood):
    def advance(self,t,s,placed):
        p=Probe.advance(self,t,s,placed)
        return p if p in ('explore','wood','craft','tools') else 'end'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[149,607,83,211,401,307,503,11,47])
    p.add_argument('--worker',type=int)
    p.add_argument('--tools',action='store_true')
    a=p.parse_args()
    assert a.folder.isalnum() and a.folder.startswith('paired')
    out=HERE/a.folder
    out.mkdir(exist_ok=True)
    if a.worker:
        torch.set_num_threads(2)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        return run(a.worker,ThroughTools if a.tools else Wood,out,spawn)
    for seed in a.seeds:
        guard()
        if (out/str(seed)/'result.json').exists():continue
        print('START',seed,flush=True)
        subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--folder',a.folder,
                        '--worker',str(seed)]+(['--tools'] if a.tools else []),check=True)
        guard()
        print('CLOSED',seed,flush=True)

if __name__=='__main__':main()
