"""Natural spawns, fourth teacher only. Never change the official evaluation env."""
import json,sys,subprocess
import mine_teacher as base
from mine_entry import Entry,check,BLOCK_CODES,CODE_NAMES
from run_wood_navigation import guard
NEW=tuple(range(76034,76039))
OUT=base.HERE/'native_128/mine_collect04'

if __name__=='__main__':
    check()
    assert not set(NEW).intersection(base.EVAL_SEEDS)
    if '--worker' in sys.argv:
        seed=int(sys.argv[-1])
        assert seed in NEW
        base.SEEDS=NEW
        BLOCK_CODES.update(hardened_clay=10,stained_hardened_clay=10,
                           tallgrass=11,double_plant=11,red_flower=11,yellow_flower=11)
        CODE_NAMES.update({10:'terracotta',11:'plant'})
        base.pilot(seed,Entry,OUT,2600)
    else:
        OUT.mkdir(exist_ok=True)
        results={}
        for seed in NEW:
            path=OUT/str(seed)/'result.json'
            if not path.exists():
                guard()
                print('START',seed,flush=True)
                subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,'--worker',str(seed)],check=True)
                guard()
                print('CLOSED',seed,flush=True)
            results[seed]=json.loads(path.read_text())['marks']
        (OUT/'summary.json').write_text(json.dumps(results,indent=2))
        print('SUMMARY',results)
