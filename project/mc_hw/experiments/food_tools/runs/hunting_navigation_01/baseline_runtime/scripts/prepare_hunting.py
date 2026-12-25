import argparse,json
from pathlib import Path
from mc_rl.hunt_quality import prepare
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--split',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
try:
 report=prepare(a.source,a.out,a.split);result=dict(passed=True,accepted=sum(r['accepted'] for r in report),rejected=sum(not r['accepted'] for r in report))
except RuntimeError as error:result=dict(passed=False,reason=str(error))
(out/'gate.json').write_text(json.dumps(result,indent=2));(out/'gate.txt').write_text('PASS' if result['passed'] else 'FAIL');print('DATA_QUALITY',result,flush=True)
