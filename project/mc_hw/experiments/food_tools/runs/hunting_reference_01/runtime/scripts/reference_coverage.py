import json,numpy as np
from pathlib import Path
import sys
r=Path(sys.argv[1]);report={}
for name in ['train','validation']:
 episodes=[dict(np.load(f)) for f in (r/name).glob('reference_*.npz')];report[name]=dict(episodes=len(episodes),samples=sum(len(e['labels']) for e in episodes),distractor_only=sum(int(np.sum((e['visible']==0)&(e['alt_visible']==1))) for e in episodes),swaps=sum(int(np.sum((e['visible']==1)&(e['alt_visible']==1)&(np.linalg.norm(e['center']-e['alt_center'],axis=1)>.16))) for e in episodes if e['has_alt']))
v=report['validation'];report['passed']=report['train']['episodes']>=6 and v['episodes']>=3 and v['distractor_only']>=8 and v['swaps']>=10;(r/'coverage.json').write_text(json.dumps(report,indent=2));print(report,flush=True);sys.exit(0 if report['passed'] else 2)
