"""Compare only completed attempts, using the same original course deadlines."""
from pathlib import Path
import json
base=Path(__file__).resolve().parent/'native_128'
for seed in (11,23,149,211,401):
    for name in ('joint03','joint04','joint05'):
        path=base/name/str(seed)/'result.json'
        if not path.exists():
            print(seed,name,'pending')
            continue
        r=json.loads(path.read_text())
        times=r['times']
        def by(key,limit):
            value=r['marks']['eat'].get('ate') if key=='ate' else times.get(key)
            return value if value is not None and value<=limit else '-'
        print(seed,name,'dist32',r['marks']['explore'].get('dist32','-'),
              'wood@2400',[by(k,2400) for k in ('log1','log3','log4')],
              'wood late',[times.get(k,'-') for k in ('log1','log3','log4') if times.get(k,0)>2400],
              'wield',by('wield',4200),'meat',by('meat',6000),'ate',by('ate',7200),
              'handoff',r.get('mining_handoff'), 'sprints',r.get('sprint_ticks','-'))
