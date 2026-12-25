import json,sys
from pathlib import Path
from collections import Counter
base=Path(__file__).parent/'native_128'
for name in sys.argv[1:] or ('mine_teacher01','mine_stairs01'):
    for path in sorted((base/name).glob('*/result.json')):
        result=json.loads(path.read_text())
        rows=[json.loads(x) for x in path.with_name('trace.jsonl').read_text().splitlines()]
        actions=Counter(x['action'] for x in rows)
        print(name,result['seed'],result['marks'],'yaw',sum(n for k,n in actions.items() if k.startswith('yaw')),
              'depth',round(max(x.get('depth',0) for x in rows),2),'min hp',min(x.get('hp',20) for x in rows),
              'modes',dict(Counter(x.get('mode') for x in rows)),'swings',dict(Counter((x.get('ray') or {}).get('type') for x in rows if x['action']=='chop')),
              'max stones',max(x['stone'] for x in rows),'end',rows[-1]['hand'] if 'hand' in rows[-1] else '-')
