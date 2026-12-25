from pathlib import Path
import json,collections
d=collections.defaultdict(collections.Counter)
for f in Path('route3').glob('teacher18*/*/trace.jsonl'):
 for line in f.open():
    r=json.loads(line);v=r['detail'] or {}
    if v.get('target') is None:continue
    d[str(v.get('wood_action'))][r['macro']]+=1
print(d)

