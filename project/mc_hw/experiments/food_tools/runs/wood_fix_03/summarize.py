from pathlib import Path
import json
r=Path(__file__).parent;rows=[]
for part in ('development','validation'):
 prev=json.loads((r.parent/'wood_fix_02'/part/'report.json').read_text())['episodes']
 now=json.loads((r/part/'report.json').read_text())['episodes']
 for before,after in zip(sorted(prev,key=lambda e:e['seed']),sorted(now,key=lambda e:e['seed'])):
  def metrics(e):
   t=e['skill_diagnostics']['tools']
   return {'logs':t['collected'].get('log',0),'sword':t['collected'].get('wooden_sword',0),'pickaxe':t['collected'].get('wooden_pickaxe',0),'day_threshold':e['passed_day_threshold'],'ticks':e['survival_steps']}
  rows.append({'seed':after['seed'],'before':metrics(before),'after':metrics(after)})
(r/'comparison.json').write_text(json.dumps({'note':'same six development/retest seeds; no claim of independent validation','episodes':rows},indent=2))
print('COMPARISON',json.dumps(rows),flush=True)
