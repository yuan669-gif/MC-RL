import json,hashlib,sys
from pathlib import Path
r=Path(sys.argv[1]);m=json.loads((r/'experiment.json').read_text());f=Path(m['adopted_checkpoint']).parent;assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest()==h for name,h in m['final_hashes'].items());assert all(hashlib.sha256((f/name).read_bytes()).hexdigest()==h for name,h in m['frozen_weight_hashes'].items());summary=dict(automatically_adopted=False,selected_solution_unchanged=True,final_unchanged=True,controlled_scenarios=True)
for group in ['evaluation','selected_evaluation','distractor_evaluation','selected_distractor_evaluation','fresh_evaluation','selected_fresh_evaluation']:
 rows=json.loads((r/group/'results.json').read_text());summary[group]=dict(episodes=len(rows),successes=sum(x['meat_gain']>0 for x in rows),meat=sum(x['meat_gain'] for x in rows),ticks=sum(x['ticks'] for x in rows),attacks=sum(x['attacks'] for x in rows),not_ready_attacks=sum(x['out_of_reach_attacks'] for x in rows))
(r/'summary.json').write_text(json.dumps(summary,indent=2));(r/'status.txt').write_text('COMPLETE_CONTINUATION_COMPARISON');print(summary,flush=True)
