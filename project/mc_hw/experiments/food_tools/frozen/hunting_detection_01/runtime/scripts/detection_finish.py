import json,sys,hashlib
from pathlib import Path
r=Path(sys.argv[1]);meta=json.loads((r/'experiment.json').read_text());assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in meta['final_hashes'].items());summary=dict(adopted=False,controlled_scenarios=True,final_unchanged=True)
for group in ['evaluation','baseline_evaluation','mask_evaluation','distractor_evaluation','baseline_distractor_evaluation','mask_distractor_evaluation']:
 rows=json.loads((r/group/'results.json').read_text());summary[group]=dict(episodes=len(rows),successes=sum(x['meat_gain']>0 for x in rows),meat=sum(x['meat_gain'] for x in rows),attacks=sum(x['attacks'] for x in rows),not_ready_attacks=sum(x['out_of_reach_attacks'] for x in rows))
(r/'summary.json').write_text(json.dumps(summary,indent=2));(r/'status.txt').write_text('COMPLETE_DETECTION_DIAGNOSTICS');print(summary,flush=True)
