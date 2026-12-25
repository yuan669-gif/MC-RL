import json,hashlib,sys
from pathlib import Path
r=Path(sys.argv[1]);meta=json.loads((r/'experiment.json').read_text());assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in meta['final_hashes'].items())
rows=json.loads((r/'evaluation/results.json').read_text());base=json.loads((r/'baseline_evaluation/results.json').read_text());summary=dict(adopted=False,controlled_scenarios=True,mask_successes=sum(x['meat_gain']>0 for x in rows),baseline_successes=sum(x['meat_gain']>0 for x in base),episodes=len(rows),final_unchanged=True);(r/'summary.json').write_text(json.dumps(summary,indent=2));(r/'status.txt').write_text('COMPLETE_MASK_DIAGNOSTICS');print(summary,flush=True)
