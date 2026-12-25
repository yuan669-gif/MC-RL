from pathlib import Path
import sys,json,hashlib
r=Path(sys.argv[1]);m=json.loads((r/'experiment.json').read_text());assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in m['final_hashes'].items());rows=json.loads((r/'natural_evaluation/report.json').read_text())['episodes'];summary=dict(adopted=False,final_unchanged=True,natural_episodes=len(rows),natural_tools_complete=sum(x['tools_complete'] for x in rows),natural_meat_obtained=sum(x['meat_gained']>0 for x in rows),natural_eating_confirmed=sum(x['food_restored']>0 for x in rows),motion_resets=sum(x['motion_resets'] for x in rows),upward_target_resets=sum(x['upward_target_resets'] for x in rows),fresh_natural=[x for x in rows if x['seed'] in m['natural_evaluation_fresh_worlds']])
for group in ['evaluation','distractor_evaluation']:
 data=json.loads((r/group/'results.json').read_text());summary[group]=dict(episodes=len(data),successes=sum(x['meat_gain']>0 for x in data))
(r/'summary.json').write_text(json.dumps(summary,indent=2));(r/'status.txt').write_text('COMPLETE_GROUND_NATURAL_DIAGNOSTICS');print(summary,flush=True)
