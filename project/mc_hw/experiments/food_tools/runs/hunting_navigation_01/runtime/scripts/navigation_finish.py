from pathlib import Path
import sys,json,hashlib,torch
r=Path(sys.argv[1]);m=json.loads((r/'experiment.json').read_text());assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in m['final_hashes'].items());a=torch.load(r/'weights/previous.pt',map_location='cpu');b=torch.load(r/'weights/navigation.pt',map_location='cpu');assert all(torch.equal(v,b['state_dict'][k]) for k,v in a['state_dict'].items());assert all(torch.equal(v,b['verifier_state_dict'][k]) for k,v in a['verifier_state_dict'].items());summary=dict(adopted=False,perception_weights_unchanged=True,final_unchanged=True,recover_horizontal=m['recover_horizontal'])
for group in ['evaluation','baseline_evaluation','distractor_evaluation','baseline_distractor_evaluation']:
 rows=json.loads((r/group/'results.json').read_text());summary[group]=dict(episodes=len(rows),successes=sum(x['meat_gain']>0 for x in rows),meat=sum(x['meat_gain'] for x in rows))
for group in ['natural_evaluation','baseline_natural_evaluation']:
 rows=json.loads((r/group/'report.json').read_text())['episodes'];summary[group]=dict(episodes=len(rows),tools_complete=sum(x['tools_complete'] for x in rows),hunting_entered=sum(x['food_stage_entered'] for x in rows),meat_obtained=sum(x['meat_gained']>0 for x in rows),eating_confirmed=sum(x['food_restored']>0 for x in rows),search_relocations=sum(x.get('search_relocations',0) for x in rows))
(r/'summary.json').write_text(json.dumps(summary,indent=2));(r/'status.txt').write_text('COMPLETE_NAVIGATION_DIAGNOSTICS');print(summary,flush=True)
