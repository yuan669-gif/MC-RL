from pathlib import Path
import sys,json,hashlib,torch
r=Path(sys.argv[1]);m=json.loads((r/'experiment.json').read_text());assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in m['final_hashes'].items());base=torch.load(r/'baseline/detector.pt',map_location='cpu');new=torch.load(r/'training/model.pt',map_location='cpu');assert all(torch.equal(v,new['state_dict'][k]) for k,v in base['state_dict'].items());summary=dict(adopted=False,detector_weights_unchanged=True,final_unchanged=True,verifier=json.loads((r/'training/result.json').read_text()),pilot_small_curated_dataset=True)
for group in ['evaluation','baseline_evaluation','distractor_evaluation','baseline_distractor_evaluation']:
 rows=json.loads((r/group/'results.json').read_text());summary[group]=dict(episodes=len(rows),successes=sum(x['meat_gain']>0 for x in rows),meat=sum(x['meat_gain'] for x in rows))
for group in ['natural_evaluation','baseline_natural_evaluation']:
 rows=json.loads((r/group/'report.json').read_text())['episodes'];summary[group]=dict(episodes=len(rows),tools_complete=sum(x['tools_complete'] for x in rows),meat_obtained=sum(x['meat_gained']>0 for x in rows),eating_confirmed=sum(x['food_restored']>0 for x in rows))
(r/'summary.json').write_text(json.dumps(summary,indent=2));(r/'status.txt').write_text('COMPLETE_CANDIDATE_VERIFIER_DIAGNOSTICS');print(summary,flush=True)
