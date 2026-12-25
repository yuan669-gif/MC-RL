import json,re
from pathlib import Path
out=Path('/mnt/d/2027-1/AI/Assignment2/evaluation/frozen_bc_wood_v120_20261209')
report=json.loads((out/'policy.json').read_text());assert report['seeds']==[11,23,47,83,149,211,307,401,503,607];assert len(report['episodes'])==10
rows=[]
for f in sorted(Path('/home/nxz/mc_hw/logs').glob('mc_31*.log')):
 text=f.read_text(errors='replace');seeds=sorted(set(map(int,re.findall(r'DefaultWorldGenerator seed="(\d+)"',text))))
 deaths=[line for line in text.splitlines() if '[Server thread/INFO]: MineRLAgent0 ' in line]
 if seeds:rows.append(dict(file=str(f),seeds=seeds,death_messages=deaths))
(out/'game_log_evidence.json').write_text(json.dumps(rows,indent=2))
pause=json.loads((out/'pause_state.json').read_text());pause.update(status='COMPLETE_SAVED',final_report_written=True,note='Brief process suspension occurred during seed607, followed by successful completion. No training was performed.');(out/'pause_state.json').write_text(json.dumps(pause,indent=2))
print(json.dumps(rows,indent=2))
