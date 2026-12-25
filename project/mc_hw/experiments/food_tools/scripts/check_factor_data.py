import argparse,json
from pathlib import Path
import numpy as np

def audit(path):
 counts=np.zeros(3,dtype=int);worlds=np.zeros(3,dtype=int);paired=0;rows=[]
 for file in sorted(Path(path).glob('world_*.npz')):
  e=dict(np.load(file));mask=e['range_known'].astype(bool);r=e['range_label'];c=np.array([int((mask&(r==k)).sum()) for k in range(3)]);counts+=c;worlds+=(c>=5)
  # Positive and negative alignment frames in one world, with scripted yaw perturbations.
  pair=bool((e['alignment']==1).sum()>=10 and (e['alignment']==0).sum()>=10 and (e['sampling'][:,1]!=0).sum()>=10);paired+=int(pair);rows.append(dict(world=file.stem,range_counts=c.tolist(),paired_alignment=pair))
 passed=bool(min(counts)>=60 and min(worlds)>=3 and paired>=3)
 return dict(passed=passed,range_counts=counts.tolist(),worlds_with_at_least5_per_class=worlds.tolist(),paired_alignment_worlds=paired,worlds=rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();r=Path(a.run);result={k:audit(r/k) for k in ['train','validation','holdout']};result['passed']=all(v['passed'] for v in result.values());(r/'data_audit.json').write_text(json.dumps(result,indent=2));(r/'data_gate.txt').write_text('PASS' if result['passed'] else 'FAIL');print('DATA_AUDIT',json.dumps(result),flush=True)
if __name__=='__main__':main()
