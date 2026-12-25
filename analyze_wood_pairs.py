"""Verify paired sensor samples; no random row split and no model fitting."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from wood_sensor_schema import spatial_targets
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=ROOT/'diagnostics/wood_pairs_20261210')
out=parser.parse_args().out
assert (out/'complete.json').exists(),'Collection is not complete'
report=[];export=[]
for folder in sorted(out.iterdir()):
    if not folder.is_dir() or not (folder/'frames.npz').exists():continue
    rows=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()]
    with np.load(folder/'frames.npz') as d:frames=d['pov'];selected=d['selected']
    assert len(rows)==len(frames)
    for i,row in enumerate(rows):assert row['frame_sha256']==hashlib.sha256(frames[i].tobytes()).hexdigest()
    samples=[];center=[]
    for i in selected:
        r=rows[int(i)];meta=r['metadata'];assert r['phase']=='scan_settle'
        # Verify an actual eight-tick stationary settle followed the last aim.
        window=rows[max(0,int(i)-7):int(i)+1]
        assert len(window)==8 and all(x['phase']=='scan_settle' for x in window)
        assert all(x['metadata']==meta for x in window)
        assert max(np.linalg.norm(np.array([w['state'][k] for k in ('x','y','z')])-np.array([r['state'][k] for k in ('x','y','z')])) for w in window)<.03
        assert all(x['target_block']==r['target_block'] for x in window)
        assert r['same_target']==(r['target_block'] is not None and r['hit_block']==r['target_block'])
        assert r['spatial_targets']==spatial_targets(r['full_ray'],True)
        item=dict(seed=int(folder.name),row=int(i),target_block=r['target_block'],same_target=r['same_target'],
            metadata=meta,targets=r['spatial_targets'],full_ray=r['full_ray'],frame_sha256=r['frame_sha256'])
        samples.append(item);export.append(item)
        if meta['yaw_offset']==0 and meta['pitch_offset']==0:center.append(item)
    result=json.loads((folder/'result.json').read_text())
    summary=dict(seed=int(folder.name),reason=result['reason'],target_block=result['target_block'],
        selected_samples=len(samples),center_cases=center,
        counts={k:dict(Counter(str(r['targets'][k]) for r in samples)) for k in ('center_log','log_reachable','joint_choppable')},
        same_target_count=sum(r['same_target'] for r in samples),
        same_target_near_far_pair={r['targets']['log_reachable'] for r in center if r['same_target']} >= {0,1},
        unique_selected_images=len({r['frame_sha256'] for r in samples}))
    report.append(summary)
    print('PAIRED_DATA_RESULT',json.dumps(summary),flush=True)
data=dict(episodes=report,selected_total=len(export),near_far_maps=sum(r['same_target_near_far_pair'] for r in report),
    counts={key:dict(Counter(str(r['targets'][key]) for r in export)) for key in ('center_log','log_reachable','joint_choppable')},training=False,
    note='Selected frames settle for 8 ticks; all rows remain in records. Same target block belongs to one map; never split by random frames. This small cohort diagnoses coverage, not final generalization.')
(out/'analysis.json').write_text(json.dumps(data,indent=2));(out/'selected_index.json').write_text(json.dumps(export,indent=2))
