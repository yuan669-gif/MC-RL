"""Quantify known-color diagnostic scene, not a general Minecraft classifier."""
from pathlib import Path
import json
import numpy as np
from check_crosshair_alignment import RayBase
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
out=ROOT/'diagnostics/crosshair_alignment_20261210/controlled'
rows=[json.loads(x) for x in (out/'records.jsonl').read_text().splitlines()]
manifest=json.loads((out/'manifest.json').read_text());frames=np.load(out/'frames.npz')['frames']
assert len(rows)==len(frames)
reference={}
for i in manifest['selected']:
    r=rows[i];ray=r['full_ray'] or {}
    if r['phase'].startswith('column_') or r['phase']=='pitch_45':
        reference[ray['type']]=frames[i,31:33,31:33].mean((0,1))
names=list(reference);palette=np.stack([reference[n] for n in names])
means=frames[:,31:33,31:33].mean((1,2))
dist=((means[:,None]-palette[None])**2).sum(-1)**.5
prediction=np.array(names)[dist.argmin(-1)]
actual=np.array([(r['full_ray'] or {}).get('type','none') for r in rows])
held=[]
for i in manifest['selected']:
    r=rows[i];held.append(dict(tick=r['tick'],phase=r['phase'],ray=actual[i],pixel_class=prediction[i],
        center_rgb=means[i].tolist(),distance_to_reference=float(dist[i].min()),
        legacy_ray_array=RayBase().from_hero(r['raw']).tolist()))
lag=[]
for shift in range(-3,4):
    # Exclude high color error and boundary blending; these prototype checks
    # can diagnose this known wall only, not certify texture semantics in nature.
    ids=[i for i in range(len(rows)) if 0<=i+shift<len(rows) and actual[i] in names and dist[i+shift].min()<45]
    lag.append(dict(rgb_offset_ticks=shift,samples=len(ids),matches=sum(actual[i]==prediction[i+shift] for i in ids)))
turns=[]
for i,r in enumerate(rows):
    cam=r['action'].get('camera',[0,0])
    if np.linalg.norm(cam)>0:
        turns.append(dict(tick=r['tick'],phase=r['phase'],yaw=r['state']['yaw'],pitch=r['state']['pitch'],
            ray=actual[i],pixel_class=prediction[i],rgb_error=float(dist[i].min()),
            next_ray=actual[min(i+1,len(rows)-1)],next_pixel_class=prediction[min(i+1,len(rows)-1)]))
report=dict(reference_rgb={k:v.tolist() for k,v in reference.items()},static_holds=held,lag_diagnostic=lag,turn_steps=turns,
    caveat='Simple color prototypes are diagnostic for the known wall only. Boundary pixels can blend; this is not a universal segmentation metric.',
    legacy_field_note='The initial controlled records legacy_ray field was invalid because extract requires priv_grid and this scene intentionally only has priv_ray. Here legacy_ray_array is correctly re-evaluated directly from each saved raw JSON using the original handler; full_ray/RGB/pose were unaffected.')
(out/'analysis.json').write_text(json.dumps(report,indent=2))
print('STATIC_HOLDS',json.dumps(held),flush=True)
print('LAG_DIAGNOSTIC',json.dumps(lag),flush=True)
print('TURN_STEPS',json.dumps(turns),flush=True)
