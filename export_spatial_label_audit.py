"""Export separate known/unknown labels without overwriting old datasets."""
import json
from pathlib import Path
from collections import Counter
from wood_sensor_schema import targets_from_record
ROOT=Path('/mnt/d/2027-1/AI/Assignment2')
out=ROOT/'diagnostics/crosshair_alignment_20261210/separated_targets';out.mkdir(exist_ok=True)
records=[]
for cohort in ('wood_crosshair_data_20261210','wood_crosshair_guided_20261210'):
    for source in sorted((ROOT/'diagnostics'/cohort).glob('*/records.jsonl')):
        for r in map(json.loads,source.read_text().splitlines()):
            ray=r['provenance']['ray']
            old_joint=int(bool(ray and ray['hit']=='block' and ray['type']=='log' and ray['distance']<=4))
            assert targets_from_record(r)['joint_choppable']==old_joint,'Do not reinterpret original joint labels'
            records.append(dict(cohort=cohort,seed=int(source.parent.name),row=r['row'],
                frame_sha256=r['frame_sha256'],**targets_from_record(r)))
(out/'labels.json').write_text(json.dumps(records,indent=2))
summary=dict(schema_revision=2,samples=len(records),counts={key:dict(Counter(str(r[key]) for r in records)) for key in ('center_log','log_reachable','joint_choppable')},
    note='-1 unknown/not applicable. Legacy no-hit rows cannot be reinterpreted as negative material labels; original datasets unchanged. No model fitted.')
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('SEPARATED_TARGETS',json.dumps(summary),flush=True)
