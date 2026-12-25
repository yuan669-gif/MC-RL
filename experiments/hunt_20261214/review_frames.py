"""Manually reviewed development frames, indexed by pre-action tick."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
# Labels cover the visible feature only. They are not entity or hit telemetry.
SCENES = {
    'field_01/8520': {'hill':[76,256], 'grass':[464,892], 'yellow_flower':[1044]},
    'field_01/8521': {'pink_flower_edge':[292], 'grass_bank':[736],
                      'river_bank':[1100,1116], 'sand':[1196]},
    'field_01/8522': {'birch':[208,224,240,256,280,296]},
    'pilot_08/Sheep': {'sheep_close':[72,88,100], 'sheep_red':[104,108],
                       'sheep_retreat':[120,128,136,144,152,160]},
    'pilot_09/Sheep': {'sheep_close':[84,228,240,248,360], 'sheep_red':[252],
                       'sheep_retreat':[260,268,284,304,324,340], 'sheep_distant':[420]},
}


def collect():
    for case, labels in SCENES.items():
        path = HERE/case
        rows = {row['tick']:row for row in map(json.loads,(path/'trace.jsonl').read_text().splitlines())}
        with np.load(path/'frames.npz') as archive:
            ids = {int(tick):i for i,tick in enumerate(archive['ticks'])}
        notes = {t:label for label,ticks in labels.items() for t in ticks}
        assert len(notes)==sum(map(len,labels.values()))
        assert {t for t,r in rows.items() if r['action']=='attempt'} <= set(notes)
        for tick,label in sorted(notes.items()):
            row = rows[tick]
            yield dict(split='development',case=case,tick=tick,frame_index=ids[tick],
                       feature=label,action=row['action'],seen=row['seen'],
                       confidence=round(row['confidence'],5),confirmed=row['confirmed'])


if __name__=='__main__':
    records = list(collect())
    with (HERE/'review_frames.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(len(records),'reviewed frames')
