from review_active import BASE, audit, read
import csv

out=BASE/'hunt05/recover'
cfg=read(out/'config.json')
assert cfg['seeds']==[11,23,47,83,149,211,307,401,503,607] and cfg['area_multiplier']==1
assert cfg['hashes']['native_128/hunt04/best.pt']=='0f901ae662939b9b0083fc96e1aef0335f715ebf77476918d76be5fc235a2ad2'
assert cfg['hashes']['native_128/hunt05/best.pt']=='59394ee261a663af679c0cc7566eb0f92c562bbc383ca1397945ea8c255d7a8d'
audit('close',out)
import json
from collections import Counter
stats=Counter()
for seed in cfg['seeds']:
    p=out/str(seed)
    old=read(BASE/'hunt05/course'/str(seed)/'result.json')
    now=read(p/'result.json')
    rows=list(map(json.loads,(p/'trace.jsonl').read_text().splitlines()))
    for r in rows:
        if r['action'] in ('track_pink','hold_track','wolf_observe'):
            assert not r['motion'].get('attack')
            if r['motion'].get('forward'):
                assert r['action']=='track_pink' and r['pink_step'] and not r['wolf_boxes'] and r['walk_ticks']==2
        if r.get('edge_guard'):assert r['motion']['sneak'] and not r['motion']['jump']
        if r['action']=='collect_pass':
            assert not r['motion'].get('attack') and not r['wolf_boxes']
    data=dict(horse=sum(r['horse_reject'] for r in rows),pickup=now['actions'].get('collect_pass',0),
              step=sum(bool(r.get('pink_step')) for r in rows),guard=sum(bool(r.get('edge_guard')) for r in rows),turn=now['actions'].get('edge_turn',0),
              zone=sum(r['zone_reject'] for r in rows),exit_zone=now['actions'].get('leave_miss_zone',0),
              bark=sum(len(r['bark_boxes']) for r in rows),cross=sum(r['cross_reject'] for r in rows),
              pink=now['actions'].get('track_pink',0),leave=now['actions'].get('wolf_leave',0),
              before=len(old['attempts']),after=len(now['attempts']),flash=now['feedback'].get('flash',0))
    stats.update(data)
    print(seed,now['ticks'],now['meat'],data)
print(stats)
