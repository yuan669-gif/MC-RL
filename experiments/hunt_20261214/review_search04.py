from review_active import BASE, audit, read
import csv

out=BASE/'hunt04/course_search'
cfg=read(out/'config.json')
assert cfg['seeds']==[11,23,47,83,149,211,307,401,503,607] and cfg['area_multiplier']==1
assert cfg['hashes']['native_128/hunt04/best.pt']=='0f901ae662939b9b0083fc96e1aef0335f715ebf77476918d76be5fc235a2ad2'
audit('close',out)
import json
from collections import Counter
stats=Counter()
for seed in cfg['seeds']:
    p=out/str(seed)
    old=read(out.parent/'course_bark'/str(seed)/'result.json')
    now=read(p/'result.json')
    rows=list(map(json.loads,(p/'trace.jsonl').read_text().splitlines()))
    for r in rows:
        if r['action'] in ('track_pink','hold_track','wolf_observe'):
            assert not r['motion'].get('attack') and not r['motion'].get('forward')
        if r['action']=='search_track':
            assert not r['motion'].get('attack') and not r['wolf_boxes'] and 0<r['memory_age']<=20
    data=dict(search=now['actions'].get('search_track',0),relink=sum(bool(r.get('relinked')) for r in rows),
              survey=now['actions'].get('survey',0),prior_survey=old['actions'].get('survey',0),
              explore=now['actions'].get('explore',0),prior_explore=old['actions'].get('explore',0),
              bark=sum(len(r['bark_boxes']) for r in rows),cross=sum(r['cross_reject'] for r in rows),
              pink=now['actions'].get('track_pink',0),leave=now['actions'].get('wolf_leave',0),
              before=len(old['attempts']),after=len(now['attempts']),flash=now['feedback'].get('flash',0))
    stats.update(data)
    print(seed,now['ticks'],now['meat'],data)
print(stats)
