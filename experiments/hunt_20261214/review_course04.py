from review_active import BASE, audit, read
import csv

out=BASE/'hunt04/course'
cfg=read(out/'config.json')
assert cfg['seeds']==[11,23,47,83,149,211,307,401,503,607] and cfg['area_multiplier']==1
assert cfg['hashes']['native_128/hunt04/best.pt']=='0f901ae662939b9b0083fc96e1aef0335f715ebf77476918d76be5fc235a2ad2'
audit('close',out)
with (out/'summary.csv').open() as f:
    for row in csv.DictReader(f):
        print(*(row[k] for k in 'seed end items seen swings flashes look_again wolf_observe wolf_leave sky_reject collect_steps items_07 spawn_diff_07'.split()))
