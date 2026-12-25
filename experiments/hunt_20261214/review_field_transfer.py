"""Audit the six runs after the last Minecraft process exits. Windows Python + NumPy/Pillow."""
import csv
import hashlib
import json
import math
from pathlib import Path

import review_field_native as prior

OUT = prior.HERE / 'native_128' / 'field_02'
PREV = OUT.parent / 'field_01'
LOG = prior.HERE.parents[1]/'logs/transfer_field_02.log'


def summarize(seed):
    result = prior.check(seed)
    before = prior.trace(PREV/str(seed))
    current = prior.trace(OUT/str(seed))
    cfg = json.loads((OUT/str(seed)/'result.json').read_text())
    assert (cfg['threshold'],cfg['alpha']) == (.45,.18)
    result['same_spawn'] = all(current[0][k]==before[0][k] for k in ('xyz','pitch','yaw'))
    flat = lambda r: (r['xyz'][0],r['xyz'][2])
    result['spawn_shift'] = round(math.dist(flat(before[0]),flat(current[0])),2)
    result['group'] = 'repeat'
    shifts = [i for i,r in enumerate(current) if r.get('timeout')]
    moves = []
    for i in shifts:
        first = current[i]
        assert first['idle_ticks'] >= prior.CFG['timeout']
        j = i+1
        while j<len(current) and current[j].get('suppressed'):
            assert current[j]['action'] in ('retreat','avoid','shift_turn','shift_walk','stop')
            j += 1
        assert (j-i)*4<=prior.CFG['shift_ticks']
        end = current[min(j,len(current)-1)]
        dist = math.dist(flat(first),flat(end))
        moves.append(dict(seed=seed,tick=first['tick'],duration=(j-i)*4,meters=round(dist,3),
                          reached=dist>=prior.CFG['shift_blocks'],next_action=end['action'] if j<len(current) else 'end'))
    result['shifts'] = len(moves)
    result['reached'] = sum(m['reached'] for m in moves)
    result['shift_ticks'] = sum(m['duration'] for m in moves)
    result['max_idle'] = max(r.get('idle_ticks',0) for r in current)
    assert result['max_idle']<=prior.CFG['timeout']
    return result,moves


def write(name,rows):
    if rows:
        with (OUT/name).open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def main():
    prior.OUT = OUT
    prior.CFG = cfg = json.loads((OUT/'config.json').read_text())
    seeds = cfg['old']+cfg['new']
    for p,h in cfg['files'].items():
        assert hashlib.sha256((prior.HERE.parents[1]/p).read_bytes()).hexdigest()==h
    events = [line.split()[:2] for line in LOG.read_text().splitlines()
              if line.startswith(('START ','CLOSED ','RESULT '))]
    assert events == [[e,str(seed)] for seed in seeds for e in ('START','RESULT','CLOSED')]
    summaries,moves = [],[]
    for seed in seeds:
        row,actions = summarize(seed)
        summaries.append(row)
        moves.extend(actions)
        print(seed,row['end'],row['ticks'],row['items'],row['attempts'],row['aim_ticks'],
              row['shifts'],row['reached'],row['spawn_shift'])
    write('summary.csv',summaries)
    write('shifts.csv',moves)
    print('VERIFIED',sum(s['decisions'] for s in summaries),'decisions',len(moves),'shifts')


if __name__=='__main__':
    main()
