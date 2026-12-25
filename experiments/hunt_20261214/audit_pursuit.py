"""Check the actual decision traces and summarize each independent diagnostic."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def check_case(path):
    result = json.loads((path/'result.json').read_text())
    rows = [json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
    with np.load(path/'frames.npz') as saved:
        assert [r['tick'] for r in rows] == list(saved['ticks']) == list(range(0,result['ticks'],4))
        assert saved['frames'].shape == (len(rows),64,64,3)
    attempts = [r for r in rows if r['action']=='attempt']
    assert all(r['confirmed'] and r['seen'] and r['ready'] for r in attempts)
    assert all(b['tick']-a['tick']>=16 for a,b in zip(attempts,attempts[1:]))
    assert result['standard_only'] and result['supplied_sword']
    assert result['flat'] == result['supplied_animal']
    assert sum(result['actions'].values()) == len(rows)
    return dict(run=path.parent.name, case=path.name, ticks=result['ticks'], decisions=len(rows),
                seen=sum(r['seen'] for r in rows), confirmed=sum(r['confirmed'] for r in rows),
                brake=result['actions'].get('brake',0), attempts=len(attempts),
                meat=sum(result['meat'].values()), items=','.join(result['meat']))


def main():
    results = []
    for folder in sys.argv[1:]:
        path = HERE/folder
        config = path/'config.json'
        if config.exists():
            cfg = json.loads(config.read_text())
            for name, digest in cfg['files'].items():
                assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
            names = list(map(str,cfg['seeds']))
        else:
            names = ['Cow','Pig','Sheep']
        for name in names:
            results.append(check_case(path/name))
    with (HERE/'pursuit_results.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__=='__main__':
    main()
