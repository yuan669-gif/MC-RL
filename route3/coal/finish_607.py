"""One-off two-game finish for arms01. Invoke from run_map_test.py."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'arms01'
sys.path.insert(0, str(ROOT))
from run_wood_navigation import guard


def main():
    guard()
    if shutil.disk_usage(ROOT).free < 6*2**30:
        raise RuntimeError('Low D drive space')
    meta = json.loads((OUT/'manifest.json').read_text())
    pending = [(s,a) for s in meta['seeds'] for a in meta['arms']
               if not (OUT/a/str(s)/'result.json').exists()]
    assert set(pending) == {(607,'bc'),(607,'dapg')}, pending
    bc = OUT/'bc/607'
    if bc.exists():
        assert {p.name for p in bc.iterdir()} <= {'trace.jsonl'}
        bc.rename(OUT/'interrupted_bc607')
    assert not (OUT/'dapg/607').exists()
    jobs = {}
    try:
        for arm in ('bc','dapg'):
            if arm=='dapg':
                # Let the first JVM bind its own port before creating another.
                until=time.monotonic()+200
                while not (bc/'trace.jsonl').exists() and jobs['bc'].poll() is None and time.monotonic()<until:
                    time.sleep(2)
                if not (bc/'trace.jsonl').exists():
                    raise RuntimeError('First game failed to start')
            print('START 607',arm,flush=True)
            with (ROOT/'logs'/('pair607_'+arm+'.log')).open('xb') as f:
                jobs[arm]=subprocess.Popen(['xvfb-run','-a',sys.executable,'-B','-u',
                    str(HERE/'run_arms.py'),'--folder','arms01','--arm',arm,'--worker','607'],
                    stdout=f,stderr=subprocess.STDOUT)
        while jobs:
            for arm,proc in list(jobs.items()):
                if proc.poll() is None:
                    continue
                del jobs[arm]
                if proc.returncode:
                    raise RuntimeError((arm,proc.returncode))
                rec=json.loads((OUT/arm/'607/result.json').read_text())
                assert rec['done'] and rec['version_sha']==meta['version_sha']
                print('CLOSED 607',arm,flush=True)
            if jobs:
                time.sleep(2)
    finally:
        for proc in jobs.values():
            proc.wait()
        guard()
        subprocess.run([sys.executable,'-B',str(HERE/'report_arms.py'),str(OUT)],check=True)
    assert len(json.loads((OUT/'summary.json').read_text())['rows'])==30
    print('COMPLETE 30',flush=True)


if __name__=='__main__':
    main()
