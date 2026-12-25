"""Fetch only selected training shards at the pinned dataset revision, one at a time."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
REV='be74c8480a9c67adcedf44facd58d556e34c08d3'
BASE='https://hf-mirror.com/datasets/OlleOltorp/minecraft-mobs/resolve/'+REV+'/data/'


RAY_REV='d8b3f13e8dbb496b51697d3eb8e2a9090b57246d'
RAY_BASE='https://hf-mirror.com/datasets/shinohararin/minecraft-raytrace/resolve/'+RAY_REV+'/data/'


def fetch(indices,ray=False):
    shards={t['path']:t for t in json.loads((ROOT/('rays.json' if ray else 'shards.json')).read_text())}
    for i in indices:
        name=f'captures-{i:03d}.parquet' if ray else f'train-{i:05d}-of-00035.parquet'
        meta=shards['data/'+name]
        dest=ROOT/name
        if not dest.exists():
            if shutil.disk_usage(ROOT).free<12*1024**3:
                raise RuntimeError('Disk reserve')
            print('fetch',name,flush=True)
            partial=ROOT/(name+'.partial')
            result=subprocess.run(['curl.exe','-fsSL','--connect-timeout','24','--max-time','1400',
                                   '--speed-limit','512','--speed-time','100','--retry','2',
                                   '-o',str(partial),(RAY_BASE if ray else BASE)+name])
            if result.returncode:
                print('unavailable',name,flush=True)
                continue
        else:
            partial=dest
        with partial.open('rb') as f:
            if partial.stat().st_size!=meta['size'] or hashlib.file_digest(f,'sha256').hexdigest()!=meta['lfs']['oid']:
                raise ValueError('Checksum mismatch '+name)
        if partial!=dest:
            partial.rename(dest)
        print('verified',name,flush=True)


if __name__=='__main__':
    fetch([int(i) for i in sys.argv[1:] if i!='--ray'],'--ray' in sys.argv)
