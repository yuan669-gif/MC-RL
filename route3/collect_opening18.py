"""Run from Windows run_map_test.py. Serial teacher-only collection, no updates."""
from run_open_scan import HERE,ROOT,files,guard,play,read
import sys,os,hashlib,json,shutil,subprocess
from collections import Counter
from student_opening import wrap,export,ACTIONS
EXTRA='--extra' in sys.argv
OUT=HERE/('teacher18b' if EXTRA else 'teacher18')
SEEDS=tuple(range(78107,78113)) if EXTRA else tuple(range(78101,78107))
def config():
    c=read(HERE/'sprint18'/'config.json')
    if c['files']!=files():raise RuntimeError('Controller drift')
    c.update(ticks=1600,stop='teacher1600',seeds=list(SEEDS),batch=OUT.name,
             policy='elastic_four_layered',parallel=1,held_out=list(SEEDS[-2:]),
             adapter=hashlib.sha256((HERE/'student_opening.py').read_bytes()).hexdigest())
    return c

def main():
    if len(sys.argv)>1 and sys.argv[1].isdigit():
        import open_scan
        seed=int(sys.argv[1])
        cfg=read(OUT/'config.json')
        assert seed in SEEDS and cfg==config()
        records=[]
        factory=open_scan.controller
        open_scan.controller=lambda:wrap(factory(),records)
        play(OUT,seed,cfg)
        export(records,OUT/str(seed)/'teacher.npz',seed)
        print('LABELS',dict(Counter(ACTIONS[r[3]] for r in records)))
        return
    guard()
    OUT.mkdir()
    (OUT/'config.json').write_text(json.dumps(config(),indent=2))
    for seed in SEEDS:
        guard()
        if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT).free)<7*2**30:raise RuntimeError('Low disk')
        print('START',seed,flush=True)
        with (OUT/f'{seed}.log').open('xb') as log:
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,str(seed)]+(['--extra'] if EXTRA else []),check=True,
                 stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='2',
                 _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30'))
        guard()
        print('CLOSED',seed,flush=True)
if __name__=='__main__':main()
