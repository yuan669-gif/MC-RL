"""Interleave two frozen gates by world. No labels or weight updates in play."""
from run_open_scan import HERE,ROOT,files,guard,play,read
import sys,os,hashlib,json,shutil,subprocess
from student_opening import wrap
OUT=HERE/'paired_aim19'
seeds=tuple(range(78501,78505))
def order(seed):
    return ('rules','bc') if seed%2 else ('bc','rules')
def config():
    cfg=read(HERE/'teacher18'/'config.json')
    assert cfg['files']==files()
    cfg.update(seeds=list(seeds),policy='probe',ticks=800,batch=OUT.name,stop='probe800',
        hashes={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
            ('aim_student19.py','steering19/filtered.npz','event19/bc0.pt','event19.py','context_bc18.py','steering19.py','paired_aim19.py','student_opening.py')})
    return cfg

def worker(seed,arm):
    import open_scan
    from aim_student19 import attach
    first,second=order(seed)
    assert seed in seeds and arm in (first,second)
    cfg=read(OUT/'config.json')
    assert cfg==config()
    if arm==second:
        start=read(OUT/first/str(seed)/'result.json')['spawn']
        cfg.update(start_pose=dict(zip(('x','y','z','yaw','pitch'),start)),pose='replay')
    factory=open_scan.controller
    def controller():
        base=factory()
        from event19 import checkpoint
        return attach(wrap(base,None,checkpoint(HERE/'event19/bc0.pt')),arm=='bc')
    open_scan.controller=controller
    play(OUT/arm,seed,cfg)
    if arm==second:assert read(OUT/arm/str(seed)/'result.json')['spawn']==start

def main():
    guard()
    OUT.mkdir()
    for arm in order(seeds[0]):(OUT/arm).mkdir()
    (OUT/'config.json').write_text(json.dumps(config(),indent=2))
    for seed in seeds:
        for arm in order(seed):
            guard()
            if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT).free)<7*2**30:raise RuntimeError('Low disk')
            print('START',seed,arm,flush=True)
            with (OUT/arm/f'{seed}.log').open('xb') as log:
                subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,str(seed),arm],check=True,
                    stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',
                    OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='2',
                    _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30'))
            guard()
            print('CLOSED',seed,arm,flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]),sys.argv[2])
    else:main()


