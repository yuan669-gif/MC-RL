from run_open_scan import HERE,ROOT,files,guard,play,read
import sys,os,hashlib,json,shutil,subprocess
from student_opening import wrap,ACTIONS
OUT=HERE/'opening_probe18'
seed=78112
src=HERE/'teacher18b'
arms=('plain','balanced')
cfg=read(src/'config.json')
assert cfg['files']==files()
assert cfg['adapter']==hashlib.sha256((HERE/'student_opening.py').read_bytes()).hexdigest()
r=read(src/str(seed)/'result.json')
cfg.update(start_pose=dict(zip(('x','y','z','yaw','pitch'),r['spawn'])),pose='replay',stop='student1600')
if len(sys.argv)>1:
    import open_scan
    arm=sys.argv[1]
    assert arm in arms
    factory=open_scan.controller
    records=[]
    def controller():
        base=factory()
        from fit_opening18 import checkpoint
        student=checkpoint(HERE/'opening_bc18'/arm/'student.pt')
        return wrap(base,records,student)
    open_scan.controller=controller
    play(OUT/arm,seed,cfg)
    assert all(x[3]==-1 for x in records)
    changes=[[x[0],ACTIONS[x[4]]] for i,x in enumerate(records) if not i or records[i-1][4]!=x[4]]
    data=dict(changes=changes,decisions=len(records),first_explore=next((t for t,a in changes if a=='explore'),None))
    (OUT/arm/'decisions.json').write_text(json.dumps(data,indent=2))
    print(data)
else:
    guard()
    OUT.mkdir()
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
    for arm in arms:
        guard()
        if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT).free)<7*2**30:raise RuntimeError('Low disk')
        (OUT/arm).mkdir()
        print('START',seed,arm,flush=True)
        with (OUT/arm/'run.log').open('xb') as log:
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,arm],check=True,
                 stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='2',
                 _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30'))
        guard()
        print('CLOSED',seed,arm,flush=True)
