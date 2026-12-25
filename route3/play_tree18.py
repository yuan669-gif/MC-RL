from run_open_scan import HERE,ROOT,files,guard,play,read
import sys,os,hashlib,json,shutil,subprocess
from student_opening import wrap,ACTIONS
from tree_bc18 import checkpoint
OUT=HERE/'tree_probe18'
seeds=(78112,78106)
if len(sys.argv)>1:
    import open_scan
    seed=int(sys.argv[1])
    assert seed in seeds
    src=HERE/('teacher18b' if seed==78112 else 'teacher18')
    cfg=read(src/'config.json')
    assert cfg['files']==files()
    r=read(src/str(seed)/'result.json')
    cfg.update(start_pose=dict(zip(('x','y','z','yaw','pitch'),r['spawn'])),pose='replay',stop='student1600')
    factory=open_scan.controller
    records=[]
    open_scan.controller=lambda:wrap(factory(),records,checkpoint(HERE/'context18/tree.json'))
    play(OUT,seed,cfg)
    assert all(x[3]==-1 for x in records)
    changes=[[x[0],ACTIONS[x[4]]] for i,x in enumerate(records) if not i or records[i-1][4]!=x[4]]
    result=read(OUT/str(seed)/'result.json')
    summary=dict(changes=changes,decisions=len(records),same_spawn=result['spawn']==r['spawn'])
    (OUT/str(seed)/'decisions.json').write_text(json.dumps(summary))
else:
    guard()
    OUT.mkdir()
    for seed in seeds:
        guard()
        if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT).free)<7*2**30:raise RuntimeError('Low disk')
        print('START',seed,flush=True)
        with (OUT/f'{seed}.log').open('xb') as log:
            subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,str(seed)],check=True,
                 stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='2',
                 _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30'))
        guard()
        print('CLOSED',seed,flush=True)
