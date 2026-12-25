"""Fresh worlds first, then two prior openings. No teacher invoked during play."""
from run_open_scan import HERE,ROOT,files,guard,play,read
import sys,os,hashlib,json,shutil,subprocess
from student_opening import wrap,ACTIONS
OUT=HERE/'stone_trial19'
seeds=(78404,)
model=HERE/'stone_exit19.py'
def config():
    cfg=read(HERE/'teacher18'/'config.json')
    assert cfg['files']==files()
    assert cfg['adapter']==hashlib.sha256((HERE/'student_opening.py').read_bytes()).hexdigest()
    cfg.update(seeds=list(seeds),policy='explore_probe',ticks=800,batch=OUT.name,stop='probe800',
        sha=hashlib.sha256(model.read_bytes()).hexdigest(),replays=list(seeds))
    return cfg
if len(sys.argv)>1:
    import open_scan,numpy as np
    seed=int(sys.argv[1])
    assert seed in seeds
    cfg=read(OUT/'config.json')
    assert cfg==config()
    if seed in cfg['replays']:
        src=HERE/'paired_nav19/joint'
        r=read(src/str(seed)/'result.json')
        cfg.update(start_pose=dict(zip(('x','y','z','yaw','pitch'),r['spawn'])),pose='replay')
    factory=open_scan.controller
    records=[]
    def controller():
        base=factory()
        from guide19 import attach
        from stone_exit19 import attach as exit_stone
        return attach(exit_stone(wrap(base,records,lambda v,m:2)))
    open_scan.controller=controller
    play(OUT,seed,cfg)
    assert all(x[3]==-1 for x in records)
    changes=[[x[0],ACTIONS[x[4]]] for i,x in enumerate(records) if not i or records[i-1][4]!=x[4]]
    result=read(OUT/str(seed)/'result.json')
    summary=dict(changes=changes,decisions=len(records),same_spawn=result['spawn']==r['spawn'] if seed in cfg['replays'] else None)
    (OUT/str(seed)/'decisions.json').write_text(json.dumps(summary))
    if records:
        t,v,m,_,a=map(np.asarray,zip(*records))
        np.savez_compressed(OUT/str(seed)/'student.npz',ticks=t,vec=v,mask=m,actions=a)
else:
    guard()
    OUT.mkdir()
    (OUT/'config.json').write_text(json.dumps(config(),indent=2))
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



