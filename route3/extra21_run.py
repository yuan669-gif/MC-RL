"""External research only. Deliberately over historical cap. No submission writes."""
from run_open_scan import HERE,ROOT,files,guard,play,read
import sys,os,hashlib,json,shutil,subprocess
OUT=HERE/'extra21'
TRAIN=(78201,78203,78504,78502)
TEST=(78801,78802,78803,78804)
LESSONS={
 78201:('event19_live',0,0),
 78203:('event19_live',110,0),
 78504:('paired_aim19/rules',200,15),
 78502:('paired_aim19/rules',0,0)}
LESSONS={str(k):list(v) for k,v in LESSONS.items()}
def order(s):
    if s in TRAIN:return ('ppo','dapg') if s%2 else ('dapg','ppo')
    choices=['bc','ppo','dapg']
    n=TEST.index(s)%3
    return choices[n:]+choices[:n]
def config():
    c=read(HERE/'teacher18'/'config.json')
    assert c['files']==files()
    c.update(seeds=list(TRAIN+TEST),train=list(TRAIN),eval=list(TEST),policy='extracurricular',ticks=480,
        stop='opening480',batch=OUT.name,excluded_from_submission=True,prior_episodes=183,lessons=LESSONS,
        hashes={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in
            ('extra21_run.py','extra_policy20.py','event19/bc0.pt','event19.py','student_opening.py',
             'context_bc18.py','learn_opening18.py','credit19.py','code/mc_rl/ppo.py')})
    return c
def worker(s,arm):
    import open_scan
    cfg=read(OUT/'config.json')
    assert cfg==config() and arm in order(s)
    first=order(s)[0]
    train=s in TRAIN
    d=OUT/arm/str(s)
    if first!=arm:
        spawn=read(OUT/first/str(s)/'result.json')['spawn']
        cfg.update(start_pose=dict(zip(('x','y','z','yaw','pitch'),spawn)),pose='replay')
    elif train:
        sub,tick,offset=LESSONS[str(s)]
        with (HERE/sub/str(s)/'trace.jsonl').open() as f:
            pos=next(q['state'] for q in map(json.loads,f) if q['tick']==tick)
        pose={k:float(pos[k]) for k in ('x','y','z','yaw','pitch')}
        pose['yaw']+=offset
        cfg.update(start_pose=pose,pose='curriculum')
    old=None
    if arm!='bc' and s!=TRAIN[0]:
        prior=TRAIN[TRAIN.index(s)-1] if train else TRAIN[-1]
        old=OUT/arm/str(prior)/'extra_only.pt'
        assert old.is_file()
    factory=open_scan.controller
    def controller():
        nonlocal trial
        base=factory()
        from extra_policy20 import Trial
        trial=Trial(arm,s,train,old)
        return trial.attach(base)
    trial=None
    open_scan.controller=controller
    play(OUT/arm,s,cfg)
    r=read(d/'result.json')
    if arm!=first:assert spawn==r['spawn']
    stats=trial.finish(d,r)
    (d/'stats.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
def main():
    guard()
    OUT.mkdir()
    for a in ('ppo','dapg','bc'):(OUT/a).mkdir()
    (OUT/'config.json').write_text(json.dumps(config(),indent=2))
    (OUT/'EXCLUDED.md').write_text('# 课外超额实验，禁止打包提交\n\n原 full_run 已记录 175 局，上一轮另加 8 局。这里额外计划 PPO 和 DAPG 各 4 局，另做 12 局冻结评测。新增每局使用 480 刻的独立开局任务。真实启动和完成数看 ledger.jsonl。训练持有动作最多 8 刻，另列逐刻调用数。\n',encoding='utf8')
    with (OUT/'ledger.jsonl').open('x',buffering=1) as ledger:
        for s in TRAIN+TEST:
            for arm in order(s):
                guard()
                if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT).free)<7*2**30:raise RuntimeError('Low disk')
                meta=dict(seed=s,arm=arm,train=s in TRAIN)
                print(json.dumps(dict(meta,event='start')),file=ledger)
                print('START',s,arm,flush=True)
                with (OUT/arm/f'{s}.log').open('xb') as log:
                    subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,str(s),arm],check=True,
                        stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',
                        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='2',
                        _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30'))
                guard()
                stats=read(OUT/arm/str(s)/'stats.json')
                print(json.dumps(dict(meta,event='end',stats=stats)),file=ledger)
                print('CLOSED',s,arm,flush=True)
                print('SUMMARY',s,arm,stats['decision_steps'],stats['gradient_steps'],stats['logs'],round(stats['peak'],1),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]),sys.argv[2])
    else:main()


