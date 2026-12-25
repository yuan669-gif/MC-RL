"""Run with Windows run_map_test.py. Bounded parallelism for this batch only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from run_wood_navigation import guard


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def signature(visual=False):
    files=list(HERE.glob('*upgrade.py'))+[HERE/name for name in (
        'mine_alignment.py','sprint_day.py','near_wood.py','near01/candidate.npz',
        'near01/metrics.json','test_sprint.py')]
    files.extend(ROOT/f for f in read(HERE/'coal/arms01/manifest.json')['files'] if (ROOT/f).is_file())
    if visual:
        files.extend(HERE/name for name in ('explore_first.py','vision_day.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}


OPEN_CAPS={'opening2400':2400,'hunt6000':6000,'spawn12000':12000,'layered24000':24000}


def worker(args,out):
    if args.stop in OPEN_CAPS:
        from run_open_scan import play
        config=read(out/'config.json')
        assert config['stop']==args.stop and config['ticks']==OPEN_CAPS[args.stop]
        if config.get('brush_source'):
            config.update(start_pose=config['poses'][str(args.job)],pose='replay')
        return play(out,args.job,config)
    import random
    import numpy as np
    visual=args.stop=='vision12000'
    if visual:
        from vision_day import controller
        Candidate=controller()
    else:
        from sprint_day import Candidate
    from joint_night import run,torch
    from joint_day import make_env
    from survive_day.survive_specs import SurviveDayEnvSpec
    from survive_day.wrappers import SurviveDayWrapper
    from minerl.herobraine.hero.handlers import AgentStartPlacement
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    config=read(out/'config.json')
    if signature(visual)!=config['files'] or args.stop!=config['stop'] or args.job not in config['seeds']:
        raise RuntimeError('Code changed during this test')

    def fixed(seed,action_repeat,strip_reward,resolution):
        with (HERE/'coal/arms01'/args.pose/str(seed)/'trace.jsonl').open() as f:
            s=json.loads(next(f))['state']
        class SamePose(SurviveDayEnvSpec):
            def create_agent_start(self):
                return [AgentStartPlacement(**{k:s[k] for k in ('x','y','z','yaw','pitch')})]
        return SurviveDayWrapper(SamePose(world_seed=seed,resolution=resolution).make(),
                action_repeat=action_repeat,strip_reward=strip_reward,max_episode_steps=24000)

    class Probe(Candidate):
        def advance(self,t,s,placed):
            phase=super().advance(t,s,placed)
            if visual and t>=12000:
                # The last action was sent at 11999. Include pickups in the
                # resulting observation even if the scheduler switched to night.
                if self.mine_start is not None:
                    for key in ('cobblestone','coal','torch'):
                        if s[key]:self.ms.setdefault(key,t)
                return 'end'
            if args.stop=='wood' and (phase in ('hunt','mine') or t>=3600):
                return 'end'
            if args.stop=='day' and (phase=='night' or t>=11000):
                return 'end'
            return phase

        def summary(self,t,s):
            return dict(super().summary(t,s),fixture=args.pose,stop_mode=args.stop,
                        revision=config['revision'],official=False)
    run(args.job,Probe,out,make_env if args.pose=='natural' else fixed)


def report(out,seeds):
    rows=[]
    for seed in seeds:
        p=out/str(seed)/'result.json'
        if not p.exists():continue
        r=read(p)
        times=r['times']
        rows.append(dict(seed=seed,ticks=r['ticks'],pose=r['fixture'],spawn=r['spawn'],
            log1=times.get('log1'),log3=times.get('log3'),logs2400=r['peak_logs_by_2400'],
            dist32=r['marks']['explore'].get('dist32'),pick=times.get('pickaxe'),
            meat=times.get('meat'),ate=times.get('ate'),mine=r['mining']['start'],
            **r['mining']['times'],stop=r['mining']['stop'],night=r['night']['confirmed'],
            day=r['reached_day'],near=r['near_actions'],life=r['final']['life'],
            scores={k:v['score'] for k,v in r['skills'].items()},
            **({'visual':r['visual_counts'],'done':r['done']} if 'visual_counts' in r else {})))
    tmp=out/'summary.tmp'
    tmp.write_text(json.dumps(rows,indent=2))
    tmp.replace(out/'summary.json')
    print('TOTAL',len(rows),'on time',sum(r['logs2400']>=3 for r in rows),
          'pick',sum(bool(r['pick']) for r in rows),'meat',sum(bool(r['meat']) for r in rows),
          'coal',sum(bool(r.get('coal')) for r in rows),flush=True)


def ram():
    v={k:int(rest.split()[0])/1048576 for line in Path('/proc/meminfo').read_text().splitlines()
       for k,rest in [line.split(':',1)]}
    return v['MemAvailable']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--batch',required=True)
    p.add_argument('--pose',choices=('natural','bc','rules','dapg'),default='natural')
    p.add_argument('--stop',choices=('wood','day','full','vision12000',*OPEN_CAPS),default='full')
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--job',type=int)
    p.add_argument('--brush-source',help='Replay a previous hunt batch with vegetation clearing')
    p.add_argument('--parallel',type=int,choices=(1,2,3),default=3)
    a=p.parse_args()
    assert a.batch.startswith('sprint') and a.batch.isalnum()
    out=HERE/a.batch
    if a.job is not None:
        worker(a,out)
        return
    assert a.seeds and len(set(a.seeds))==len(a.seeds)
    guard()
    out.mkdir(exist_ok=False)
    if a.stop=='vision12000' or a.stop in OPEN_CAPS:
        assert a.parallel<=2 and a.pose=='natural'
    if a.stop in OPEN_CAPS:
        from run_open_scan import files as opening_files
        files=opening_files()
        a.ticks=OPEN_CAPS[a.stop]
        a.policy='elastic_four_layered'
    else:
        files=signature(a.stop=='vision12000')
    config=dict(vars(a),files=files,revision=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    if a.brush_source:
        assert a.stop=='hunt6000' and a.brush_source.isalnum()
        config['poses']={}
        for seed in a.seeds:
            with (HERE/a.brush_source/str(seed)/'trace.jsonl').open() as stream:
                first=json.loads(next(stream))
            assert first['tick']==0
            config['poses'][seed]={k:first['state'][k] for k in ('x','y','z','yaw','pitch')}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    jobs={}
    errors=[]
    pending=list(a.seeds)
    try:
        while pending or jobs:
            for seed,proc in list(jobs.items()):
                if proc.poll() is None:continue
                del jobs[seed]
                if proc.returncode or not (out/str(seed)/'result.json').exists():
                    errors.append(seed)
                    print('FAILED',seed,proc.returncode,flush=True)
                    if a.stop!='vision12000' and a.stop not in OPEN_CAPS:pending.clear()
                else:
                    print('CLOSED',seed,flush=True)
                    report(out,a.seeds)
            # Wait for each JVM to bind its port and make progress before
            # committing more RAM. Fall back to fewer games on a busy PC.
            ready=all((out/str(s)/'trace.jsonl').exists() and
                      (out/str(s)/'trace.jsonl').stat().st_size>26000 for s in jobs)
            if pending and len(jobs)<a.parallel and ready and (not jobs or ram()>=2.35):
                if not jobs:guard()
                if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT).free)<7*2**30:
                    raise RuntimeError('Low disk')
                seed=pending.pop(0)
                print('START',seed,'available GiB',round(ram(),2),flush=True)
                with (out/f'{seed}.log').open('xb') as f:
                    jobs[seed]=subprocess.Popen(['xvfb-run','-a',sys.executable,'-B','-u',__file__,
                            '--batch',a.batch,'--job',str(seed),'--pose',a.pose,'--stop',a.stop],
                            stdout=f,stderr=subprocess.STDOUT,
                            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                                     _JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30',
                                     LP_NUM_THREADS='2',MKL_NUM_THREADS='1'))
            if jobs:time.sleep(3)
    finally:
        for proc in jobs.values():proc.wait()
        guard()
    if errors:raise RuntimeError(errors)
    from review_sprint import review
    review(out)
    print('COMPLETE',len(a.seeds),flush=True)


if __name__=='__main__':main()
