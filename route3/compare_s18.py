"""Serial matched spawn pilot. Invoke only through run_map_test.py after sprint18 exits."""
import json,sys,subprocess,hashlib,os,shutil
from pathlib import Path
from run_open_scan import play,files,read,HERE,ROOT,guard
BASE=HERE/'sprint18'
OUT=HERE/'paired18'
SEEDS=(23,503,11)  # early refuge, repeated two-block choices, failed shelter
ARMS=('bc','dapg')
CHECKPOINTS={arm:ROOT/'project/mc_hw/runs/full_run'/file for arm,file in zip(ARMS,('bc/bc.pt','ppo/last.pt'))}
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def config():
    cfg=read(BASE/'config.json')
    if cfg['files']!=files() or cfg['ticks']!=24000:
        raise RuntimeError('Baseline has changed')
    for seed in cfg['seeds']:
        r=read(BASE/str(seed)/'result.json')
        assert r['revision']==cfg['revision'] and r['night']['mode']=='rules'
    cfg.update(weights={k:digest(v) for k,v in CHECKPOINTS.items()},
               pilot=list(SEEDS),runner=digest(Path(__file__)),pose='replay',source='sprint18')
    return cfg
def worker(arm,seed,folder):
    import open_scan
    cfg=config()
    assert cfg==read(OUT/'config.json')
    spawn=read(BASE/str(seed)/'result.json')['spawn']
    cfg['start_pose']=dict(zip(('x','y','z','yaw','pitch'),spawn))
    original=open_scan.controller
    def controller():
        base=original()
        from legacy import load_frozen
        from mc_rl.macros import MACROS
        import torch
        class Matched(base):
            mode=arm
            use_dapg=arm=='dapg'
            def __init__(self):
                super().__init__()
                n=self.night
                assert n.mode==arm and n.weight_sha==cfg['weights'][arm] and not n.fusion
                self.same_state=[]
                self.snapshots=[]
                other='bc' if arm=='dapg' else 'dapg'
                with torch.random.fork_rng(devices=[]):
                    shadow=load_frozen(CHECKPOINTS[other])[0]
                def compare(model,args,out):
                    inputs=args[0]
                    with torch.no_grad():
                        alt=shadow(inputs)[0]
                    self.snapshots.append({k:x[0].detach().cpu().numpy().copy() for k,x in inputs.items()})
                    mask=inputs['mask'][0].bool()
                    def choice(logits):
                        assert torch.isfinite(logits[0,mask]).all()
                        index=int(logits[0].argmax())
                        assert mask[index]
                        return MACROS[index]
                    self.same_state.append(dict(tick=int(n.since+n.mem.ticks),
                        legal=[MACROS[i] for i in mask.nonzero().flatten().tolist()],
                        **{arm:choice(out[0]),other:choice(alt)}))
                n.policy.register_forward_hook(compare)
            def summary(self,t,s):
                import numpy as np
                if self.snapshots:
                    np.savez_compressed(folder/str(seed)/'exact_inputs.npz',
                        **{k:np.stack([x[k] for x in self.snapshots]) for k in self.snapshots[0]})
                result=super().summary(t,s)
                return dict(result,paired_observations=self.same_state,executing=arm,source_pose=spawn)
        return Matched
    open_scan.controller=controller
    play(folder,seed,cfg)
def report():
    lines=['# 新版同出生点庇护对照','','同一版本、标准观测、冻结权重。规则复用 sprint18。相同出生点不能确保白天行为与庇护入口状态一致。影子模型只预测，不执行。','','|地图|执行组|出生一致|进入庇护刻|封顶刻|留守400刻|存活刻|整日|多选次数|BC 与 DAPG 分歧|','|---|---|---|---:|---:|---:|---:|---|---:|---:|']
    for seed in SEEDS:
        ref=read(BASE/str(seed)/'result.json')
        for arm in ('rules',*ARMS):
            f=(BASE if arm=='rules' else OUT/arm)/str(seed)/'result.json'
            if not f.exists():continue
            r=read(f)
            assert r['night']['mode']==arm
            pose=all(abs(x-y)<.01 for x,y in zip(r['spawn'],ref['spawn']))
            a=r.get('paired_observations',[])
            diff=sum(x['bc']!=x['dapg'] for x in a)
            n=r['night']
            if arm!='rules':
                assert r['night']['weight_sha']==digest(CHECKPOINTS[arm])
                assert len(r['spawn'])==len(ref['spawn'])==5
            lines.append('|'+ '|'.join(map(str,[seed,arm,pose,n['start'],n['confirmed'],n['stay400'],r['ticks'],r['reached_day'],len(a) if arm!='rules' else '无影子',diff if arm!='rules' else '无影子']))+'|')
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
def main():
    if len(sys.argv)>1:
        arm,seed=sys.argv[1:]
        assert arm in ARMS and int(seed) in SEEDS
        worker(arm,int(seed),OUT/arm)
        return
    guard()
    cfg=config()
    OUT.mkdir()
    for arm in ARMS:(OUT/arm).mkdir()
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
    report()
    for seed in SEEDS:
        for arm in ARMS:
            guard()
            if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT).free)<7*2**30:raise OSError('Low disk')
            print('START',seed,arm,flush=True)
            with (OUT/arm/f'{seed}.log').open('xb') as log:
                subprocess.run(['xvfb-run','-a',sys.executable,'-B','-u',__file__,arm,str(seed)],
                    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                        LP_NUM_THREADS='2',_JAVA_OPTIONS='-Xmx1280m -XX:+UseSerialGC -XX:MinHeapFreeRatio=15 -XX:MaxHeapFreeRatio=30'),
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            guard()
            report()
            print('CLOSED',seed,arm,flush=True)
    print('COMPLETE',len(SEEDS)*len(ARMS),flush=True)
if __name__=='__main__':main()
