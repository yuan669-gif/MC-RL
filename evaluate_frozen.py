"""Run unmodified official evaluate() with progress-only observation logging."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--upstream', required=True, type=Path)
p.add_argument('--submission', required=True, type=Path)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(a.upstream.resolve()))
spec = importlib.util.spec_from_file_location('submission', a.submission/'submission.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from survive_day.eval import evaluate, write_report, agent_pov_size
from survive_day.constants import EVAL_SEEDS

def save(name, data):
    tmp = a.out/(name+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(a.out/name)

started = time.time()
save('manifest.json', dict(checkpoint_sha256=hashlib.sha256((a.submission/'weights/best.pt').read_bytes()).hexdigest(),
    upstream=str(a.upstream), submission=str(a.submission), seeds=list(EVAL_SEEDS), action_repeat=1,
    entry='unmodified survive_day.eval.evaluate', training=False))

class Progress:
    def __init__(self, agent):
        self.agent = agent
        self.pov_size = agent_pov_size(agent)
        self.env = None
        self.index = -1
        self.calls = 0
    def __call__(self, obs, env):
        if env is not self.env:
            self.env = env
            self.index += 1
            self.calls = 0
            print('SEED_STARTED', EVAL_SEEDS[self.index], flush=True)
        self.calls += 1
        if self.calls == 1 or self.calls % 1000 == 0:
            status = dict(status='RUNNING', seed=EVAL_SEEDS[self.index], episode_index=self.index+1,
                          agent_calls=self.calls, elapsed_seconds=round(time.time()-started, 1))
            save('progress.json', status)
            print('PROGRESS', json.dumps(status), flush=True)
        return self.agent(obs, env)

try:
    report = evaluate(Progress(module.agent))
    write_report(report, str(a.out/'policy.json'))
    save('progress.json', dict(status='COMPLETE', elapsed_seconds=round(time.time()-started,1),
                              completed_day_count=report['completed_day_count'], episodes=len(report['episodes'])))
    print('EVALUATION_COMPLETE', json.dumps(report), flush=True)
except BaseException as exc:
    save('failure.json', dict(error=repr(exc), elapsed_seconds=round(time.time()-started,1)))
    raise
