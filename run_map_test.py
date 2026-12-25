"""Windows wrapper for one existing serial WSL map runner, not for training.

From the assignment root, after the normal host resource check:
  python run_map_test.py RUN_NAME RELATIVE_OUTPUT_DIR RELATIVE_RUNNER.py [runner arguments ...]
The runner still owns seed order, C: space guards and Minecraft teardown.
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
INTERVAL = 600


def progress(log, folder):
    lines = log.read_text(encoding='utf-8', errors='replace').replace('\0','').splitlines()
    # The same seed occurs once per policy in a serial ablation.
    arms = [m.groups() for line in lines if
            (m := re.fullmatch(r'(START|CLOSED) (\d+) (rules|bc|ppo|dapg|history|joint)', line.strip()))]
    if log.stem == 'pair607':
        active = {arm:event for event, _, arm in arms}
        parts = []
        for arm,event in active.items():
            trace = folder / arm / '607' / 'trace.jsonl'
            tick = '-'
            if trace.is_file():
                with trace.open('rb') as f:
                    f.seek(max(0,trace.stat().st_size-65536))
                    ticks = re.findall(rb'"tick"\s*:\s*(\d+)',f.read())
                    if ticks:
                        tick = ticks[-1].decode()
            parts.append(f'{arm}/607={event}@{tick}')
        return f"closed={28+sum(v=='CLOSED' for v in active.values())} " + ' '.join(parts)
    started = [line.split()[1] for line in lines if re.match(r'^START \d+\b', line)]
    closed = {line.split()[1] for line in lines if re.match(r'^CLOSED \d+\b', line)}
    if folder.name.startswith('sprint'):
        parts = []
        for s in started:
            if s in closed:
                continue
            path = folder / s / 'trace.jsonl'
            tick = '-'
            if path.is_file():
                with path.open('rb') as f:
                    f.seek(max(0, path.stat().st_size-65536))
                    values = re.findall(rb'\{"tick": (\d+), "phase":',f.read())
                    if values:
                        tick=values[-1].decode()
            parts.append(s+'@'+tick)
        return f'closed={len(closed)} current=' + ','.join(parts)
    seed = started[-1] if started and started[-1] not in closed else '-'
    trace = folder / seed / 'trace.jsonl'
    if arms:
        event, seed, arm = arms[-1]
        closed = {(s,a) for event_type,s,a in arms if event_type=='CLOSED'}
        if event=='START':
            trace=folder / arm / seed / 'trace.jsonl'
            seed=arm+'/'+seed
        else:
            seed='-'
            trace=folder / seed / 'trace.jsonl'
    if not trace.is_file() and seed.isdigit() and seed[-1] in '01' and (folder/'off').is_dir():
        trace = folder / ('on' if seed[-1]=='1' else 'off') / seed[:-1] / 'trace.jsonl'
    tick = '-'
    if trace.is_file():
        with trace.open('rb') as stream:
            stream.seek(max(0,trace.stat().st_size-8192))
            matches = re.findall(rb'"tick"\s*:\s*(\d+)\s*[,}]', stream.read())
            if matches:
                tick = matches[-1].decode()
    return f'closed={len(closed)} current={seed} tick={tick}'


def supervise(process, log, folder, status):
    previous = None
    while True:
        try:
            code = process.wait(timeout=INTERVAL)
        except subprocess.TimeoutExpired:
            code = None
        try:
            info = progress(log, folder)
            free = shutil.disk_usage(ROOT.anchor if os.name!='nt' else 'C:/').free / 2**30
            warning = ' LOW_DISK' if free < 7 else ''
            if info == previous and code is None:
                warning += ' NO_VISIBLE_PROGRESS'
            previous = info
            state = 'RUNNING' if code is None else f'EXIT={code}'
            line = f'{datetime.now().isoformat(timespec="seconds")} {state} {info} free_GiB={free:.2f}{warning}'
            with status.open('a', encoding='utf-8') as stream:
                print(line, file=stream)
            print(line, flush=True)
        except OSError as error:
            print('Status unavailable:',error,flush=True)
        if code is not None:
            return code


def relative(path):
    return (ROOT/path).resolve().relative_to(ROOT).as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('folder')
    parser.add_argument('runner')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if os.name!='nt' or not re.fullmatch(r'[A-Za-z0-9_-]+',args.name):
        parser.error('Use Windows and a simple run name')
    folder, runner = ROOT/relative(args.folder), relative(args.runner)
    if not runner.endswith('.py') or not (ROOT/runner).is_file() or '--worker' in args.args:
        parser.error('Choose a serial Python map runner, not an individual worker')
    if shutil.disk_usage('C:/').free < 7*2**30:
        parser.error('Less than 7 GiB free on C:')
    log = ROOT/'logs'/f'{args.name}.log'
    status = log.with_suffix('.status.log')
    log.parent.mkdir(exist_ok=True)
    # No extra Python process in WSL. The serial runner can still use guard().
    script = ('source /home/nxz/mc_hw/activate_mc.sh && '
              'export PYTHONWARNINGS=ignore::FutureWarning && '
              'python -c "from run_wood_navigation import guard; guard()" && '
              'exec python -u "$@"')
    cmd = ['wsl.exe','-d','Ubuntu-22.04','--cd',str(ROOT),'--exec','bash','-lc',script,
           'map-test',runner,*args.args]
    print('Log',log,'Status',status,flush=True)
    with log.open('xb') as output:
        with subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,
                              env=dict(os.environ, WSL_UTF8='1')) as child:
            return supervise(child,log,folder,status)


if __name__=='__main__':
    raise SystemExit(main())
