"""Serial full or capped game with opening, tree focus, hunting and mining.

Launch through Windows run_map_test.py; this file must not be used as a training runner.
"""
import argparse
import hashlib
import json
import random
import sys

from test_sprint import HERE, ROOT, guard, read, signature

sys.path.insert(0, str(ROOT / 'experiments' / 'hunt_20261214'))


def files():
    result = signature(True)
    result['route3/local_shaft.py']=hashlib.sha256((HERE/'local_shaft.py').read_bytes()).hexdigest()
    for path in (HERE/'joint_night.py', ROOT/'experiments/hunt_20261214/joint_mine.py'):
        result[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    result['route3/prey_flow.py'] = hashlib.sha256((HERE/'prey_flow.py').read_bytes()).hexdigest()
    result['route3/hunt_upgrade.py'] = hashlib.sha256((HERE/'hunt_upgrade.py').read_bytes()).hexdigest()
    path = ROOT / 'experiments/hunt_20261214/active_hunt.py'
    result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ('open_scan.py', 'tree_focus.py', 'home_shaft.py', 'hunt_line.py', 'footing.py', 'hunt_brush.py', 'run_open_scan.py', 'landing_guard.py', 'wood_recovery.py'):
        path = HERE / name
        result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def play(out, seed, config):
    import numpy as np
    from open_scan import controller
    from joint_day import run, make_env
    from joint_night import torch

    if files() != config['files'] or seed not in config['seeds']:
        raise RuntimeError('Unexpected code revision or map')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    Day = controller()
    if config.get('brush_source'):
        from hunt_brush import with_brush
        Day=with_brush(Day)

    class Game(Day):
        def advance(self,t,s,placed):
            phase=super().advance(t,s,placed)
            if t>=config['ticks']:
                if self.mine_start is not None:
                    for key in ('cobblestone','coal','torch'):
                        if s[key]:self.ms.setdefault(key,t)
                return 'end'
            return phase

        def act(self,obs,env,t,s):
            action,name,row=super().act(obs,env,t,s)
            if row is not None or action.get('attack') and self.phase=='hunt':
                row=dict(row or {},sent_attack=bool(action.get('attack')),
                         sent_jump=bool(action.get('jump')),sent_forward=bool(action.get('forward')))
            return action,name,row

        def summary(self, t, s):
            return dict(super().summary(t, s), revision=config['revision'], fixture=config['pose'],
                        stop_mode=config['stop'], official=False)

    if config.get('start_pose'):
        from survive_day.survive_specs import SurviveDayEnvSpec
        from survive_day.wrappers import SurviveDayWrapper
        from minerl.herobraine.hero.handlers import AgentStartPlacement
        class ReplaySpec(SurviveDayEnvSpec):
            def create_agent_start(self):
                return [AgentStartPlacement(**config['start_pose'])]
        def fixed(seed,action_repeat,strip_reward,resolution):
            return SurviveDayWrapper(ReplaySpec(world_seed=seed,resolution=resolution).make(),
                action_repeat=action_repeat,strip_reward=strip_reward,max_episode_steps=24000)
        run(seed, Game, out, fixed)
    else:
        run(seed, Game, out, make_env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--ticks',type=int,choices=(2400,6000,12000,24000),default=24000)
    parser.add_argument('--replay-start',help='Previous local batch for a single-map diagnostic')
    args = parser.parse_args()
    if not args.batch.startswith('open_scan') or not all(
            c.isalnum() or c == '_' for c in args.batch):
        parser.error('Use a fresh batch name such as open_scan01')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Provide unique seeds')
    out = HERE / args.batch
    guard()
    out.mkdir(exist_ok=False)
    manifest = files()
    config = dict(policy='open_scan', pose='natural', ticks=args.ticks,
                  stop='full' if args.ticks==24000 else f'vision{args.ticks}', seeds=args.seeds,
                  files=manifest,
                  revision=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest())
    if args.replay_start:
        if len(args.seeds)!=1 or not args.replay_start.replace('_','').isalnum():
            parser.error('Specify one seed and a local batch')
        with (HERE/args.replay_start/str(args.seeds[0])/'trace.jsonl').open() as trace:
            first=json.loads(next(trace))
        assert first['tick']==0
        config.update(pose='replay',source=args.replay_start,
                      start_pose={k:first['state'][k] for k in ('x','y','z','yaw','pitch')})
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    for seed in args.seeds:
        guard()
        print('START', seed, flush=True)
        play(out, seed, config)
        print('CLOSED', seed, flush=True)


if __name__ == '__main__':
    main()
