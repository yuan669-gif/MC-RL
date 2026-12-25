"""Record one final Route-4 hybrid rollout as a replay (HTML + NPZ)."""
import argparse
import time
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MC_HW = ROOT / 'project' / 'mc_hw'
UPSTREAM = ROOT / 'upstream'
for p in (MC_HW, ROOT, HERE, UPSTREAM):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seed', type=int, default=607)
    ap.add_argument('--record-every', type=int, default=8)
    args = ap.parse_args()
    from survive_day.eval import AgentEnvView
    from survive_day.survive_specs import make_env, normalize_resolution
    from route3.agent_expert_bc import make_agent
    from mc_rl.render import save_replay, render_replay
    import mc_rl.features as features

    env = make_env(args.seed, action_repeat=1, strip_reward=True,
                   resolution=(128, 128))
    agent = make_agent(args.checkpoint)
    view = AgentEnvView(env)
    obs = env.reset()
    start_y = float(obs.get('location_stats', {}).get('y', 0))
    frames, trace = [], []
    done = False
    step = 0
    start = time.time()
    try:
        while not done:
            agent_obs = obs
            if 'pov' in agent_obs:
                agent_obs = dict(agent_obs)
                agent_obs['pov'] = np.ascontiguousarray(agent_obs['pov'])
            action = agent(agent_obs, view)
            obs, _reward, done, info = env.step(action)
            step += 1
            if step % args.record_every == 0 or done:
                frames.append(np.ascontiguousarray(obs['pov']).copy())
                st = dict(obs)
                loc = obs.get('location_stats') or {}
                life = obs.get('life_stats') or {}
                inv = obs.get('inventory') or {}
                hand = None
                eq = obs.get('equipped_items') or {}
                if eq:
                    main = (eq.get('mainhand') or {})
                    if isinstance(main, dict):
                        hand = main.get('type')
                trace.append({
                    'ticks': int(info.get('survival_steps', step)),
                    'life': float(life.get('life', 20)),
                    'food': float(life.get('food', 20)),
                    'sun': 0.0,
                    'dy': float(loc.get('y', start_y)) - start_y,
                    'log': int(inv.get('log', 0)),
                    'planks': int(inv.get('planks', 0)),
                    'stick': int(inv.get('stick', 0)),
                    'hand': hand,
                    'macro': 'route4_hybrid',
                    'newly': [],
                    'reward': 0.0,
                    'score': 0.0,
                })
        episode = {
            'task': 'survive_day', 'score': 0,
            'success': bool(info.get('survived_day', False)),
            'survival_steps': int(info.get('survival_steps', step)),
            'died': not bool(info.get('survived_day', False)),
            'death_cause': None,
        }
    finally:
        env.close()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = save_replay(str(out), f'route4_seed{args.seed}', {
        'frames': np.stack(frames), 'trace': trace,
        'episode': episode, 'seed': args.seed,
    })
    html = render_replay(path, str(out / f'route4_seed{args.seed}.html'))
    print('REPLAY', html, 'frames', len(frames), 'seconds', round(time.time() - start, 1))


if __name__ == '__main__':
    main()
