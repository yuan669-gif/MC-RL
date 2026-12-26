"""Evaluate the Route-4 hybrid agent on the official 10 seeds with two workers.

This uses the same survive_day.make_env / run_episode semantics as the official
evaluate(agent), but runs independent seeds in parallel Minecraft processes.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MC_HW = ROOT / 'project' / 'mc_hw'
UPSTREAM = ROOT / 'upstream'
# The custom route3 agents expect the course's extended survive_day.eval
# (AgentEnvView); upstream is the canonical copy. Put it before project/mc_hw.
for p in (MC_HW, ROOT, HERE, UPSTREAM):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _worker(args):
    kind, checkpoint, seed, action_repeat = args
    os.environ.setdefault('MINERL_GRADLE_USER_HOME', str(Path.home() / '.gradle'))
    from survive_day.eval import run_episode, agent_pov_size
    import numpy as np
    if kind == 'teacher':
        from open_scan import make_agent
        agent = make_agent()
    else:
        from route3.agent_expert_bc import make_agent
        agent = make_agent(checkpoint)

    def contiguous_agent(observation, env):
        # Upstream MineRL can expose a flipped/negative-stride POV view; the
        # custom route3 vision code needs a contiguous tensor input.
        if 'pov' in observation:
            observation = dict(observation)
            observation['pov'] = np.ascontiguousarray(observation['pov'])
        return agent(observation, env)

    result = run_episode(contiguous_agent, seed, action_repeat=action_repeat,
                         resolution=agent_pov_size(agent))
    # LocalAgent's independent Observer already tracks the course milestones.
    # Attach its per-task scores/milestones after the episode; this does not
    # alter the policy or the official survival result above.
    observer = getattr(agent, 'observer', None)
    tasks = getattr(observer, 'tasks', {}) if observer is not None else {}
    if tasks:
        result['skills'] = {name: tracker.summary()
                            for name, tracker in tasks.items()}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--agent-kind', choices=('bc', 'teacher'), default='bc')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--action-repeat', type=int, default=1)
    ap.add_argument('--seeds', default=None)
    args = ap.parse_args()
    from survive_day.constants import EVAL_SEEDS
    from survive_day.scoring import summarize
    seeds = EVAL_SEEDS if not args.seeds else tuple(int(x) for x in args.seeds.split(','))
    if args.agent_kind == 'bc' and not args.checkpoint:
        raise SystemExit('--agent-kind bc requires --checkpoint')
    jobs = [(args.agent_kind, args.checkpoint, s, args.action_repeat) for s in seeds]
    ctx = mp.get_context('spawn')
    with ctx.Pool(min(args.workers, len(jobs))) as pool:
        episodes = pool.map(_worker, jobs)
    report = summarize(episodes)
    skill_rollup = {}
    for episode in report['episodes']:
        for name, summary in episode.get('skills', {}).items():
            entry = skill_rollup.setdefault(name, {
                'scores': [], 'success_count': 0, 'milestone_counts': {},
            })
            entry['scores'].append(summary['score'])
            entry['success_count'] += int(bool(summary['success']))
            for key in summary.get('milestones', {}):
                entry['milestone_counts'][key] = (
                    entry['milestone_counts'].get(key, 0) + 1)
    if skill_rollup:
        report['skills'] = skill_rollup
    report['method'] = ('route4 teacher-only ablation' if args.agent_kind == 'teacher'
                        else 'route4 custom hybrid: frozen teacher + learned Opening BC')
    report['checkpoint'] = args.checkpoint
    report['action_repeat'] = args.action_repeat
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
