"""Run the full single-pickup policy against a known three-log stack."""

import argparse
import json
import math
from pathlib import Path

import torch

from benchmark_wood import ROOT, run_episode, write_json
from verify_wood_batch import StackSpec, SurviveDayWrapper, require_java8


def main(out, checkpoint):
    torch.set_num_threads(1)
    require_java8()
    seed = 33555
    env = SurviveDayWrapper(StackSpec(world_seed=seed).make(), action_repeat=1, strip_reward=True)
    result = run_episode(seed, 'argmax', 850, out, checkpoint=checkpoint, single_pickup=True, env=env)
    trace = [json.loads(line) for line in (out / 'trace.jsonl').read_text().splitlines()]
    # The fixture trunk occupies x=[0, 1], z=[5, 6]. Use its known position
    # only in the report, never as an input to the strategy.
    def distance_to_trunk(position):
        x, _, z = position
        return math.hypot(max(0., -x, x - 1), max(0., 5 - z, z - 6))

    attempts = [dict(row, measured_horizontal_range=distance_to_trunk(row['position']))
                for row in result['single_attempts']]
    collected = [row for row in attempts if row['reason'] == 'log_collected']
    first_attack = [i for i, row in enumerate(trace) if row['macro'] == 'chop'
                    and (not i or trace[i - 1]['macro'] != 'chop')]
    report = dict(attempts=attempts, logs=result['final_state']['log'],
                  automatic_pickups=sum(row['automatic_pickup'] for row in collected),
                  attack_starts=[trace[i]['tick'] for i in first_attack],
                  pickup_each=result['success'] and len(collected) == 3 and all(row['logs_gained'] == 1 for row in collected),
                  within_one_block=bool(collected) and all(row['measured_horizontal_range'] <= 1 for row in collected))
    write_json(out / 'fixture_report.json', report)
    print('SINGLE_FIXTURE', json.dumps(report), flush=True)
    assert report['pickup_each'] and report['within_one_block'], report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--code-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'experiments/wood_level_bc_20261211/best.pt')
    args = parser.parse_args()
    main(args.out, args.checkpoint)
