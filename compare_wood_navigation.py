"""Compare a completed serial diagnostic with its natural-spawn source traces."""
import argparse
from collections import Counter
import json
from pathlib import Path
import math

from replay_wood_navigation import replay
from compare_wood_scene_bc import score


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def metrics(path):
    result = read(path/'result.json')
    rows = [json.loads(line) for line in (path/'trace.jsonl').read_text().splitlines()]
    initial = result['initial']['state']
    spans = Counter()
    low_air = 0
    for row in rows:
        ticks = row['end_tick'] - row['tick']
        if row['state']['air'] < 290:
            low_air += ticks
        if row.get('water_recovery'):
            spans[row['water_recovery']] += ticks
            assert row['input_index'] is None
        if row['macro'] in ('turn_left_big','turn_right_big') and ticks == 8:
            delta = (row['end_state']['yaw'] - row['state']['yaw'] + 180) % 360 - 180
            assert abs(abs(delta)-30) < .1, (path, row['tick'],delta)
    states = [initial] + [r['end_state'] for r in rows]
    nav = replay(path)
    recovery = score(path, group_micro_moves=True)
    gray = [r['tick'] for r in rows if (r.get('first_target') or {}).get('cue') == 'gray_trunk']
    clear = [r['tick'] for r in rows if r.get('first_target_action') == 'clear_leaf_screen']
    rejected = [r['tick'] for r in rows if r.get('proposed') == 'chop'
                and r.get('first_target_action') == 'search_instead_of_blind_attack']
    return dict(ticks=result['ticks'], first=result['first_log_tick'], third=result['third_log_tick'],
                recovered=recovery['recovered'], stalls=recovery['recovery_attempts'],
                savanna_views=sum('savanna_x' in r for r in rows),
                landing_checks=sum(r.get('first_target_action') == 'wait_for_landing' for r in rows),
                pickup_sides=sum(r.get('pickup_motion') in ('left', 'right') for r in rows),
                logs=result['final_state']['log'], minimum_life=min(s['life'] for s in states),
                minimum_air=min(s['air'] for s in states), low_air_ticks_estimate=low_air,
                max_horizontal_distance=round(max(math.hypot(s['x']-initial['x'],s['z']-initial['z']) for s in states),2),
                turn_decisions=sum(r['macro'].startswith('turn_') for r in rows),
                chop_ticks=result['action_ticks'].get('chop',0),water_ticks=dict(spans),
                gray_detections=len(gray),first_gray_tick=gray[0] if gray else None,
                leaf_clear_ticks=clear,rejected_blind_chops=len(rejected),
                offline_nav_net=nav['net'],confirmed_exits=nav['confirmed_exits'])


def compare(folder):
    manifest = read(folder/'manifest.json')
    assert read(folder/'complete.json') == manifest['seeds']
    source = manifest['starting_poses_from']
    if source == 'natural':
        raise ValueError('Natural spawns have no paired reference.')
    # The WSL runner can record Linux paths while reports are made on Windows.
    base = folder.parent / Path(source).name
    if not base.exists():
        base = Path(source)
    reference = read(base/'manifest.json')
    for name, sha in reference['files'].items():
        if name.endswith('.pt') and manifest['files'].get(name) != sha:
            raise ValueError(f'Weight mismatch: {name}')
    pairs = []
    for seed in manifest['seeds']:
        before = base/str(seed)
        if not (before/'initial.json').exists():
            before = before/f'argmax_{seed}'
        after = folder/str(seed)
        a,b = [read(c/'initial.json') for c in (before,after)]
        diff = {k:round(b['state'][k]-a['state'][k],5) for k in a['state'] if b['state'][k]!=a['state'][k]}
        pairs.append(dict(seed=seed,initial_difference=diff,matching_pixels=a['pov_sha256']==b['pov_sha256'],
                          before=metrics(before),after=metrics(after)))
    return pairs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    output=json.dumps(compare(folder),indent=2)
    (folder/'paired.json').write_text(output,encoding='utf-8')
    print(output)
