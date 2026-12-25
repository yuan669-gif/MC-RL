"""Build one map-disjoint BC dataset with audited scene flags for weighting."""

import hashlib
import json
import math
import re
from collections import deque

import numpy as np

from train_wood_balanced import ROOT, EXP, MACROS, save_json


OUT = ROOT / 'experiments/wood_scene_bc_20261211'
HISTORY = ROOT / 'diagnostics/wood_input_audit_20261210'
AUDITED = ('wood_audited_20261210', 'wood_crosshair_data_20261210', 'wood_crosshair_guided_20261210')
AUDIT_DEV_MAPS = {33402, 33416, 33417, 33426, 33427}
GAME_MAPS = [32149, 32211, 33601, 33602, 33603, 33604]
SCENES = ('obstacle_recovery', 'continuous_chop', 'pickup_after_chop')
MOVE = {'forward', 'forward_jump', 'back'}
AIM = {'turn_left', 'turn_right', 'turn_left_big', 'turn_right_big', 'look_up', 'look_down', 'look_level'}
WOOD_ACTIONS = MOVE | AIM | {'chop', 'attack'}
INPUTS = ('vec', 'pov', 'mask', 'labels')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def grab(archive):
    with np.load(archive, allow_pickle=False) as data:
        return {key: data[key] for key in INPUTS}


def xy(state):
    return state['x'], state['z']


def net_motion(first, last):
    return math.dist(xy(first['state_before']), xy(last['state_after']))


def on_log(row):
    ray = row['provenance'].get('ray')
    return bool(ray and ray['hit'] == 'block' and ray['type'] == 'log' and ray['distance'] <= 4)


def scene_flags(rows):
    flags = np.zeros((len(rows), len(SCENES)), dtype=bool)
    verified_chops = [row['executed_macro'] == 'chop' and on_log(row) for row in rows]
    last_movement_stalls = deque(maxlen=2)
    last_verified_chop = None
    for index, row in enumerate(rows):
        executed = row['executed_macro']
        following = rows[index:index + 5]
        label_executed = row['label'] == executed
        recently_stalled = (len(last_movement_stalls) == 2 and
                            last_movement_stalls[0][0] >= index - 4 and
                            all(stalled for _, stalled in last_movement_stalls))
        if label_executed and executed in (MOVE | AIM) and recently_stalled:
            # Count only stalls after actual locomotion, and require a moving
            # recovery within four further macro decisions. Turning in place
            # during ordinary aiming does not constitute a stall.
            flags[index, 0] = any(
                candidate['executed_macro'] in MOVE and net_motion(row, candidate) >= .5
                for candidate in following
            )
        if label_executed and verified_chops[index]:
            flags[index, 1] = ((index > 0 and verified_chops[index - 1]) or
                               (index + 1 < len(rows) and verified_chops[index + 1]))
        if label_executed and executed in MOVE and last_verified_chop is not None and index - last_verified_chop <= 6:
            for candidate in following[:3]:
                if candidate['executed_macro'] in ('chop', 'attack'):
                    break
                if candidate['state_after']['log'] > row['state_before']['log']:
                    flags[index, 2] = True
                    break
        if executed in MOVE:
            last_movement_stalls.append((index, net_motion(row, row) < .15))
        elif executed in ('chop', 'attack'):
            last_movement_stalls.clear()
        if verified_chops[index]:
            last_verified_chop = index
    return flags


def attach(data, seed, flags=None):
    labels = data['labels']
    n = len(labels)
    assert data['vec'].shape == (n, 61) and data['pov'].shape == (n, 64, 64, 3)
    assert data['mask'].shape == (n, len(MACROS))
    if flags is None:
        flags = np.zeros((n, len(SCENES)), dtype=bool)
    allowed = np.array([name in WOOD_ACTIONS for name in MACROS])
    mask = data['mask'].astype(bool) & allowed
    # Preserve the specialist wood action interface in both experiment arms.
    clipped = np.clip(labels, 0, len(MACROS) - 1)
    keep = (labels >= 0) & (labels < len(MACROS)) & mask[np.arange(n), clipped]
    data = dict(data, mask=mask, seeds=np.full(n, seed, dtype=np.int32), scenes=flags)
    return {key: array[keep] for key, array in data.items()}


def replay_flags(episode_path, seed, historical):
    """Recover actual action and post-action state from older aligned replays."""
    prefix = '/home/nxz/'
    assert episode_path.startswith(prefix)
    path = ROOT / 'project' / episode_path[len(prefix):]
    replay = path.parent / 'replays' / f'teacher_wood_seed{seed}.npz'
    if not replay.is_file() or not path.is_file():
        return None, None
    original = grab(path)
    with np.load(replay, allow_pickle=False) as archive:
        meta = json.loads(archive['meta'].item())
        images = archive['frames']
    assert meta['seed'] == seed
    states = meta['trace']
    assert len(states) == len(images) == len(original['labels']) + 1 and states[0]['macro'] == 'reset'
    assert np.array_equal(images[:-1], original['pov']), replay
    rows = []
    for label, (before, after) in zip(original['labels'], zip(states, states[1:])):
        raw_ray = re.fullmatch(r'block:log@([0-9.]+)', before.get('ray') or '')
        ray = dict(hit='block', type='log', distance=float(raw_ray.group(1))) if raw_ray else None
        rows.append(dict(label=MACROS[label], executed_macro=after['macro'], state_before=before,
                         state_after=after, provenance={'ray': ray}))
    keep = np.array([MACROS[label] in WOOD_ACTIONS for label in original['labels']])
    assert np.array_equal(original['labels'][keep], historical['labels']), replay
    assert np.array_equal(original['pov'][keep], historical['pov']), replay
    return scene_flags(rows)[keep], str(replay.relative_to(ROOT))


def load_existing():
    groups = {'train': [], 'development': []}
    sources = []

    def add(data, seed, split, source, flags=None, scene_source=None):
        part = attach(data, seed, flags)
        if len(part['labels']):
            groups[split].append(part)
            sources.append(dict(seed=seed, split=split, source=source, rows=len(part['labels']),
                                scene_source=scene_source,
                                scene_counts=dict(zip(SCENES, part['scenes'].sum(axis=0).tolist()))))

    history_index = read(HISTORY / 'audit.json')
    for old, split in [('train', 'train'), ('heldout', 'development')]:
        historical = grab(HISTORY / f'{old}_diagnostic_data.npz')
        offset = 0
        for episode in history_index[old]['episodes']:
            end = offset + episode['samples']
            seed = int(re.search(r'wood_(\d+)\.npz$', episode['path']).group(1))
            part = {key: values[offset:end] for key, values in historical.items()}
            flags, replay = replay_flags(episode['path'], seed, part)
            add(part, seed, split, episode['path'], flags, replay)
            offset = end
        assert offset == len(historical['labels'])

    corrections = EXP / 'corrections'
    for episode in read(corrections / 'complete.json')['episodes']:
        seed = episode['seed']
        path = corrections / f'wood_{seed}.npz'
        data = grab(path)
        assert len(data['labels']) == episode['samples']
        add(data, seed, episode['split'], str(path.relative_to(ROOT)))

    for name in AUDITED:
        cohort = ROOT / 'diagnostics' / name
        assert (cohort / 'complete.json').is_file()
        manifest = read(cohort / 'manifest.json')
        assert manifest['expert_source_sha256'] == hashlib.sha256(
            (EXP / 'code/final_bc_wood/expert.py').read_bytes()).hexdigest()
        for seed in manifest['seeds']:
            folder = cohort / str(seed)
            rows = [json.loads(line) for line in (folder / 'records.jsonl').read_text().splitlines()]
            path = folder / 'student.npz'
            data = grab(path)
            with np.load(path, allow_pickle=False) as checked:
                executed = checked['executed']
            assert len(rows) == len(data['labels']) == len(executed)
            for i, row in enumerate(rows):
                assert (row['row'] == i and row['label_index'] == data['labels'][i] and
                        row['executed_macro'] == MACROS[executed[i]])
                assert row['frame_sha256'] == hashlib.sha256(data['pov'][i].tobytes()).hexdigest()
                if i:
                    assert rows[i - 1]['post_frame_sha256'] == row['frame_sha256']
            split = 'development' if seed in AUDIT_DEV_MAPS else 'train'
            add(data, seed, split, str(path.relative_to(ROOT)), scene_flags(rows),
                str((folder / 'records.jsonl').relative_to(ROOT)))
    return {split: {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            for split, parts in groups.items()}, sources


def main():
    if (OUT / 'training.json').exists() or any((OUT / name).exists() for name in ('plain_bc', 'scene_weighted_bc')):
        raise RuntimeError('Cannot rebuild the split after training has started.')
    data, sources = load_existing()
    maps = {split: sorted(set(group['seeds'].tolist())) for split, group in data.items()}
    assert not (set(maps['train']) & set(maps['development']))
    assert not (set(GAME_MAPS) & (set(maps['train']) | set(maps['development'])))
    coverage = {split: dict(rows=len(group['labels']), scene_counts=dict(zip(SCENES, group['scenes'].sum(axis=0).tolist())),
                            scene_maps={scene: sorted(set(group['seeds'][group['scenes'][:, i]].tolist()))
                                        for i, scene in enumerate(SCENES)}) for split, group in data.items()}
    if not all(coverage['train']['scene_counts'].values()):
        raise RuntimeError(f'No verified training examples for one or more scenes: {coverage}')
    OUT.mkdir(exist_ok=True)
    for split, group in data.items():
        temp = OUT / f'{split}.tmp.npz'
        np.savez_compressed(temp, **group)
        temp.replace(OUT / f'{split}.npz')
    report = dict(maps=maps, coverage=coverage, sources=sources,
        game_protocol=dict(seeds=GAME_MAPS, tick_budget=2400, action_repeat=1, mode='argmax',
            observations='standard RGB, standard state and legal-action mask',
            first_log='fraction of maps with at least one log in inventory before the tick budget',
            recovery='after two consecutive issued locomotion macros with under 0.15 blocks each, at least 0.5 blocks of net horizontal advance during the next five macros, with life and air gates intact',
            recovery_score='report rates and denominators for both arms; a missing stall denominator is inconclusive',
            advance_to_dapg='both first-log and obstacle recovery rates exceed plain BC in paired game runs'),
        provenance='Historical labels without audited action/outcome linkage stay ordinary. Scene flags are loss weights only.')
    save_json(OUT / 'dataset.json', report)
    print('WOOD_SCENE_DATA_READY', json.dumps(coverage), flush=True)


if __name__ == '__main__':
    main()
