"""Short wood-only BC using map-disjoint examples."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train_wood_scene_bc import BATCH_SIZE, CLASS_BALANCE, SEED, evaluate, load_split, tensor_inputs
from train_wood_balanced import ActorCritic, MACROS, ROOT, save_json
from final_bc_wood.features import INVENTORY_ITEMS, VECTOR_NAMES
from prepare_wood_scene_bc import GAME_MAPS, OUT as DATASET, SCENES
from wood_close_signal import CHECKPOINT_SOURCE, FrozenTrunkSignal
from wood_single_controller import NEAR_TRUNK_WIDTH


CHECKPOINT = DATASET / 'plain_bc/best.pt'
LEARNING_RATE = 2e-5
LEVEL_PENALTY = .15
LEVEL_INDEX = MACROS.index('look_level')
PITCH_INDEX = next(i for i, (name, _) in enumerate(VECTOR_NAMES) if name == 'pitch')
LOG_INDEX = len(VECTOR_NAMES) + 2 + INVENTORY_ITEMS.index('log')


def first_action_flags(data, cue, single_pickup=False):
    flags = np.zeros(len(data['labels']), dtype=bool)
    approach_width = NEAR_TRUNK_WIDTH if single_pickup else 5
    for index in np.flatnonzero(data['vec'][:, LOG_INDEX] == 0):
        action = MACROS[data['labels'][index]]
        target = cue.first_target(data['pov'][index], close_range=single_pickup)
        if target is None:
            continue
        horizontal = target['x'] - 31.5
        vertical = target['y'] - 31.5
        if abs(horizontal) > 1.5:
            expected = ('turn_right', 'turn_right_big') if horizontal > 0 else ('turn_left', 'turn_left_big')
        elif abs(vertical) > max(2., .18 * target['height']):
            expected = ('look_down',) if vertical > 0 else ('look_up',)
        elif target['width'] < approach_width:
            expected = ('forward', 'forward_jump')
        else:
            expected = ('chop', 'attack')
        flags[index] = action in expected
    return flags


def run(out, epochs, checkpoint=CHECKPOINT, single_pickup=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train, dev = load_split('train'), load_split('development')
    train_maps, dev_maps = set(train['seeds'].tolist()), set(dev['seeds'].tolist())
    assert train_maps.isdisjoint(dev_maps)
    assert (train_maps | dev_maps).isdisjoint(GAME_MAPS)
    out.mkdir(parents=True, exist_ok=False)
    log_prefix = 'WOOD_SINGLE_BC' if single_pickup else 'WOOD_LEVEL_BC'
    learning_rate = 1e-5 if single_pickup else LEARNING_RATE
    print(f'{log_prefix}_PREPARING', flush=True)

    base = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cue = FrozenTrunkSignal(ROOT / CHECKPOINT_SOURCE)
    focused = first_action_flags(train, cue, single_pickup)
    recovery = train['scenes'][:, SCENES.index('obstacle_recovery')]
    labels = train['labels']
    level = np.abs(train['vec'][:, PITCH_INDEX]) * 90 <= .75
    idle_labels = level & (labels == LEVEL_INDEX)
    rows = np.flatnonzero(~idle_labels)
    counts = np.bincount(labels[rows], minlength=len(MACROS))
    weights = (len(rows) / np.maximum(1, counts[labels])) ** CLASS_BALANCE
    weights *= np.where(focused | recovery, 1.8, 1.)
    assert focused.any() and recovery.any()
    action_ids, action_counts = np.unique(labels[focused], return_counts=True)
    config = dict(epochs=epochs, learning_rate=learning_rate, level_penalty=LEVEL_PENALTY,
                  single_pickup=single_pickup, source_checkpoint=str(checkpoint),
                  training_rows=len(rows), dropped_noop_labels=int(idle_labels.sum()),
                  first_action_rows=int(focused.sum()), recovery_rows=int(recovery.sum()),
                  first_action_counts={MACROS[index]: int(count) for index, count in zip(action_ids, action_counts)},
                  first_action_maps=sorted(set(train['seeds'][focused].tolist())),
                  train_maps=sorted(train_maps), development_maps=sorted(dev_maps),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    save_json(out / 'training.json', config)
    print(f'{log_prefix}_START', json.dumps(config), flush=True)

    model = ActorCritic(**base['wood_config'])
    model.load_state_dict(base['wood_state_dict'])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    save_json(out / 'baseline.json', evaluate(model, dev))
    best, history = -1., []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(rows)
        total = 0.
        for start in range(0, len(order), BATCH_SIZE):
            ids = order[start:start + BATCH_SIZE]
            logits, _ = model(tensor_inputs(train, ids))
            primary = F.cross_entropy(logits, torch.as_tensor(labels[ids], dtype=torch.long), reduction='none')
            idle_prob = logits.softmax(-1)[:, LEVEL_INDEX].clamp(max=1 - 1e-6)
            idle_loss = -torch.log1p(-idle_prob) * torch.as_tensor(level[ids])
            loss = (primary * torch.as_tensor(weights[ids], dtype=logits.dtype)).mean() + LEVEL_PENALTY * idle_loss.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if epoch == 1 and start == 0:
                print(f'{log_prefix}_FIRST_UPDATE', flush=True)
            total += loss.item() * len(ids)
        metrics = evaluate(model, dev)
        selected = metrics['selection_score'] > best
        if selected:
            best = metrics['selection_score']
            meta = dict(base.get('metadata', {}))
            tag = 'wood_single_bc' if single_pickup else 'wood_level_bc'
            meta[tag] = dict(epoch=epoch, metrics=metrics)
            torch.save(dict(base, wood_state_dict=model.state_dict(), metadata=meta), out / 'best.tmp')
            (out / 'best.tmp').replace(out / 'best.pt')
        history.append(dict(epoch=epoch, loss=total / len(order), selected=selected, **metrics))
        save_json(out / 'history.json', history)
        print(f'{log_prefix}_EPOCH', epoch, f'loss={history[-1]["loss"]:.5f} score={metrics["selection_score"]:.5f}', flush=True)
    save_json(out / 'complete.json', dict(training_complete=True, epochs=epochs, game_validation_complete=False))
    print(f'{log_prefix}_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--single-pickup', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    run(args.out, args.epochs, args.checkpoint, args.single_pickup)
