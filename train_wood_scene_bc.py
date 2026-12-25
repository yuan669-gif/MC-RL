"""Matched wood BC comparison. Only the audited scene weights vary by arm."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from prepare_wood_scene_bc import OUT, SCENES, read
from train_wood_balanced import ROOT, ActorCritic, MACROS, save_json, to_tensors


CHECKPOINT = ROOT / 'project/AI_homework/524030910030/524030910030/weights/best.pt'
CHECKPOINT_SHA256 = '3861aa6c68abe0752d9ef6b37c2719d518bd7cdd086b1011e2cacc7b1ddb0fd8'
ARMS = ('plain_bc', 'scene_weighted_bc')
SCENE_MULTIPLIERS = (2., 2., 3.)
SEED = 611
BATCH_SIZE = 128
LEARNING_RATE = 5e-5
CLASS_BALANCE = .35


def load_split(split):
    with np.load(OUT / f'{split}.npz', allow_pickle=False) as archive:
        return dict(archive)


def tensor_inputs(data, index):
    return to_tensors({key: data[key][index] for key in ('vec', 'pov', 'mask')}, 'cpu')


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    truth = data['labels']
    predictions = []
    for start in range(0, len(truth), BATCH_SIZE):
        logits, _ = model(tensor_inputs(data, slice(start, start + BATCH_SIZE)))
        predictions.extend(logits.argmax(-1).tolist())
    correct = np.array(predictions) == truth
    recall = {MACROS[label]: float(correct[truth == label].mean()) for label in np.unique(truth)}
    scenes = {}
    for index, name in enumerate(SCENES):
        group = correct[data['scenes'][:, index]]
        scenes[name] = dict(rows=len(group), accuracy=float(group.mean()) if len(group) else None)
    macro = float(np.mean(list(recall.values())))
    scene_accuracy = [group['accuracy'] for group in scenes.values() if group['accuracy'] is not None]
    score = (macro + float(np.mean(scene_accuracy))) / 2 if scene_accuracy else macro
    return dict(accuracy=float(correct.mean()), macro_recall=macro, scene_accuracy=scenes,
                per_class_recall=recall, selection_score=score)


def save_checkpoint(dest, base, model, epoch, metrics):
    metadata = {**base.get('metadata', {}), 'scene_bc_comparison': dict(arm=dest.name, epoch=epoch, metrics=metrics)}
    candidate = dict(base, wood_state_dict=model.state_dict(), metadata=metadata)
    torch.save(candidate, dest / 'best.tmp')
    (dest / 'best.tmp').replace(dest / 'best.pt')


def run(epochs):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    plan = read(OUT / 'dataset.json')
    train, dev = load_split('train'), load_split('development')
    assert not set(train['seeds']) & set(dev['seeds'])
    assert CHECKPOINT_SHA256 == hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    base = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    labels = train['labels']
    counts = np.bincount(labels, minlength=len(MACROS))
    class_weights = (len(labels) / counts[labels]) ** CLASS_BALANCE
    scene_boost = np.maximum(1., (train['scenes'] * SCENE_MULTIPLIERS).max(axis=1))
    weights = {'plain_bc': class_weights, 'scene_weighted_bc': class_weights * scene_boost}
    models, optimizers, histories, best_epochs, best_scores = {}, {}, {}, {}, {}

    for name in ARMS:
        path = OUT / name
        path.mkdir(exist_ok=False)
        model = ActorCritic(**base['wood_config'])
        model.load_state_dict(base['wood_state_dict'])
        models[name] = model
        optimizers[name] = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        histories[name], best_scores[name] = [], -1.
        save_json(path / 'baseline.json', evaluate(model, dev))

    config = dict(arms=ARMS, epochs=epochs, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, seed=SEED,
                  class_balance=CLASS_BALANCE, weights=dict(zip(SCENES, SCENE_MULTIPLIERS)),
                  overlap='maximum of applicable scene multipliers', split=plan['coverage'],
                  selection='equal weight on validation macro recall and mean accuracy of covered validation scenes',
                  initial_checkpoint_sha256=CHECKPOINT_SHA256, shared_input_order=True,
                  trained_component='wood actor only', training='BC')
    save_json(OUT / 'training.json', config)
    print('WOOD_SCENE_BC_START', json.dumps(config), flush=True)
    started = time.time()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(labels))
        for name in ARMS:
            model, optimizer = models[name], optimizers[name]
            model.train()
            total = 0.
            for start in range(0, len(order), BATCH_SIZE):
                indices = order[start:start + BATCH_SIZE]
                logits, _ = model(tensor_inputs(train, indices))
                losses = F.cross_entropy(logits, torch.as_tensor(labels[indices], dtype=torch.long), reduction='none')
                batch_weights = torch.as_tensor(weights[name][indices], dtype=losses.dtype)
                loss = (losses * batch_weights).sum() / batch_weights.sum()
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite training loss in {name}, epoch {epoch}')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                if epoch == 1 and start == 0:
                    print('WOOD_SCENE_BC_FIRST_UPDATE', name, flush=True)
                total += float(loss.detach()) * len(indices)
            metrics = evaluate(model, dev)
            dest = OUT / name
            selected = metrics['selection_score'] > best_scores[name] + 1e-9
            if selected:
                best_epochs[name] = epoch
                best_scores[name] = metrics['selection_score']
                save_checkpoint(dest, base, model, epoch, metrics)
            entry = dict(epoch=epoch, loss=total / len(labels), selected=selected, **metrics)
            histories[name].append(entry)
            save_json(dest / 'history.json', histories[name])
            print('WOOD_SCENE_BC_EPOCH', name, epoch, f"selection={metrics['selection_score']:.5f}", flush=True)
    summary = dict(epochs=epochs, best_epochs=best_epochs, scores=best_scores,
                   elapsed_seconds=time.time() - started, training_complete=True, game_validation_complete=False,
                   eligible_for_dapg=False)
    save_json(OUT / 'complete.json', summary)
    print('WOOD_SCENE_BC_COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=25)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    run(args.epochs)
