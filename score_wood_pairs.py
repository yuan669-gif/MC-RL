"""Read-only diagnostic for the old frozen crosshair classifier on matched poses."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_wood_crosshair import CrosshairNet


def main(folder, checkpoint):
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = CrosshairNet().eval()
    model.load_state_dict(saved['state_dict'])

    index = json.loads((folder / 'selected_index.json').read_text())
    groups = []
    for seed in sorted({sample['seed'] for sample in index}):
        samples = [sample for sample in index if sample['seed'] == seed]
        with np.load(folder / str(seed) / 'frames.npz') as data:
            images = data['pov'][[sample['row'] for sample in samples]]
        with torch.inference_mode():
            scores = model(torch.from_numpy(images)).sigmoid().tolist()
        for sample, score in zip(samples, scores):
            groups.append(dict(sample, old_choppable_probability=score))

    center = [item for item in groups if item['same_target'] and
              item['metadata']['yaw_offset'] == item['metadata']['pitch_offset'] == 0]
    compact = [dict(seed=item['seed'], distance=item['full_ray']['distance'],
                    label=item['targets']['joint_choppable'], score=item['old_choppable_probability'])
               for item in center]
    report = dict(samples=groups, center_pairs=compact, threshold=saved['config']['threshold'],
                  note='Some map seeds were previously used for development. Frozen-model diagnostics only.')
    (folder / 'old_model_scores.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(compact, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    main(args.folder, args.checkpoint)
