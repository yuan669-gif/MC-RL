"""Render a small set of water false-release and water-prey miss examples after freeze."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(N / 'yolo_02_prep'))
sys.path.insert(0, str(N / 'hunt_crop_01'))
sys.path.insert(0, str(RUN / 'src'))

from yolo03_eval import new_eval_frames, controller_candidates, _release  # noqa: E402
from yolo03_adapter import Yolo03Vision  # noqa: E402
from finalize_yolo03 import B  # noqa: E402

OUT = RUN / 'errors'
WEIGHTS = {'A': B, 'B': B, 'C': RUN / 'weights' / 'best.pt', 'D': RUN / 'weights' / 'best.pt'}


def main():
    frozen = json.loads((RUN / 'FROZEN_SELECTION.json').read_text())
    penalties = {'A': 0.0, 'B': frozen['water_filter']['B_final']['penalty'],
                 'C': 0.0, 'D': frozen['water_filter']['yolo03']['penalty']}
    frames = new_eval_frames('test')
    OUT.mkdir(exist_ok=True)
    index = []
    vision = {}
    for scheme, weights in WEIGHTS.items():
        key = str(weights)
        if key not in vision:
            vision[key] = Yolo03Vision(str(weights), use_water=True, penalty=0.0)
        cands = controller_candidates(vision[key], frames)
        false_frames = []
        miss_frames = []
        for f, cc in zip(frames, cands):
            hits = [d for d in cc if _release(d, f['image'], False, penalties[scheme], use_area=False)]
            if f['group'] == 'water_empty' and hits:
                false_frames.append((f, cc, hits))
            if f['group'] == 'water_prey' and f['objects']:
                box = f['objects'][0][0]
                x1, y1, x2, y2 = [float(v) for v in box]
                inside = [d for d in cc if x1 <= d['cx'] <= x2 and y1 <= d['cy'] <= y2]
                if not any(_release(d, f['image'], False, penalties[scheme], use_area=False) for d in inside):
                    miss_frames.append((f, cc, box))
        false_frames.sort(key=lambda t: max(d['score_raw'] for d in t[2]), reverse=True)
        for n, (f, cc, hits) in enumerate(false_frames[:3]):
            hits.sort(key=lambda d: d['score_raw'], reverse=True)
            im = Image.fromarray(f['image'].copy())
            dr = ImageDraw.Draw(im)
            for d in hits[:3]:
                dr.rectangle([float(v) for v in d['box']], outline=(255, 0, 0), width=1)
                dr.text((float(d['box'][0]), max(0, float(d['box'][1]) - 10)),
                        f"{d['kind']} {d['score_raw']:.2f}", fill=(255, 255, 0))
            name = f'water_empty_{scheme}_{n}.png'
            im.save(OUT / name)
            index.append(dict(scheme=scheme, kind='water_empty_false', image=name,
                              frame_id=f['frame_id'], group=f['group']))
        for n, (f, cc, box) in enumerate(miss_frames[:3]):
            im = Image.fromarray(f['image'].copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([float(v) for v in box], outline=(0, 255, 0), width=1)
            dr.text((float(box[0]), max(0, float(box[1]) - 10)), 'GT', fill=(0, 255, 0))
            name = f'water_prey_miss_{scheme}_{n}.png'
            im.save(OUT / name)
            index.append(dict(scheme=scheme, kind='water_prey_miss', image=name,
                              frame_id=f['frame_id'], group=f['group']))
        print('ERROR_SAMPLES', scheme, 'false', len(false_frames), 'miss', len(miss_frames),
              flush=True)
    (OUT / 'index.json').write_text(json.dumps(index, indent=2))
    print('SAVED_ERRORS', len(index), flush=True)


if __name__ == '__main__':
    main()
