"""Detection-target and controller-candidate evaluation for YOLO 03."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(N / 'yolo_02_prep'))
sys.path.insert(0, str(N / 'hunt_crop_01'))
sys.path.insert(0, str(RUN / 'src'))

from yolo02_data import cal_eval, test_eval  # noqa: E402
from yolo02_eval import object_target_scores, select_threshold  # noqa: E402
from eval_yolo02_test import eval_config  # noqa: E402
from yolo03_data import load_new_frames  # noqa: E402
from yolo02_model import PREY  # noqa: E402
from yolo03_adapter import Yolo03Vision  # noqa: E402
from hunt_search import background  # noqa: E402
from tight_hunt import in_reach  # noqa: E402


def new_eval_frames(split):
    out = []
    for f in load_new_frames():
        if f['split'] != split:
            continue
        out.append(dict(image=f['image'], objects=f['objects'], background=not f['objects'],
                        map=f['map'], sequence=f['sequence'], source=f['source'],
                        group=f['group'], tick=f['tick'], frame_id=f['frame_id'],
                        review=f['review'], water_fraction=f['water_fraction']))
    return out


def eval_frames(split, old=True, new=True):
    frames = []
    if old:
        frames.extend(cal_eval() if split == 'cal' else test_eval())
    if new:
        frames.extend(new_eval_frames(split))
    return frames


def target_metrics(model, frames, threshold):
    return eval_config(model, threshold, frames)


def select_target_threshold(model, frames):
    objs, bgs = object_target_scores(model, frames)
    sel = select_threshold(objs, bgs, 0, .01)
    return sel


def controller_candidates(vision, frames):
    """Return per-frame candidates with score_raw and water_risk (penalty 0 at scoring)."""
    out = []
    for f in frames:
        out.append(vision(f['image']))
    return out


def _release(d, im, linked, penalty, use_area=True):
    """Offline candidate release proxy; no tracking state is available."""
    if d.get('kind') not in ('cow', 'pig', 'sheep', 'chicken'):
        return False
    if d.get('cy', 64) < 10 or d.get('cy', 64) > 120:
        return False
    if d.get('wolf', 0.) >= .50 or (d.get('crop_wolf', 0.) > .92 and d.get('wolf', 0.) > .12):
        return False
    if d.get('mass', 0.) < .32 or d.get('aux', 0.) < .27:
        return False
    score = float(d.get('score_raw', d.get('score', 0.))) - float(penalty) * float(d.get('water_risk', 0.))
    if score < (.47 if linked else .55):
        return False
    if d.get('obj', 0.) < (.22 if linked else .29):
        return False
    try:
        if background(im, int(round(d['cx'])), int(round(d['cy']))):
            return False
        if use_area:
            dd = dict(d)
            if not in_reach(dd):
                return False
    except Exception:
        return False
    return True


def controller_metrics(candidates, frames, penalty=0.0, linked=False, use_area=True):
    """Candidate-level controller proxy, grouped by new-data scene groups.

    This is deliberately labelled controller *candidates*: it does not invent
    tracker/hit state.  A frame is a water-empty false release if any prey-like
    candidate passes the requested score/objectness/mass/aux/background gates;
    ``use_area`` additionally applies the current 4x attack-area gate.  Report
    both layers when the tight area gate is downstream of visual selection.
    """
    groups = defaultdict(lambda: dict(frames=0, background=0, bg_fp=0, objects=0, released=0,
                                      by_class=Counter()))
    for f, cands in zip(frames, candidates):
        group = f.get('group', 'old')
        g = groups[group]
        g['frames'] += 1
        is_bg = bool(f.get('background'))
        if is_bg:
            g['background'] += 1
            if any(_release(d, f['image'], linked, penalty, use_area=use_area) for d in cands):
                g['bg_fp'] += 1
        for box, k in f.get('objects', []):
            if int(k) not in PREY:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            inside = [d for d in cands if x1 <= d['cx'] <= x2 and y1 <= d['cy'] <= y2]
            g['objects'] += 1
            if any(_release(d, f['image'], linked, penalty, use_area=use_area) for d in inside):
                g['released'] += 1
    summary = {}
    for group, g in groups.items():
        d = dict(g)
        d['by_class'] = dict(g['by_class'])
        d['background_fp_rate'] = (g['bg_fp'] / g['background']) if g['background'] else None
        d['release_rate'] = (g['released'] / g['objects']) if g['objects'] else None
        summary[group] = d
    return summary


def total_controller(metrics):
    total = dict(frames=0, background=0, bg_fp=0, objects=0, released=0)
    for g in metrics.values():
        for k in total:
            total[k] += g[k]
    total['background_fp_rate'] = total['bg_fp'] / total['background'] if total['background'] else None
    total['release_rate'] = total['released'] / total['objects'] if total['objects'] else None
    return total


def summarize_target(result):
    """Compact JSON-serializable subset of eval_yolo02_test.eval_config output."""
    return dict(summary=result['summary'], by_group=result['by_group'],
                by_map=result['by_map'])


def compare_models(models, frames, target_threshold=.76):
    """models: dict name -> (weights, use_water, penalty). Returns target and candidate tables."""
    out = {}
    for name, (weights, use_water, penalty) in models.items():
        vision = Yolo03Vision(weights, use_water=True, penalty=0.0)
        cands = controller_candidates(vision, frames)
        out[name] = dict(
            controller_unlinked=controller_metrics(cands, frames, penalty=penalty, linked=False),
            controller_linked=controller_metrics(cands, frames, penalty=penalty, linked=True),
            target=None,
        )
    return out
