"""CAL-only freeze and one-shot TEST evaluation for YOLO 03 A/B/C/D."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(N / 'yolo_02_prep'))
sys.path.insert(0, str(N / 'hunt_crop_01'))
sys.path.insert(0, str(RUN / 'src'))

from yolo02_model import TinyYolo02Aux  # noqa: E402
from yolo02_data import CLASSES  # noqa: E402
from yolo03_eval import (eval_frames, new_eval_frames, target_metrics,  # noqa: E402
                         select_target_threshold, controller_candidates,
                         controller_metrics, total_controller)
from yolo03_adapter import Yolo03Vision  # noqa: E402

B = N / 'yolo_02' / 'B' / 'B_final.pt'
PENALTIES = (0.0, 0.10, 0.20, 0.30)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pick_penalty(base, rows):
    """CAL-only: reduce water_empty false release, keep water prey and other bg."""
    base_water = base['water_empty']['background_fp_rate']
    if base_water is not None and base_water <= 1e-12:
        return 0.0, 'no water-empty false releases at CAL baseline; keep filter off'
    base_prey = base['water_prey']['release_rate']
    base_other = base['other_empty']['background_fp_rate'] if 'other_empty' in base else None
    candidates = []
    for p, m in rows.items():
        w = m['water_empty']['background_fp_rate']
        pr = m['water_prey']['release_rate']
        oth = m['other_empty']['background_fp_rate'] if 'other_empty' in m else None
        ok = (w is not None and base_water is not None and w <= base_water)
        if base_prey is not None and pr is not None:
            ok = ok and pr >= base_prey - .03
        if base_other is not None and oth is not None:
            ok = ok and oth <= base_other + .01
        if ok:
            candidates.append((w if w is not None else 1.0, float(p), p, m))
    if not candidates:
        return 0.0, 'no penalty met the CAL guard; use no filter'
    candidates.sort()
    _, _, p, _ = candidates[0]
    return float(p), 'selected by CAL water-empty reduction with prey/other guards'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('cal', 'test'), required=True)
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--frozen', action='store_true')
    args = ap.parse_args()
    if args.split == 'cal':
        if not args.freeze:
            raise SystemExit('CAL evaluation here is for freezing only; use --freeze')
        freeze()
    else:
        if not args.frozen:
            raise SystemExit('TEST requires --frozen')
        test()


def freeze():
    if (RUN / 'FROZEN_SELECTION.json').exists():
        raise SystemExit('FROZEN_SELECTION.json exists; refusing to overwrite a frozen choice')
    if not (RUN / 'weights' / 'best.pt').exists():
        raise SystemExit('missing trained weights/best.pt')
    cal_new = new_eval_frames('cal')
    cal_all = eval_frames('cal', old=True, new=True)
    # Target-score threshold selection on the full CAL pool (old + new).
    b_ckpt = torch_load(B)
    b_model = TinyYolo02Aux()
    b_model.load_state_dict(b_ckpt['state_dict'] if 'state_dict' in b_ckpt else b_ckpt)
    b_model.eval()
    y_ckpt = torch_load(RUN / 'weights' / 'best.pt')
    y_model = TinyYolo02Aux()
    y_model.load_state_dict(y_ckpt['state_dict'])
    y_model.eval()
    b_sel = select_target_threshold(b_model, cal_all)
    y_sel = select_target_threshold(y_model, cal_all)
    # Candidate-level CAL scan: use new CAL scenes (water focus) for filter selection.
    cal_new_cands = {}
    for name, weights in (('A', B), ('C', RUN / 'weights' / 'best.pt')):
        vision = Yolo03Vision(weights, use_water=True, penalty=0.0)
        cal_new_cands[name] = controller_candidates(vision, cal_new)
    penalties = {}
    scans = {}
    for name in ('A', 'C'):
        rows = {}
        for p in PENALTIES:
            # The candidate-score filter runs before the controller's downstream
            # tight 4x area gate; select its strength on score/mass/background
            # candidates, and report the area-qualified layer separately.
            rows[p] = controller_metrics(cal_new_cands[name], cal_new, penalty=p, linked=False,
                                         use_area=False)
        base = rows[0.0]
        chosen, why = pick_penalty(base, rows)
        penalties[name] = chosen
        scans[name] = dict(chosen=chosen, why=why,
                           scans={str(p): total_controller(m) for p, m in rows.items()},
                           groups={str(p): m for p, m in rows.items()})
    frozen = dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        used_test_for_selection=False,
        data=dict(manifest_sha256=sha(RUN / 'manifest.csv'),
                  annotations=sha(RUN / 'data_audit.json')),
        code={str(p): sha(p) for p in sorted((RUN / 'src').glob('*.py'))},
        weights=dict(B_final=dict(path=str(B), sha256=sha(B)),
                     yolo03=dict(path=str(RUN / 'weights' / 'best.pt'),
                                 sha256=sha(RUN / 'weights' / 'best.pt'),
                                 epoch=int(y_ckpt.get('epoch', -1)))),
        target_thresholds=dict(
            B_final=dict(fixed_old=.76, cal_selected=b_sel['threshold'], cal_selection=b_sel),
            yolo03=dict(cal_selected=y_sel['threshold'], cal_selection=y_sel)),
        water_filter=dict(
            selection='CAL new water scenes; candidate-level; no TEST',
            B_final=dict(penalty=penalties['A'], scan=scans['A']),
            yolo03=dict(penalty=penalties['C'], scan=scans['C'])),
        controller_thresholds=dict(new=.55, linked=.47),
        classes=list(CLASSES),
        test_evaluated=False,
    )
    (RUN / 'FROZEN_SELECTION.json').write_text(json.dumps(frozen, indent=2))
    print(json.dumps({k: v for k, v in frozen.items() if k not in ('code',)}, indent=2))


def torch_load(path):
    import torch
    return torch.load(str(path), map_location='cpu')


def test():
    frozen_path = RUN / 'FROZEN_SELECTION.json'
    done = RUN / 'TEST_EVAL_COMPLETE.json'
    if not frozen_path.exists():
        raise SystemExit('missing frozen selection')
    if done.exists():
        raise SystemExit('TEST already evaluated once; refusing to rerun')
    frozen = json.loads(frozen_path.read_text())
    if sha(RUN / 'weights' / 'best.pt') != frozen['weights']['yolo03']['sha256']:
        raise SystemExit('candidate weight changed after freeze')
    frames = eval_frames('test', old=True, new=True)
    new_frames = new_eval_frames('test')
    results = {}
    target = {}
    models = {'B_final': B, 'yolo03': RUN / 'weights' / 'best.pt'}
    for name, path in models.items():
        ckpt = torch_load(path)
        net = TinyYolo02Aux()
        net.load_state_dict(ckpt['state_dict'] if 'state_dict' in ckpt else ckpt)
        net.eval()
        thr_old = .76
        thr_cal = frozen['target_thresholds'][
            'B_final' if name == 'B_final' else 'yolo03']['cal_selected']
        target[name] = dict(fixed_old=target_metrics(net, frames, thr_old),
                            cal_selected=target_metrics(net, frames, thr_cal))
    cands = {}
    for name, path in models.items():
        vision = Yolo03Vision(path, use_water=True, penalty=0.0)
        cands[name] = controller_candidates(vision, frames)
    schemes = {
        'A': ('B_final', 0.0),
        'B': ('B_final', frozen['water_filter']['B_final']['penalty']),
        'C': ('yolo03', 0.0),
        'D': ('yolo03', frozen['water_filter']['yolo03']['penalty']),
    }
    rows = []
    for scheme, (model, penalty) in schemes.items():
        m = controller_metrics(cands[model], frames, penalty=penalty, linked=False, use_area=False)
        ma = controller_metrics(cands[model], frames, penalty=penalty, linked=False, use_area=True)
        ml = controller_metrics(cands[model], frames, penalty=penalty, linked=True, use_area=False)
        results[scheme] = dict(model=model, penalty=penalty, unlinked_no_area=m,
                               unlinked_area=ma, linked_no_area=ml, total=total_controller(m))
        row = dict(scheme=scheme, model=model, penalty=penalty)
        row['water_empty_candidate_fp'] = m.get('water_empty', {}).get('bg_fp')
        row['water_empty_n'] = m.get('water_empty', {}).get('background')
        row['water_empty_candidate_fp_rate'] = m.get('water_empty', {}).get('background_fp_rate')
        row['water_empty_area_fp'] = ma.get('water_empty', {}).get('bg_fp')
        row['water_empty_area_fp_rate'] = ma.get('water_empty', {}).get('background_fp_rate')
        row['water_prey_candidate_released'] = m.get('water_prey', {}).get('released')
        row['water_prey_n'] = m.get('water_prey', {}).get('objects')
        row['water_prey_candidate_recall'] = m.get('water_prey', {}).get('release_rate')
        row['water_prey_area_released'] = ma.get('water_prey', {}).get('released')
        row['water_prey_area_recall'] = ma.get('water_prey', {}).get('release_rate')
        row['land_prey_candidate_released'] = m.get('land_prey', {}).get('released')
        row['land_prey_n'] = m.get('land_prey', {}).get('objects')
        row['land_prey_candidate_recall'] = m.get('land_prey', {}).get('release_rate')
        row['land_prey_area_released'] = ma.get('land_prey', {}).get('released')
        row['land_prey_area_recall'] = ma.get('land_prey', {}).get('release_rate')
        row['other_empty_fp'] = m.get('other_empty', {}).get('bg_fp')
        row['other_empty_n'] = m.get('other_empty', {}).get('background')
        row['old_bg_fp'] = sum(g['bg_fp'] for k, g in m.items() if k not in ('water_empty',))
        row['old_bg_n'] = sum(g['background'] for k, g in m.items() if k not in ('water_empty',))
        if name := target.get(model):
            row['target_sel_threshold'] = frozen['target_thresholds'][
                'B_final' if model == 'B_final' else 'yolo03']['cal_selected']
            row['target_prey_recall'] = name['cal_selected']['summary']['target']['prey_recall']
            row['target_wolf_fp'] = name['cal_selected']['summary']['target']['wolf_fp']
            row['target_bg_fp_rate'] = name['cal_selected']['summary']['target']['background_fp_rate']
            row['target_ap_prey'] = name['cal_selected']['summary']['target']['ap_prey_vs_all']
        rows.append(row)
    (RUN / 'comparison.csv').write_text('')
    with (RUN / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RUN / 'test_metrics.json').write_text(json.dumps(
        dict(schemes=results, target=target, frozen=frozen,
             timestamp=time.strftime('%Y-%m-%d %H:%M:%S'), old_test_maps=[9414, 9415, 9423, 9424],
             new_test_maps=[9869, 9870, 9871]), indent=2))
    (RUN / 'TEST_EVAL_COMPLETE.json').write_text(json.dumps(
        dict(complete=True, used_test_for_selection=False,
             schemes=list(schemes), note='TEST evaluated once after FROZEN_SELECTION.json'),
        indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
