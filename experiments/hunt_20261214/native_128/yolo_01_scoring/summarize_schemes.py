"""Combine scheme 1/2 (fixed .40 and CAL-selected) with scheme 3 (CAL-selected)."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORE = json.loads((HERE / 'score_metrics.json').read_text())
METRICS = SCORE['results']
TRACK = list(csv.DictReader((HERE / 'tracker_metrics.csv').open()))
TRACK_SEL = json.loads((HERE / 'tracker_selection.json').read_text())


def s3(split):
    out = {}
    for r in TRACK:
        if r['split'] == split:
            out[r['group']] = dict(n=int(r['n']), presence=int(r['presence']),
                                   presence_rate=float(r['presence_rate']),
                                   fresh=int(r['fresh']), fresh_rate=float(r['fresh_rate']),
                                   fp=int(r['fp']), fp_rate=float(r['fp_rate']))
    return out


def main():
    for split in ('test', 'cal'):
        s3d = s3(split)
        for mode, key in (('fixed040', 'at_040'), ('cal_selected', '')):
            s1 = {r['group']: r for r in METRICS['1'][f'{split}_{key}' if key else split]}
            s2 = {r['group']: r for r in METRICS['2'][f'{split}_{key}' if key else split]}
            rows = []
            for group in ('cow', 'pig', 'normal_sheep', 'red_sheep', 'near', 'far', 'moving',
                          'empty', 'hard'):
                a = s1[group]
                b = s2[group]
                c = s3d[group]
                background = group in ('empty', 'hard')
                rows.append(dict(
                    split=split, mode=mode, group=group, n=a['n'],
                    s1_threshold=(.40 if mode == 'fixed040' else METRICS['1']['selected']['threshold']),
                    s2_threshold=(.40 if mode == 'fixed040' else METRICS['2']['selected']['threshold']),
                    s3_retain=TRACK_SEL['retain_threshold'], s3_grace_ticks=TRACK_SEL['grace_ticks'],
                    s1_presence_rate=a['top_present_rate'], s1_strict_rate=a['strict_rate'],
                    s2_presence_rate=b['top_present_rate'], s2_strict_rate=b['strict_rate'],
                    s3_presence_rate=c['presence_rate'], s3_fresh_rate=c['fresh_rate'],
                    s1_fp_rate=(a['fp_rate'] if background else ''),
                    s2_fp_rate=(b['fp_rate'] if background else ''),
                    s3_fp_rate=(c['fp_rate'] if background else ''),
                    s3_note=('active box localizes target mask' if not background else 'single-frame false acquisition; no retention stream'),
                ))
            with (HERE / f'{split}_scheme_comparison_{mode}.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    # class probability tables for schemes 1/2
    for split in ('cal', 'test'):
        rows = []
        for scheme in ('1', '2'):
            for r in METRICS[scheme][split + '_class']:
                rows.append(dict(split=split, scheme=scheme, **r))
        with (HERE / f'{split}_class_probabilities.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    selection = dict(
        criterion=SCORE['selection_criterion'],
        scheme1=METRICS['1']['selected'], scheme2=METRICS['2']['selected'],
        scheme3=TRACK_SEL,
        note='Fixed-.40 table is the controlled scoring comparison; cal_selected table uses the CAL-only threshold criterion '
             '(scheme1 optimum .32, scheme2 .40).  Scheme 3 inherits scheme-2 threshold .40 and adds CAL-selected tracker parameters.',
    )
    (HERE / 'scheme_selection.json').write_text(json.dumps(selection, indent=2))
    print('wrote comparisons')


if __name__ == '__main__':
    main()
