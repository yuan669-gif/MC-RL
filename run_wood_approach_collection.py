"""Collect fixed-action approach pairs with a preassigned map split."""

import json
from pathlib import Path

from collect_wood_pairs import ROOT, main


SPLITS = {33401: 'calibration', 33412: 'calibration', 33422: 'calibration',
          33402: 'validation', 33425: 'validation', 33562: 'validation', 33563: 'validation'}


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    anchors = {}
    for cohort in ('wood_pairs_boundary_20261211', 'wood_pairs_anchored_20261211'):
        manifest = json.loads((ROOT / 'diagnostics' / cohort / 'manifest.json').read_text())
        anchors.update({int(seed): entry for seed, entry in manifest['anchors'].items() if int(seed) in SPLITS})
    main(args.out, list(SPLITS), budget=1300, anchors=anchors, approach_splits=SPLITS)
