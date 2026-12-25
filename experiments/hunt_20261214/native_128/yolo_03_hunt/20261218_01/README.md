# YOLO 03 Hunt — run 20261218_01

Status at 2026-12-18 20:53: formal fine-tune completed, CAL selection was frozen, and the
one-shot TEST completed. The immediate safer recommendation is **B (B_final + water
filter penalty 0.3)**; YOLO 03 C/D improves detection but fails the target-score wolf
comparison at its CAL-selected threshold. See [REPORT.md](REPORT.md),
[FROZEN_SELECTION.json](FROZEN_SELECTION.json), and [PLAN.md](PLAN.md).

## What this run does

YOLO 03 addresses the YOLO 02 water failure mode while preserving the old detector and the
frozen crop classifier. One new TinyYolo02Aux detector is fine-tuned from
`yolo_02/B/B_final.pt`; the four comparison arms are A (B_final, no filter), B (B_final + water
candidate-score filter), C (YOLO 03, no filter), D (YOLO 03 + filter).

- `src/audit_baseline.py`: reproduces course 307/432 and 607/916 with the frozen B_final and
  crop verifier; writes `baseline/course_water_lookup.json` and the two path evidence images.
- `src/preflight.py`: resource/process/weight-hash checks; writes `preflight.json`.
- `src/audit_existing.py`: verifies the existing fixed YOLO 02 resource hashes and box/mask
  agreement; writes `data_audit_existing.json`.
- `src/collect_new_data.py`: controlled 128px water/hard-scene collection for new maps
  9860–9871; pure backgrounds are captured before any summon, with mob spawning disabled.
- `src/build_data_manifest.py`: strict new-data audit and frame manifest; writes
  `data_audit.json`, `split.json`, and `manifest.csv`.
- `src/water_filter.py`: inspectable blue-mask candidate-score correction.
- `src/yolo03_adapter.py`: independent inference adapter; does not modify `active_hunt.Vision`.
- `src/train_yolo03.py`: strict B_final loading and the single fine-tune.
- `src/yolo03_eval.py` and `src/finalize_yolo03.py`: CAL selection / frozen TEST evaluation.

## New first-batch data

Maps: `9860–9866` train, `9867–9868` cal, `9869–9871` test. No course seed is used.

| split | water empty | other empty | water/shore prey | land prey | wolf/other | total |
|---|---:|---:|---:|---:|---:|---:|
| train | 480 | 240 | 240 | 150 | 90 | 1,200 |
| cal | 160 | 80 | 80 | 50 | 30 | 400 |
| test | 160 | 80 | 80 | 50 | 30 | 400 |
| total | 800 | 400 | 400 | 250 | 150 | 2,000 |

The new pool is controlled-arena data, not natural-birth data. Animal boxes come from
before/after RGB difference at three camera poses, never from detector proposals. The
existing YOLO 02 train/CAL/TEST pools remain separate in their original splits.

## Reproduce

From the repository root in the activated WSL environment:

```bash
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/audit_baseline.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/preflight.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/audit_existing.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/build_data_manifest.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/train_yolo03.py --check
```

The formal training command is the same without `--check` (after ensuring the run has no
prior training outputs and no Java/Minecraft/Python experiment is active). Do not run TEST
until the user confirms training is complete; then run the CAL filter scan/freeze and the
one-shot TEST in `finalize_yolo03.py`.
