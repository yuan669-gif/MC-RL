# YOLO 03 Hunt — Run 20261218_01

Date: 2026-12-18. Status: **CAL frozen, one-shot TEST completed, report written**.
This run is offline visual work only. No controller integration, no DAPG, no course
closed-loop map test, and no modification of `survive_day/`, `chop_toward`, the submission
entry, the crop classifier, the wood YOLO artifacts or existing YOLO 02.

## Recommendation (read first)

**Immediate safer candidate: B — frozen `B_final` + the new water candidate-score filter
(`penalty=0.3`).** On the new water-empty TEST frames it reduces candidate-level false
releases from `113/160` (70.6%) to `32/160` (20.0%), a 71.7% relative reduction, and the
area-qualified layer from `19/160` to `0/160`, while the old target-score TEST metrics stay
exactly at B_final's
`234/754` prey detection, `1/126` wolf false releases and `0/1162` background false releases.

**YOLO 03 C/D is not recommended for controller replacement yet.** It raises target-score
prey detection to `497/754` (65.9%) and AP to `0.895` (vs B_final AP `0.872`), but at its
CAL-selected threshold `.52` it produces `9/126` target-score wolf false releases on TEST
(vs B_final `1/126`). That violates the safety comparison. C at B_final's old `.76` threshold
has `0/126` wolf false releases but only `203/754` prey detection and would need a separate
selection decision. The controller-candidate layer cannot prove attack-level acceptance:
no controlled water/shore animal cleared the current 4x attack-area gate in this dataset.

## 1. Audit and baseline reproduction

`baseline/course_water_lookup.json` reproduces the frozen controller score exactly on the two
course failure frames (diagnostic use only; no course frame enters any data pool or selection).

| frame | obj | aux | crop prey | integrated score | old target score | water risk | old 0.76 | trace |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 307/432 | 0.2344 | 0.7821 | 0.5222 | 0.580878 | 0.183297 | 0.8448 | below cut | `attempt`, ready |
| 607/916 | 0.2936 | 0.8347 | 0.5105 | 0.541208 | 0.245057 | 0.4336 | below cut | `attempt`, ready |

B_final hash `42b4aad...e581830`, crop hash `2721bf5...e4dcc` verified. Existing fixed
YOLO 02 hashes and box/mask agreement verified (`data_audit_existing.json`); no old map uses
a course seed.

## 2. New first-batch data

`data_audit.json` passes; `manifest.csv` has 2,000 rows. New maps: `9860–9866` train,
`9867–9868` cal, `9869–9871` test; no course seed.

| split | water empty | other empty | water/shore prey | land prey | wolf/other | total |
|---|---:|---:|---:|---:|---:|---:|
| train | 480 | 240 | 240 | 150 | 90 | 1,200 |
| cal | 160 | 80 | 80 | 50 | 30 | 400 |
| test | 160 | 80 | 80 | 50 | 30 | 400 |
| total | 800 | 400 | 400 | 250 | 150 | 2,000 |

Controlled water arena; pure backgrounds captured before any summon with
`doMobSpawning false`; animal boxes from before/after RGB difference at three camera poses,
not detector proposals. Existing YOLO 02 train/cal/test pools remain their original splits.

## 3. Training and freeze

- One new detector: `TinyYolo02Aux`, 237,960 parameters, strict-loaded from B_final, then
  fine-tuned 12 epochs × 120 steps × batch 16, lr 3e-4, AdamW wd 5e-4, OneCycle 8% warmup,
  gradient clip 10, CPU two threads. 23,040 image inputs.
- Batch start composition: 4 water-pure negatives, 2 other-hard negatives, 4 water/shore
  prey, 2 wolf/other, 4 old YOLO 02 positive replay. The new land-prey train pool was
  collected but is not in this start composition (it is used in CAL/TEST).
- CAL best: epoch 2 (target-score safety rules); epoch records are in
  `train_history.jsonl`. The exact epoch selection/limitation is documented below.
- FROZEN created 20:37:29 before TEST; TEST executed once at 20:39:50. TEST was not used for
  threshold, epoch, penalty or class selection. `FROZEN_SELECTION.json`,
  `TEST_EVAL_COMPLETE.json`, `test_metrics.json`, `comparison.csv` are present.

## 4. TEST results

### 4.1 Old target-score layer (old + new TEST)

| model / threshold | prey detections | prey recall | wolf FP | background FP | other FP | AP | IoU≥0.5 rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| B_final / .76 | 234/754 | 31.0% | 1/126 | 0/1,162 | 5/593 | 0.872 | 88.1% |
| YOLO 03 / .76 (fixed old) | 203/754 | 26.9% | 0/126 | 0/1,162 | 5/593 | 0.895 | 90.7% |
| YOLO 03 / .52 (CAL selected) | 497/754 | 65.9% | 9/126 | 2/1,162 | 55/593 | 0.895 | 90.7% |

New water-prey target recall: B_final `.76` = `0/80`; YOLO 03 fixed `.76` = `3/80`;
YOLO 03 CAL `.52` = `26/80`. Land-prey: B_final `5/50`; YOLO 03 fixed `.76` `8/50`;
YOLO 03 CAL `.52` `18/50`.

### 4.2 Candidate-layer A/B/C/D (no tracking state; see limits)

`water-empty candidate` means any candidate passing the controller score/objectness/mass/
aux/background gates; `area` additionally applies the current tight 4x area gate.

| scheme | detector | penalty | water-empty candidate FP | water-empty area FP | water-prey candidate recall | land candidate recall | other-empty candidate FP |
|---|---|---:|---:|---:|---:|---:|---:|
| A | B_final | 0.0 | 113/160 = 70.6% | 19/160 = 11.9% | 1/80 = 1.25% | 29/50 = 58% | 17/80 = 21.25% |
| B | B_final | 0.3 | 32/160 = 20.0% | 0/160 = 0% | 1/80 = 1.25% | 29/50 = 58% | 17/80 = 21.25% |
| C | YOLO 03 | 0.0 | 13/160 = 8.1% | 0/160 = 0% | 60/80 = 75.0% | 40/50 = 80% | 2/80 = 2.5% |
| D | YOLO 03 | 0.3 | 8/160 = 5.0% | 0/160 = 0% | 58/80 = 72.5% | 40/50 = 80% | 2/80 = 2.5% |

- B vs A: candidate water false reduction 71.7%, area water false 100%; B's target-score
  metrics unchanged. Water-prey candidate detection unchanged at the very low A level.
- D vs C: water candidate false 38.5% relative reduction, water-prey candidate recall
  `60/80 → 58/80` (−2.5 pp), land/other unchanged, target wolf unchanged at `9/126`.
- Area-qualified water-prey recall is 0/80 for all four versions. Controlled animals were
  mostly outside the current 4x area gate; this run cannot establish attack-level water
  animal protection. Land area-qualified recall is 5/50 for A/B and 3/50 for C/D.
- The B and D filters reduce the visual candidate layer; neither changes the old target
  score. C/D's target wolf regression at `.52` is a blocker for recommending them.

## 5. Limitations and next work

1. This is a **controlled-arena first batch**, not natural-birth data. The requested natural
   distribution tracks and the eventual ~10,000-frame expansion are not done.
2. Water backgrounds are not water-dominant on average: median blue fraction 0.113;
   336/800 have >0.3 and 114/800 >0.5. This likely limits water-false learning. The 9860/9861
   maps were collected before the pond-observation platform was added.
3. No new land-prey train frames were sampled in this start batch; the 150 land train frames
   are held for the next batch/eval. All CAL/TEST new groups were evaluated.
4. CAL selected epoch 2 by the pre-existing target-score safety rule; this is an early epoch
   and may not be the best controller-level model. Per-epoch checkpoints and a controller-level
   epoch selection were not retained in this first run.
5. The candidate layer is not the full sequential controller: no tracker/hit/boost state, no
   complete aim/attack sequence. The area comparison is reported separately. No controller
   map re-run or closed-loop acceptance was performed.
6. The old YOLO 02 background set has no water group; historical 0/922 is not evidence about
   water. The course 307/607 frames were diagnostic only.
7. The report recommends B for safety. If the project wants the new detector, C at fixed
   `.76` (wolf 0/126, prey 203/754) or a retrained epoch/threshold with a wolf guard needs a
   new pre-registered run. Do not silently replace B_final with C/D after seeing TEST.

## 6. Reproduction and artifacts

From the repository root with the course WSL environment activated:

```bash
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/audit_baseline.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/preflight.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/audit_existing.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/build_data_manifest.py
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/train_yolo03.py --check
# formal training was started in the visible PowerShell window; no TEST before freeze
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/finalize_yolo03.py --split cal --freeze
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/finalize_yolo03.py --split test --frozen
python experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src/make_error_maps.py
```

Key artifacts:

- [PLAN.md](PLAN.md), [README.md](README.md)
- [FROZEN_SELECTION.json](FROZEN_SELECTION.json)
- [comparison.csv](comparison.csv), [test_metrics.json](test_metrics.json)
- [weights/yolo03.pt](weights/yolo03.pt), [weights/yolo03.json](weights/yolo03.json)
- adapter: [src/yolo03_adapter.py](src/yolo03_adapter.py) (`Yolo03Vision`)
- baseline evidence: [baseline/course_water_lookup.json](baseline/course_water_lookup.json)
- data: [manifest.csv](manifest.csv), [data_audit.json](data_audit.json),
  [data_audit_existing.json](data_audit_existing.json)
- errors: [errors/index.json](errors/index.json)

The frozen chosen detector is `weights/best.pt` (epoch 2); `weights/yolo03.pt` is an
identical copy. For the recommended B deployment, use frozen B_final with the water filter
penalty 0.3 and the adapter path above.
