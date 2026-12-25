# YOLO 03 Hunt — Run 20261218_01

Status: complete through CAL freeze and one-shot TEST (2026-12-18). Immediate safer
recommendation is B (B_final + water filter); YOLO 03 C/D is not recommended at its
CAL-selected threshold because target-score wolf false releases increased from 1/126 to
9/126. See `REPORT.md`. This file is the execution contract; update it only with real evidence.

## Scope and constraints

- Work root: `D:\2027-1\AI\Assignment2`; WSL mirror `/mnt/d/2027-1/AI/Assignment2`.
- Implement `HANDOFF_DEEPSEEK_HUNT_YOLO03.md` hunting vision only.
- Preserve YOLO 02, `hunt_crop_01`, wood YOLO state under `project/mc_hw`, survival policies,
  `survive_day/`, original `chop_toward`, and submission entries.
- Never use course seeds `11,23,47,83,149,211,307,401,503,607` as training, calibration,
  threshold-selection, augmentation or background data. Course frames are diagnostic only.
- Inference only reads a standard 128×128 RGB frame. No seed/scene/entity/ray/grid/network input.
- Experiments, game collection, inference checks and map tests are serial. A training window is
  required for formal training. Do not modify the controller's wolf/chase/pickup/30-degree/4x area
  rules.
- Active wood YOLO collection is allowed to finish, then remains parked; do not resume its training.

## Map split for new data

Proposed unused non-course maps (all checked against current manifests and course seeds):

- TRAIN: `9860,9861,9862,9863,9864,9865,9866` (7 maps)
- CAL: `9867,9868` (2 maps)
- TEST: `9869,9870,9871` (3 maps)

All new sequences on one map stay in that map's split. Parent IDs and image hashes are retained
across augmentations and any synthetic composites.

## First batch target (to be revised only with evidence)

First batch of new, non-course, de-duplicated frames: about 2,000, with per-group composition
from the handoff: water/shore pure background 800; other hard background 400; water/shore prey
400; land prey 250; wolf/other 150. Existing qualified YOLO 02 local/public train data and the
original CAL/TEST splits are retained as separate pools and reported separately.

New controlled water scenes use the existing `collect_flock.arena` with large water/shore
custom terrain and `doMobSpawning false` for pure backgrounds. Animal frames use before/after
RGB difference masks from controlled summon/remove sequences, not detector proposals. Natural
vs controlled, and pre-specified hard scenes vs natural-distribution tracks, must be tagged
separately in every manifest.

## Four comparison schemes (only one new detector)

- A: frozen `yolo_02/B/B_final.pt`, water filter off.
- B: frozen B_final, water filter on.
- C: YOLO 03, water filter off.
- D: same YOLO 03, water filter on.

Water filter is an independently testable candidate-score correction after the initial
`score` and before sorting. It is not a blanket veto: water-middle animal evidence, crop
prey score, short-term association and recent hits must be retained as diagnostics.
The selection rule is CAL-only. TEST is run once after `FROZEN_SELECTION.json` is written.

## Training plan

- Model: `TinyYolo02Aux`, six classes, λ_aux=0.5; strict load of B_final weights into a new
  trainable instance. The frozen crop classifier is used only by inference adapters.
- Fine-tune: AdamW, weight decay 5e-4, peak lr 3e-4, OneCycle/8% warmup, gradient clip 10,
  one process, CPU two threads. Suggested 12 epochs × 120 steps × batch 16; log actual counts.
- Batch composition (start): 4 water pure negative, 2 other hard negative, 4 real prey with
  water/shore, 2 wolf/other, 4 old training replay with positives. Audit the realized
  composition after augmentation.
- Augment: horizontal flip with boxes; modest brightness/contrast; no vertical flip, no strong
  hue shift. Water colour fidelity checked.
- Save last, CAL-best, optimizer, scheduler, random states, data manifest and hashes. Rotate
  storage to avoid copying every epoch to C:.
- Verify empty-label batches drive objectness, mixed batches have finite loss/gradients, and
  the strict-loaded model's pre-finetune outputs match the baseline implementation.

## Audit/evaluation contract

1. Reproduce course 307 tick 432 and 607 tick 916: old target score (`obj*aux`) and current
   controller score (with crop verifier), candidate box, objectness/aux/class/crop terms and
   attack-area check.
2. Audit every dataset record for class order, xyxy validity, split/map isolation, hash
   uniqueness, parent/source tags and required metadata.
3. Evaluate A/B/C/D on CAL first; select model epoch and water penalty (and any recalibrated
   threshold) there. Then freeze JSON with model/code/data/weight hashes and run TEST once.
4. Report separately: old fixed cut=0.76 and CAL-recalibrated threshold; localization/species
   confusion/prey recall/wolf-other false release/background false alarms; water empty false
   release; water/shore vs land prey recall; candidate tracking/aim/area availability; CPU P50/P95,
   memory, weight and data sizes.
5. Internal acceptance: water empty false release down ≥70% vs A or ≤1%; water/shore and land
   prey recall drops ≤3 pp; single-species drop >5 pp separately reviewed; wolf false release no
   worse than A (target 0); non-water background false positive increase ≤1 pp. If filter has
   no visible gain, prefer C (no filter). Do not tune with TEST.

## Audit result (2026-12-18, offline; course frames diagnostic only)

`baseline/course_water_lookup.json` reproduces the frozen controller score exactly on both
failed course frames. The candidate score is above the linked 0.47 threshold and the logged
trace records `action=attempt` for both. The old target score is below the old 0.76 cut.

| frame | objectness | aux | crop prey | integrated score | old target score | new-water risk (blue rule) | risk after 0.10/0.20/0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 307 / tick 432 | 0.2344 | 0.7821 | 0.5222 | 0.580878 | 0.183297 | 0.8448 | 0.4964 / 0.4119 / 0.3274 |
| 607 / tick 916 | 0.2936 | 0.8347 | 0.5105 | 0.541208 | 0.245057 | 0.4336 | 0.4978 / 0.4545 / 0.4111 |

The 307 frame is almost entirely water (full/centre blue fractions 0.933/1.000); the 607 frame
has centre 0.953, full 0.645 and surrounding ring 0.218. Both attack areas clear the 4x area gate.
The first data audit also confirmed that the existing YOLO 02 fixed pool has no explicit water
background group (historical 0/922 background FP therefore does not cover this failure mode),
and that the frozen B_final and crop verifier hashes match the report.

## Current baseline facts (from existing YOLO 02 report, to be rechecked by audit)

- B_final SHA-256: `42b4aad1eb1f78442c70a8f15a1fcf35ea2731aa11b89bec068529699e581830`.
- Crop verifier SHA-256: `2721bf5b74141bbd65b93de830b9c99a2098af2a3c9a6d971d52f9ae07dcade4`.
- Old TEST (no explicit water group): B_final prey recall 229/624, wolf FP 1/114, background FP
  0/922; these are historical regression references only.
- Course 307 tick 432 and 607 tick 916 are controller-level water false releases despite old
  target scores below 0.76; audit will recompute and record the exact gap.

## Deliverables (this run)

`manifest.csv`, `split.json`, `data_audit.json`, `qa/`, `src/`, `preflight.json`, `baseline/`,
`weights/`, `train.log`, `FROZEN_SELECTION.json`, `comparison.csv`, `errors/`, `REPORT.md`.
Final answer prioritizes water-false-release change, water prey misses, wolf false release and
the recommended version, with report and weight paths. If training is still running only the
supervision window and log path are reported.
