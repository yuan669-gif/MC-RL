# MC-RL — route3 Expert BC / PPO / DAPG workspace

This branch is `feature/expert-bc`. It contains the route3 expert teacher integration work for
the Minecraft AI assignment.

## Read this first: the Git repository is not a runnable bundle

The repository intentionally excludes large generated artifacts. The following are **not in
Git** and must come from the user's full working directory or a separate artifact copy:

- model weights and checkpoints (`*.pt`, `*.pth`, `*.pt`-similar files)
- training data / labels / rollouts (`*.npz`, `*.npy`, `*.jsonl`)
- Minecraft frame/video/replay files (`*.png`, `*.html`)
- local logs and run directories (`logs/`, `route3/expert_bc*/`)
- the `upstream/` course starter repository (git submodule)

A friend/cloud runner must therefore use a **copy of the full workspace**, or receive the
specific ignored weights/data needed. Do not assume `git clone` alone can run Minecraft.

## Environment

The working environment used here is WSL Ubuntu-22.04 with:

- Python 3.8.20
- MineRL 0.4.4
- OpenJDK 8
- Xvfb for headless Minecraft
- CPU PyTorch (no GPU required for the current small BC model)
- at least ~7 GiB free on C: before starting a map test

Activate the user's environment before Python commands, for example:

```bash
source /home/nxz/mc_hw/activate_mc.sh
```

The exact path may differ on another machine.

## Current learning scope

The current multi-head BC has three expert heads:

| head | action space | data source |
|---|---|---|
| Opening | scan / wood / explore (3) | existing `teacher18` + `teacher18b` |
| HomeShaft | mining/shaft actions (26) | new full-day non-course teacher runs |
| HuntLine | search / pursue (2) | new full-day non-course teacher runs |

The teacher (rule controller) is frozen. The model is a shared-trunk, per-expert-actuator
behavior clone. It is not yet a full low-level replacement for wood/hunt/mine/shelter rules.

## Map count and split

Use **non-course maps only** for training and validation. The ten course seeds
`11, 23, 47, 83, 149, 211, 307, 401, 503, 607` are final diagnostic/evaluation maps only;
never use them to train, choose checkpoints, tune thresholds, or calibrate BC/PPO/DAPG.

Current practical target for the three heads:

- **Minimum viable pilot**: 4 train + 2 validation = 6 full-day non-course maps
- **Minimum delivery**: 8 train + 4 validation = 12 full-day non-course maps
- **Recommended delivery**: **16 train + 8 validation = 24 full-day non-course maps**
- **If time permits**: add 4 never-used non-course maps as a separate held-out test set;
  do not merge these into training

Opening BC already has 8 train + 4 validation maps from the existing `teacher18` pool. The
new full-day maps are primarily for HomeShaft and HuntLine, while also providing more Opening
decisions. A map with no tree or no mining/hunt phase may contribute only Opening labels;
check per-head sample counts before trusting a split.

Each full-day game yields all available heads. Keep the map → batch seed mapping recorded so
train/validation maps never overlap. A known tree-rich non-course seed is more useful than a
random barren map; 79001/79002 were not useful for our shaft/hunt heads (79002 had no tree,
79001 stalled in wood). Prefer existing tree-rich non-course seeds such as 78101, 78102,
78104, 78105, 78111, 78201, 78203, 78502, 78504, and add fresh non-course maps when possible.

## Friend / parallel runner tasks

The computer can run at most **two Minecraft games at once** for this work. Do not start
another map test or training while a game is active. Use unique batch names; do not reuse
`expert_bc07` (running in the user's workspace).

Run one pair of maps through the normal Windows wrapper:

```powershell
python run_map_test.py expert_bc08a route3/expert_bc08 route3/collect_expert_bc_parallel.py `
  --batch expert_bc08 --seeds 78102 78104 --parallel 2
```

Repeat with more unique wrapper names / seed pairs and the same batch if collecting the same
dataset. The parallel helper runs each child under its own Xvfb display and JVM.

After a full-day collection, `route3/expert_bc08/<seed>/expert_data.npz` contains:
`opening_*`, `shaft_*`, and `hunt_*` arrays (where available), plus `expert_collection.json`.
The per-run `expert_bc*` directories are ignored by Git; return those `.npz` files and the
small `result.json` / logs separately.

The compact teacher features are very small (about 8.5 KB per map). If a shared/backup copy
is useful, copy only `expert_data.npz` into `route3/expert_data/` and track that directory;
do not force-add raw frames, replays or model weights (`*.pt` are tens to hundreds of MB and
are excluded deliberately).

## Training

After the data are copied into the same batch directory:

```powershell
python route3/train_expert_bc.py `
  --batch expert_bc08 `
  --train-maps 78102,78104,78107,78108,78109,78110,78201,78203 `
  --val-maps 78105,78111,78502,78504 `
  --epochs 40 --hidden 128 --seed 0
```

`train_expert_bc.py` refuses course seeds and overlapping train/val maps. It trains the shared
trunk plus per-expert heads and writes a checkpoint and JSON report under
`route3/expert_bc_runs/`. Checkpoint/report files are generated artifacts and are ignored by
Git; send the small JSON report separately if coordination requires it.

## Hard rules

1. Never use the ten course seeds for training, checkpoint selection, threshold calibration,
   or PPO/DAPG updates.
2. Do not overwrite or modify existing YOLO 02/03, crop, wood, survival or controller artifacts.
3. Do not run two experiments on one machine unless using the explicit two-game collector;
   never run training concurrently with Minecraft data collection.
4. Do not commit `.npz`, `.pt`, `.jsonl`, logs, frames, replays or large generated files.
5. Mark over-budget experiments as excluded-from-submission; the historical 100-episode limit
   must be reported honestly.
6. PPO/DAPG must not be claimed as successful until they are trained on proper on-policy
   rollouts with a held-out comparison; the current BC pipeline is the first step.

## Current status

- Git initialized at `/D:/2027-1/AI/Assignment2`.
- Feature branch: `feature/expert-bc`; remote: `origin` →
  `git@github.com:yuan669-gif/MC-RL.git`.
- 24 non-course full-day/demo maps have been collected:
  78101–78112, 78201–78204, 78301–78304, 78501–78504.
- Compact features are in `route3/expert_data/` (24 NPZ files, ~1.8 MB total):
  27,838 Opening, 36,141 HomeShaft and 12,751 HuntLine decisions. The manifest records
  per-map counts and source batches.
- The 16/8 map split is recorded in `route3/expert_data/split.json`; the three-head BC
  was trained and is recorded in `route3/ROUTE4_BC_TRAIN.json`.
- Official Route 3 ten-seed evaluation (`action_repeat=1`) is complete:
  median survival 23,987, 8/10 seeds at the 23,800 threshold.
- Route 4 hybrid ten-seed evaluation (`action_repeat=1`) is complete: median survival
  23,998, 10/10 seeds at the 23,800 threshold.
- Teacher-only ablation is also 10/10 at median 23,998, so the learned Opening BC's
  live contribution is NOT yet demonstrated. This limitation is documented honestly in
  `route3/ROUTE4_FINAL_REPORT.md`.
- The route-4 custom entry point is `submission.py`; the final weight copy is
  `weights/best.pt` (local, git-ignored).
- A fresh route-4 replay exists at `route3/route4_replay/route4_seed607.html` (also the
  compressed NPZ under `route3/route4_replay/replays/`). It is a local artifact and is
  git-ignored.
- Remaining research work: wire HomeShaft/HuntLine BC into the live agent, add Manager
  data/BC/DAPG, and prove a positive live learning-component contribution.

The per-map compact feature data can be reproduced from the collection batches; the
original per-run directories remain on disk but are git-ignored.
