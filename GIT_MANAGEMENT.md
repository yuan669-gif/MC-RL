# Git management

This repository is the working history for the Assignment 2 Minecraft project. Because the
working tree contains tens of gigabytes of Minecraft data, rollouts, frames, model weights
and rendered replays, source and reports are versioned while large generated artifacts stay
on disk and are excluded by the root `.gitignore`.

## Repositories and branches

- Root repository: source, analysis scripts, reports and small metadata under this directory.
- `upstream/repository`: the course starter repository is kept as the `upstream` git submodule
  (it has its own `.git` and remote). Update it only through its own git workflow.
- Main branch: `main`.
- New BC/PPO/DAPG work is developed on `feature/expert-bc` and merged only after evidence is reviewed.

## What is intentionally not in git

- `*.npz`, `*.npy`, `*.parquet`, `*.pt`, `*.pth`, `*.ckpt`, `*.pkl`: datasets, rollouts, weights.
- `*.jsonl`, `*.csv`, `*.tsv`, `*.log`: generated per-run records and logs.
- `*.png`, `*.jpg`, `*.html`: frames, contact sheets and replay pages.
- `*.pptx`, `*.pdf`, `*.docx`, `*.xlsx`: course slides/decks.
- `logs/`, `__pycache__/`, virtual environments and downloaded template bundles.

Small source/config JSON files are tracked. If a generated JSON needs to be preserved for a
claim, prefer a small report/selection file or write it to a tracked non-generated path.

## Commands

```powershell
git status
git diff
git log --oneline --decorate -10
git switch main
git switch feature/mc-rl-bc
git add <files>
git commit -m "bc: ..."
```

The working tree is large; avoid `git add -A` blindly after creating new run outputs. Check
`git status --short` and use `git check-ignore <path>` for any large artifact.

## Evidence policy

Training/evaluation results remain valid only with their run directory on disk. Git records
the code, configs and reports; replay/data files are linked from reports by path rather than
committed. Do not claim a result from an ignored artifact unless the run and its logs are
still present and the experiment budget/split was respected.
