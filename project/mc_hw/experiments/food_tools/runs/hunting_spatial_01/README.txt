Spatial hunting experiment: retain round 05 baseline and readiness .35; no round 06 evidence gate.
New RGB model learns target heatmap, distance and animal/item kind.
Controller aims at current target center, uses one-tick steps to approach, and re-detects after attacks.
Train: 2800-2815; validation: 2840-2847.
Game comparison: both agents action_repeat=1 with a 2400 tick budget, reused seeds 2280-2283 and fresh seeds 2880-2883.
Projection was visually calibrated before training: local camera 130 degrees, correct MC yaw handedness. Incorrect preliminary labels archived and excluded.
Labels assume clear flat arenas; transfer to natural terrain remains unproven.
Status: status.txt. Logs: pipeline.log. Training: training/result.json. Comparisons: baseline_evaluation, close_evaluation, baseline_fresh_evaluation, fresh_evaluation.
Selected final wood submission is unchanged.
