Tracking experiment: selected final wood submission unchanged.
First isolate RGB/pose target recovery with previous weights, then collect 12 mixed expert/student recovery episodes after attacks.
The tracker uses image patch similarity, not guaranteed animal identity, and expires after 160 ticks without a new ready attack.
Privileged information is used only for teacher labels and diagnostic metrics.
Original validation split is unchanged; reused game seeds are development diagnostics, not independent final evaluation.
Only successful, bounded-camera demonstrations enter training; accepted post-attack sample count must be >=12.
Attack readiness weights remain frozen.
See status.txt, pipeline.log, tracking_only/evaluation/, close_evaluation/, clean_demos/recovery_summary.json.
