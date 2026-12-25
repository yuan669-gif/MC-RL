Evidence guard experiment. Final wood submission unchanged.
Actor weights fixed from round 05; only visual visibility/readiness evidence is trained on new scenes.
Visibility labels use conservative FOV geometry in unobstructed flat scenes; edge cases ignored. They do not establish general occlusion handling.
Near side/vertical misalignment remains negative unless the actual training ray hits a Cow/Pig within 3 blocks.
Movement requires two consecutive current target-visibility predictions. Attack additionally requires two ready observations and cooldown; rejected attacks never refresh tracking memory.
Model validation is separate from training episodes. Reused and fresh game scenarios are reported separately.
Progress: status.txt, pipeline.log; data: evidence_train/diagnostics.json, evidence_validation/diagnostics.json; metrics: training/result.json.
