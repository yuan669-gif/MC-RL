# Unified food and tool development

Complete isolated project assembled from /home/nxz/mc_hw plus AI_homework submission Python modules. Originals are unchanged. integration.json records provenance. baseline/mc_rl is the controller before this tool fix. weights/original.pt is the original submission model; weights/food_v3.pt is experimental and is not promoted.

Tool fix: inventory-driven planning for both wooden tools; observed inventory confirms recipe progress; existing placed workstation is retained; recipe recovery only follows failed actions; survival policy cannot craft/place resources outside the planner. Food is deferred until both tools are complete in this experiment.

Validation: 70 tests, OK, one skipped; tests_tools.log. This does not establish real-game skill success.

Current run: runs/tools_fix_01. status.txt reports TOOL_DIAGNOSTIC, EVALUATING, COMPLETE or FAILED. pipeline.log contains live output. diagnostic/report.json uses supplied three logs and is not a normal-spawn score. evaluation/report.json uses normal empty-inventory spawning, three development seeds, action_repeat=1, 24000-tick horizon. Original weights stay fixed to isolate controller changes.

In WSL:

```bash
cd /home/nxz/mc_hw/experiments/food_tools
cat runs/tools_fix_01/status.txt
tail -f runs/tools_fix_01/pipeline.log
```
