$Host.UI.RawUI.WindowTitle = 'Route 4: teacher-only ablation (10 seeds)'
Write-Host 'Route 4 ablation: frozen teacher without learned Opening BC'
Write-Host '10 official seeds, action_repeat=1, two worker processes'
Write-Host 'Log: D:\2027-1\AI\Assignment2\logs\route4_teacher_ablation.log'
& wsl.exe -d Ubuntu-22.04 -- bash -lc "cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh >/dev/null 2>&1 && xvfb-run -a python -u route3/eval_route4_parallel.py --agent-kind teacher --out route3/expert_bc_runs/route4_teacher_eval_20261226.json --workers 2 --action-repeat 1 2>&1 | tee logs/route4_teacher_ablation.log"
Write-Host "ROUTE4_TEACHER_ABLATION_EXIT=$LASTEXITCODE"
Read-Host 'Teacher-only ablation finished or stopped. Press Enter to close'
