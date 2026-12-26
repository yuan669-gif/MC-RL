$Host.UI.RawUI.WindowTitle = 'Route 4: 10-seed evaluation with skill tracking'
Write-Host 'Route 4 10-seed evaluation with Observer skill milestones'
Write-Host 'seeds=official 10, action_repeat=1, workers=2'
Write-Host 'Log: D:\2027-1\AI\Assignment2\logs\route4_skills_eval_20261226.log'
& wsl.exe -d Ubuntu-22.04 -- bash -lc "cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh >/dev/null 2>&1 && xvfb-run -a python -u route3/eval_route4_parallel.py --checkpoint route3/expert_bc_runs/bc_route4_24map_e40_h128_s0.pt --out route3/expert_bc_runs/route4_skills_eval_20261226.json --workers 2 --action-repeat 1 2>&1 | tee logs/route4_skills_eval_20261226.log"
Write-Host "ROUTE4_SKILLS_EVAL_EXIT=$LASTEXITCODE"
Read-Host 'Route 4 skill evaluation finished or stopped. Press Enter to close'
