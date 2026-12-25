$Host.UI.RawUI.WindowTitle = 'Official Route 3: formal 10-seed evaluation (action_repeat=1)'
Write-Host 'Official route 3 checkpoint: runs/full_run/ppo/last.pt'
Write-Host '10 fixed seeds, action_repeat=1, two parallel Minecraft workers.'
Write-Host 'Run: runs/route3_eval_formal_20261225'
Write-Host 'Log: D:\2027-1\AI\Assignment2\logs\route3_eval_formal_20261225.log'
& wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2/project/mc_hw && source activate_mc.sh >/dev/null 2>&1 && xvfb-run -a python -u scripts/mcrl.py eval --env minerl --agent policy --checkpoint runs/full_run/ppo/last.pt --action-repeat 1 --workers 2 --run runs/route3_eval_formal_20261225 2>&1 | tee logs/route3_eval_formal_20261225.log'
Write-Host "ROUTE3_EVAL_EXIT=$LASTEXITCODE"
Read-Host 'Route 3 evaluation finished or stopped. Press Enter to close'
