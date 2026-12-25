$Host.UI.RawUI.WindowTitle = 'Official Route 3 DAPG trial'
Write-Host 'Official route 3 trial (BC init + PPO with BC auxiliary loss)'
Write-Host 'BC init: runs/full_run/bc/bc.pt; total ticks: 100000; new run: runs/route3_try_20261225'
Write-Host 'Log: D:\2027-1\AI\Assignment2\logs\route3_try_20261225.log'
& wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2/project/mc_hw && source activate_mc.sh >/dev/null 2>&1 && python -u scripts/mcrl.py ppo --env minerl --device cpu --num-envs 1 --init runs/full_run/bc/bc.pt --total-ticks 100000 --bc-coef 0.5 --bc-decay 0.97 --run runs/route3_try_20261225 2>&1 | tee logs/route3_try_20261225.log'
Write-Host "ROUTE3_TRIAL_EXIT=$LASTEXITCODE"
Read-Host 'Route 3 trial finished or stopped. Press Enter to close'
