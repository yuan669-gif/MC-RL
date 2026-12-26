$Host.UI.RawUI.WindowTitle = 'Route 4: flat overlay full-day seed 607'
Write-Host 'Flattened student overlay full-day verification through submission.agent'
Write-Host 'seed=607, action_repeat=1, one Minecraft process, no outer POV patch'
Write-Host 'Log: D:\2027-1\AI\Assignment2\logs\route4_overlay_flat_607.log'
& wsl.exe -d Ubuntu-22.04 -- bash -lc "cd /mnt/d/2027-1/AI/Assignment2/overlay_flat_test/root && source /home/nxz/mc_hw/activate_mc.sh >/dev/null 2>&1 && xvfb-run -a python -u eval_overlay.py --seed 607 --out /mnt/d/2027-1/AI/Assignment2/AI_SHARED/REPORTS/ROUTE4_OVERLAY_FLAT_SEED607.json 2>&1 | tee /mnt/d/2027-1/AI/Assignment2/logs/route4_overlay_flat_607.log"
Write-Host "ROUTE4_OVERLAY_EVAL_EXIT=$LASTEXITCODE"
Read-Host 'Overlay full-day verification finished or stopped. Press Enter to close'
