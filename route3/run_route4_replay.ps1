$Host.UI.RawUI.WindowTitle = 'Route 4: record final replay'
Write-Host 'Record one Route-4 hybrid episode for replay evidence'
Write-Host 'seed=607, action_repeat=1, model=weights/best.pt'
Write-Host 'Output: route3/route4_replay/'
& wsl.exe -d Ubuntu-22.04 -- bash -lc "cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh >/dev/null 2>&1 && xvfb-run -a python -u route3/record_route4_replay.py --checkpoint weights/best.pt --out-dir route3/route4_replay --seed 607 --record-every 8 2>&1 | tee logs/route4_replay_607.log"
Write-Host "ROUTE4_REPLAY_EXIT=$LASTEXITCODE"
Read-Host 'Replay recording finished or stopped. Press Enter to close'
