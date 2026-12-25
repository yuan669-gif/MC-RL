$Host.UI.RawUI.WindowTitle = 'Expert BC training (expert_bc07)'
Write-Host 'Route3 multi-head BC training'
Write-Host 'Data: expert_bc07 (train 78101, val 78111; opening head uses teacher18)'
Write-Host 'Log: D:\2027-1\AI\Assignment2\logs\expert_bc_train_78101.log'
& wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh >/dev/null 2>&1 && python -u route3/train_expert_bc.py --batch expert_bc07 --train-maps 78101 --val-maps 78111 --epochs 40 --hidden 128 --seed 0 2>&1 | tee logs/expert_bc_train_78101.log'
Write-Host "TRAIN_WINDOW_EXIT=$LASTEXITCODE"
Read-Host 'Training window finished. Press Enter to close'
