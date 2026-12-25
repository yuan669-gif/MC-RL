$ErrorActionPreference='Stop'
$Host.UI.RawUI.WindowTitle='MineRL YOLO 04 - Hunt training'
Set-Location -LiteralPath 'D:\2027-1\AI\Assignment2'
$log='experiments/hunt_20261214/native_128/hunt04/train.log'
if ((Get-PSDrive C).Free -lt 7GB -or (Test-Path $log)) {throw 'Low space or log exists'}
Write-Host "Training 16 epochs. Log $log"
& wsl.exe -d Ubuntu-22.04 --exec bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && set -o pipefail && python -B -u experiments/hunt_20261214/train_hunt04.py 2>&1 | tee -a experiments/hunt_20261214/native_128/hunt04/train.log'
$code=$LASTEXITCODE
Write-Host "TRAINING_EXIT=$code"
Add-Content -LiteralPath $log -Value "TRAINING_EXIT=$code" -Encoding ascii
