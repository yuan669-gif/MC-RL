param()
$ErrorActionPreference = 'Stop'
$Host.UI.RawUI.WindowTitle = 'YOLO 03 hunt fine-tune (supervision)'
Write-Host 'YOLO 03 hunt fine-tune from frozen B_final'
Write-Host 'Log: D:\2027-1\AI\Assignment2\experiments\hunt_20261214\native_128\yolo_03_hunt\20261218_01\train.log'
Write-Host 'No Minecraft process is started by this training window.'
& wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2/experiments/hunt_20261214/native_128/yolo_03_hunt/20261218_01/src && source /home/nxz/mc_hw/activate_mc.sh && python -u train_yolo03.py'
Write-Host "TRAINING_PROCESS_EXIT=$LASTEXITCODE"
Read-Host 'Training window finished. Press Enter to close'
