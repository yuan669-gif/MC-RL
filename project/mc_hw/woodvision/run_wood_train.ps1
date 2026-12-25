param()
$ErrorActionPreference = 'Stop'
$Host.UI.RawUI.WindowTitle = 'woodvision wood_v1 training'
Write-Host 'woodvision wood_v1 formal training'
Write-Host 'Log: D:\2027-1\AI\Assignment2\project\mc_hw\runs\woodvision\wood_v1\train.log'
Write-Host 'The detector runs from scratch on CPU; no Minecraft process is started.'
& wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2/project/mc_hw && source activate_mc.sh && python -u -m woodvision.train --data data/woodvision/v1 --epochs 30 --steps 60 --batch 16 --seed 237 --run runs/woodvision/wood_v1'
Write-Host "TRAINING_PROCESS_EXIT=$LASTEXITCODE"
Read-Host 'Training window finished. Press Enter to close'
