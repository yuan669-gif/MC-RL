$Host.UI.RawUI.WindowTitle = 'Route 4: 24-map multi-head BC training'
$train = '78101,78103,78104,78105,78106,78107,78108,78109,78110,78112,78201,78202,78303,78304,78501,78502'
$val = '78102,78111,78203,78204,78301,78302,78503,78504'
Write-Host 'Route 4 24-map multi-head BC training'
Write-Host "train=$train"
Write-Host "val=$val"
Write-Host 'Log: D:\2027-1\AI\Assignment2\logs\route4_train_24map.log'
& wsl.exe -d Ubuntu-22.04 -- bash -lc "cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh >/dev/null 2>&1 && python -u route3/train_expert_bc.py --batch route4_24map --data-dir expert_data --train-maps $train --val-maps $val --opening-from-data --epochs 40 --hidden 128 --seed 0 2>&1 | tee logs/route4_train_24map.log"
Write-Host "ROUTE4_TRAIN_EXIT=$LASTEXITCODE"
Read-Host 'Route 4 training finished. Press Enter to close'
