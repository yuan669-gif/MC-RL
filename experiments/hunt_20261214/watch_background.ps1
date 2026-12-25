$Host.UI.RawUI.WindowTitle = 'MineRL - RGB Species 02 - 16 epochs'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$log = Join-Path (Get-Location) 'logs\flock_train_02.log'
if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'flock_train_02'))) {
    throw 'Run already exists. Keeping the log and checkpoint.'
}
if ((Get-PSDrive -Name C).Free -lt 7GB) { throw 'Insufficient space on C' }
Write-Host "Log $log"
Write-Host 'Hard background mining + cow/pig supervision + per-species calibration'
Write-Host 'Keep open until COMPLETE and EXIT 0. Final validation runs after epoch 16.'
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -u experiments/hunt_20261214/train_background.py 2>&1' | Tee-Object -FilePath $log
$status = $LASTEXITCODE
"EXIT $status" | Tee-Object -FilePath $log -Append
if ($status -ne 0) { Write-Host 'Stopped with an error. See log.' -ForegroundColor Red }
