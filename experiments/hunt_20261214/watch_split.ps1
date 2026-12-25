$Host.UI.RawUI.WindowTitle = 'MineRL - Split RGB 03 - 16 epochs'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$log = Join-Path (Get-Location) 'logs\flock_train_03.log'
if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'flock_train_03'))) {
    throw 'Run already exists. Keeping the log and checkpoint.'
}
if ((Get-PSDrive -Name C).Free -lt 7GB) { throw 'Insufficient space on C' }
Write-Host "Log $log"
Write-Host 'RGB animal detection and separate species classification, one training job.'
Write-Host 'Keep this window open during validation until COMPLETE and EXIT 0.'
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -u experiments/hunt_20261214/train_split.py 2>&1' | Tee-Object -FilePath $log
$status = $LASTEXITCODE
"EXIT $status" | Tee-Object -FilePath $log -Append
if ($status -ne 0) { Write-Host 'Stopped with an error. See log.' -ForegroundColor Red }
