$Host.UI.RawUI.WindowTitle = 'MineRL - Sheep RGB - 16 epochs'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$log = Join-Path (Get-Location) 'logs\flock_train_01.log'
if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'flock_train_01'))) {
    throw 'Run already exists. Preserving the log and model.'
}
if ((Get-PSDrive -Name C).Free -lt 7GB) { throw 'Not enough space on C' }
Write-Host "Log $log"
Write-Host 'Preparing the frozen detector and checking data. Keep this window open until COMPLETE.'
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -u experiments/hunt_20261214/train_flock.py 2>&1' | Tee-Object -FilePath $log
$result = $LASTEXITCODE
"EXIT $result" | Tee-Object -FilePath $log -Append
if ($result -ne 0) { Write-Host 'Training stopped with an error. See log.' -ForegroundColor Red }
