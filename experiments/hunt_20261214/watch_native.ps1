$Host.UI.RawUI.WindowTitle = 'MineRL - Native 128 RGB - 16 epochs'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$log = Join-Path (Get-Location) 'logs\native_train_01.log'
if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'native_128\train_01'))) {
    throw 'Run already exists. Keeping previous log and checkpoints.'
}
if ((Get-PSDrive -Name C).Free -lt 7GB) { throw 'Insufficient space on C' }
Write-Host "Log $log"
Write-Host 'Native 128 RGB, separate detection and species losses. Preparing patches.'
Write-Host 'Calibration shows correct species counts and wall/open false positives.'
Write-Host 'Keep open through final offline validation until COMPLETE and EXIT 0.'
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -u experiments/hunt_20261214/train_native.py 2>&1' | Tee-Object -FilePath $log
$status = $LASTEXITCODE
"EXIT $status" | Tee-Object -FilePath $log -Append
if ($status -ne 0) { Write-Host 'Stopped with an error. See log.' -ForegroundColor Red }
