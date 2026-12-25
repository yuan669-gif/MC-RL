$ErrorActionPreference='Stop'
$Host.UI.RawUI.WindowTitle='MineRL | Trunk YOLO 01 | 36 epochs'
Set-Location -LiteralPath $PSScriptRoot
$log=Join-Path $PSScriptRoot 'train.log'
if ((Get-PSDrive -Name C).Free -lt 7GB) {throw 'Less than 7 GiB free on C'}
foreach ($file in 'train.log','best.pt','metrics.jsonl') {
    if (Test-Path -LiteralPath $file) {throw "Preserving existing $file"}
}
$jobs=Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='java.exe' or Name='javaw.exe'" |
    Where-Object { $_.Name -ne 'python.exe' -or $_.CommandLine -match 'Assignment2|run_map_test|train_|minerl|minecraft|hunt_20261214' }
if ($jobs) {throw 'Another Minecraft or training job is running'}
Write-Host 'Tree trunk detection | map split | RGB 128 | CPU' -ForegroundColor Cyan
Write-Host "Live output and training log: $log"
Write-Host 'Keep this window open until TRAINING_EXIT=0.'
$env:WSL_UTF8='1'
& wsl.exe -d Ubuntu-22.04 --exec bash -lc 'source /home/nxz/mc_hw/activate_mc.sh && set -o pipefail && python -B -u -W ignore::FutureWarning train.py --train 2>&1 | tee -a train.log'
$code=$LASTEXITCODE
Write-Host "TRAINING_EXIT=$code"
Add-Content -LiteralPath $log -Value "TRAINING_EXIT=$code" -Encoding ascii
if ($code -ne 0) {Write-Host 'Training stopped with an error' -ForegroundColor Red}
