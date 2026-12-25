$ErrorActionPreference='Stop'
$Host.UI.RawUI.WindowTitle='MineRL | Trunk YOLO 02 | 24 epochs'
Set-Location -LiteralPath $PSScriptRoot
$log=Join-Path $PSScriptRoot 'train.log'
foreach ($file in 'train.log','best.pt','metrics.jsonl','comparison.json') {
    if (Test-Path -LiteralPath $file) {throw "Preserving existing $file"}
}
if ((Get-PSDrive -Name C).Free -lt 7GB) {throw 'Less than 7 GiB free on C'}
$jobs=Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='java.exe' or Name='javaw.exe'" |
    Where-Object { $_.Name -ne 'python.exe' -or $_.CommandLine -match 'Assignment2|run_map_test|train_|minerl|minecraft|hunt_20261214' }
if ($jobs) {throw 'Another Minecraft or training job is running'}
Write-Host 'Trunk YOLO 02 | 48 training maps | 15 validation maps | 17 held-out maps' -ForegroundColor Cyan
Write-Host "Live output and training log at $log"
Write-Host 'Keep this window open until TRAINING_EXIT=0.'
$env:WSL_UTF8='1'
& wsl.exe -d Ubuntu-22.04 --cd "$PSScriptRoot" --exec bash -lc 'source /home/nxz/mc_hw/activate_mc.sh && set -o pipefail && python -B -u -W ignore::FutureWarning fit.py --train 2>&1 | tee -a train.log'
$code=$LASTEXITCODE
Write-Host "TRAINING_EXIT=$code"
Add-Content -LiteralPath $log -Value "TRAINING_EXIT=$code" -Encoding ascii
if ($code -ne 0) {Write-Host 'Training stopped with an error' -ForegroundColor Red}
