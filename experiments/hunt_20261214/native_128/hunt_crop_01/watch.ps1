$Host.UI.RawUI.WindowTitle = 'MineRL - Animal crop verifier 01 - serial CPU'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..'))
$log = Join-Path (Get-Location) 'logs\hunt_crop_train_01.log'
if ((Test-Path $log) -or (Test-Path (Join-Path $PSScriptRoot 'history.jsonl'))) { throw 'Preserving previous run' }
if (-not (Test-Path (Join-Path $PSScriptRoot 'preflight.json'))) { throw 'Missing preflight' }
if ((Get-PSDrive C).Free -lt 7GB) {throw 'low disk'}; $jobs=Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='java.exe' or Name='javaw.exe'" | Where-Object { $_.Name -ne 'python.exe' -or $_.CommandLine -match 'Assignment2|run_map_test|train_|minerl|minecraft|hunt_20261214' }; if ($jobs) {throw 'another job'}; 
$env:WSL_UTF8='1'
Write-Host "Log $log"
Write-Host 'YOLO 02 B stays frozen. Crop verifier: 24 epochs, 60 steps per epoch.'
Write-Host 'CAL shows accepted targets. Lower is better for wolf and empty.'
Write-Host 'Keep this window open until COMPLETE and EXIT 0.'
wsl.exe -d Ubuntu-22.04 --exec bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -B -u experiments/hunt_20261214/native_128/hunt_crop_01/train.py --train 2>&1' | ForEach-Object {
    Add-Content -LiteralPath $log -Value $_ -Encoding UTF8
    Write-Host $_
}
$status = $LASTEXITCODE
Add-Content -LiteralPath $log -Value "EXIT $status" -Encoding UTF8
Write-Host "EXIT $status"
if ($status -ne 0) { Write-Host 'Stopped with error. See log.' -ForegroundColor Red }
