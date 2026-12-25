param([Parameter(Mandatory=$true)][string]$Run)
$ErrorActionPreference='Stop'
if ($Run -notmatch '^near[0-9]+$') { throw 'Invalid run' }
$Host.UI.RawUI.WindowTitle="MineRL | $Run | RGB close trunk"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$log=Join-Path (Get-Location) "logs/$Run.log"
if ((Test-Path $log) -or (Test-Path "route3/$Run")) {throw 'Output exists'}
if ((Get-PSDrive -Name C).Free -lt 7GB) {throw 'C drive below 7 GiB'}
$env:WSL_UTF8='1'
& wsl.exe -d Ubuntu-22.04 --exec bash -lc 'source /home/nxz/mc_hw/activate_mc.sh && python -B -c "from run_wood_navigation import guard; guard()"'
if ($LASTEXITCODE -ne 0) {throw 'WSL resources busy'}
Write-Host "Offline training on non-course maps. Log $log" -ForegroundColor Cyan
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='1'
& D:\Dofbot_2026_conda\python.exe -X utf8 -B -u route3/train_near.py "route3/$Run" 2>&1 | Tee-Object -FilePath $log
$code=$LASTEXITCODE
Write-Host "TRAINING_EXIT=$code"
Add-Content -LiteralPath $log -Value "TRAINING_EXIT=$code" -Encoding utf8
