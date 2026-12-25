$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$Host.UI.RawUI.WindowTitle='MineRL | Opening BC | CPU'
$log=Join-Path $root 'logs/opening_bc18.log'
if(Test-Path -LiteralPath $log){throw 'Log already exists'}
if((Get-PSDrive C).Free -lt 7GB){throw 'Insufficient free space'}
if(-not ((Get-Content -LiteralPath logs/teacher18.status.log -Tail 1) -match 'EXIT=0 closed=6')){throw 'Teacher collection not complete'}
Write-Host "Log $log"
if(-not ((Get-Content -LiteralPath logs/teacher18b.status.log -Tail 1) -match 'EXIT=0 closed=6')){throw 'Second batch not complete'}
$env:WSL_UTF8='1'
$ErrorActionPreference='Continue'
wsl.exe -d Ubuntu-22.04 --cd $root --exec bash -lc 'source /home/nxz/mc_hw/activate_mc.sh && export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && python -c "from run_wood_navigation import guard; guard()" && python -B -u route3/fit_opening18.py' 2>&1 | Tee-Object -FilePath $log
$code=$LASTEXITCODE
"EXIT=$code" | Tee-Object -FilePath $log -Append
Write-Host 'Finished. You can close this window.'
