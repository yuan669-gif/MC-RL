$ErrorActionPreference='Stop'
$Host.UI.RawUI.WindowTitle='Minecraft | Mining BC 01 | LIVE'
Set-Location -LiteralPath (Resolve-Path "$PSScriptRoot\..\..")
$env:WSL_UTF8='1'
$log='logs\mine_bc01.log'
if (Test-Path $log) {throw 'Existing training log. Refusing to overwrite.'}
if ((Get-Content logs\mine_collect04.status.log -Tail 1) -notmatch 'EXIT=0 closed=5 ') {throw 'Collection incomplete'}
if ((Get-PSDrive C).Free -lt 7GB) {throw 'Low C disk'}
Write-Host "Mining BC 01 | $PWD\$log"
$ErrorActionPreference='Continue'
wsl.exe -d Ubuntu-22.04 --exec bash -lc 'bash /mnt/d/2027-1/AI/Assignment2/experiments/hunt_20261214/start_mine_bc01.sh 2>&1' | Tee-Object -FilePath $log
Write-Host "Exit code $LASTEXITCODE"
