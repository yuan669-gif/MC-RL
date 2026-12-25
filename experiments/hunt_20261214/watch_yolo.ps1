$Host.UI.RawUI.WindowTitle = 'MineRL - Tiny YOLO 01 - serial CPU'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$log = Join-Path (Get-Location) 'logs\hunt_yolo_01.log'
if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'native_128\yolo_01\config.json'))) {
    throw 'Run already exists. Preserving previous outputs.'
}
if ((Get-PSDrive -Name C).Free -lt 7GB) { throw 'Insufficient C space' }
$jobs = Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='java.exe' or Name='javaw.exe'" -ErrorAction Stop |
    Where-Object { $_.Name -ne 'python.exe' -or $_.CommandLine -match 'Assignment2|run_map_test|train_|minerl|minecraft|hunt_20261214' }
if ($jobs) { throw 'Another job is running' }
Write-Host "Log $log"
Write-Host '24 epochs, 80 steps each. RGB 128. One CPU job. No Minecraft.'
Write-Host 'CAL cow, pig, sheep = correct. Empty and hard = false alarms (lower is better).'
Write-Host 'Keep this window open until COMPLETE and EXIT 0.'
$env:WSL_UTF8='1'
wsl.exe -d Ubuntu-22.04 --exec bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -u experiments/hunt_20261214/train_yolo.py --train 2>&1' | ForEach-Object {
    Add-Content -LiteralPath $log -Value $_ -Encoding UTF8
    Write-Host $_
}
$status = $LASTEXITCODE
Add-Content -LiteralPath $log -Value "EXIT $status" -Encoding UTF8
Write-Host "EXIT $status"
if ($status -ne 0) { Write-Host 'Stopped with an error. See log.' -ForegroundColor Red }
