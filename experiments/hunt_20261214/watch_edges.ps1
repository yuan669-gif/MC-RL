$Host.UI.RawUI.WindowTitle = 'MineRL - Hunt guard 01 - serial CPU'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$log = Join-Path (Get-Location) 'logs\hunt_guard_01.log'
if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'native_128\hard_01'))) {
    throw 'Run already exists. Preserving previous log and checkpoints.'
}
if ((Get-PSDrive -Name C).Free -lt 7GB) { throw 'Insufficient C space' }
if (Get-Process -Name java,javaw,python -ErrorAction SilentlyContinue) { throw 'Another process is running' }
Write-Host "Log $log"
Write-Host '1/2 Animal verifier (10 epochs), then 2/2 ground classifier (20 epochs).'
Write-Host 'VERIFIER_CAL shows animal hits and background errors. GROUND_CAL shows drop recall and false stops.'
Write-Host 'Keep open through the final validation until COMPLETE and EXIT 0.'
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -u experiments/hunt_20261214/train_edges.py 2>&1' | ForEach-Object {
    Add-Content -LiteralPath $log -Value $_ -Encoding UTF8
    Write-Host $_
}
$status = $LASTEXITCODE
Add-Content -LiteralPath $log -Value "EXIT $status" -Encoding UTF8
Write-Host "EXIT $status"
if ($status -ne 0) { Write-Host 'Stopped with an error. See log.' -ForegroundColor Red }
