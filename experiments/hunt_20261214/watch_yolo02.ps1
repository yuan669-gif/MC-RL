$Host.UI.RawUI.WindowTitle = 'MineRL - YOLO 02 A/B - serial CPU'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
$log = Join-Path (Get-Location) 'logs\hunt_yolo_02_ab.log'
$out = Join-Path (Get-Location) 'experiments\hunt_20261214\native_128\yolo_02'
if (Test-Path -LiteralPath (Join-Path $out 'A\A_final.pt')) {
    throw 'YOLO 02 training output already exists; preserving previous run.'
}
if (-not (Test-Path -LiteralPath (Join-Path $out 'preflight.json'))) {
    throw 'Run the YOLO 02 preflight check first.'
}
if ((Get-PSDrive -Name C).Free -lt 7GB) { throw 'Insufficient C space' }
$jobs = Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='java.exe' or Name='javaw.exe'" -ErrorAction Stop |
    Where-Object { $_.Name -ne 'python.exe' -or $_.CommandLine -match 'Assignment2|run_map_test|train_|minerl|minecraft|hunt_20261214' }
if ($jobs) { throw 'Another job is running' }
Write-Host "Log $log"
Write-Host 'A six-class head, B same + independent prey aux head (lambda 0.5).'
Write-Host 'A then B, one CPU process, 40 epochs x 120 steps x batch 16 each.'
Write-Host 'Same batches/augmentation/initial common weights. CAL-only threshold + best epoch.'
Write-Host 'CAL safety envelope: 0 wolf false release, <=1% background FP frames, then prey recall.'
Write-Host 'TEST is NOT evaluated during training. Keep this window open until COMPLETE and EXIT 0.'
$env:WSL_UTF8='1'
wsl.exe -d Ubuntu-22.04 --exec bash -lc 'cd /mnt/d/2027-1/AI/Assignment2 && source /home/nxz/mc_hw/activate_mc.sh && PYTHONWARNINGS=ignore::FutureWarning python -u experiments/hunt_20261214/native_128/yolo_02_prep/train_yolo02_ab.py --train 2>&1' | ForEach-Object {
    Add-Content -LiteralPath $log -Value $_ -Encoding UTF8
    Write-Host $_
}
$status = $LASTEXITCODE
Add-Content -LiteralPath $log -Value "EXIT $status" -Encoding UTF8
Write-Host "EXIT $status"
if ($status -ne 0) { Write-Host 'Stopped with an error. See log.' -ForegroundColor Red }
