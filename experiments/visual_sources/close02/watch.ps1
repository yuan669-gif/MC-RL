$Host.UI.RawUI.WindowTitle = 'MineRL | Close YOLO 02 | CPU 4 threads | training'
Set-Location -LiteralPath $PSScriptRoot
$log = Join-Path $PSScriptRoot 'train.log'
if ((Test-Path -LiteralPath 'run01') -or (Test-Path -LiteralPath $log)) {
    throw 'Existing run found. Preserve run01 and its log.'
}
if ((Get-PSDrive C).Free -lt 7GB) {throw 'Not enough free disk space'}
if (Get-Process -Name java,javaw,python,pythonw -ErrorAction SilentlyContinue) {throw 'Another job may be running.'}
Write-Host "Log: $log"
Write-Host '10 epochs. Epoch 0 is the original checkpoint. Leave this window open until DONE.'
& wsl.exe -d Ubuntu-22.04 -- bash -lc 'set -e; if pgrep -x java || pgrep -x python || pgrep -x python3 || pgrep -x Xvfb; then echo BUSY; exit 2; fi; set -o pipefail; ~/.local/share/mamba/envs/mc/bin/python -B -u finetune.py 2>&1 | tee train.log'
$code = $LASTEXITCODE
Write-Host "Process exit: $code"
$Host.UI.RawUI.WindowTitle = "MineRL | Close YOLO 02 | exit $code"
Read-Host 'Press Enter to close'
