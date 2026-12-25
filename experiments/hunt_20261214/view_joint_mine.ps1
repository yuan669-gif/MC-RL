$Host.UI.RawUI.WindowTitle='Minecraft | 10 maps | Joint mining'
Set-Location -LiteralPath (Resolve-Path "$PSScriptRoot\..\..")
Write-Host 'Exploration > Wood > Craft > Tools > Hunt > Mining | Automatic meals'
Write-Host 'PROGRESS columns: seed, tick, phase, logs in inventory, health'
Write-Host 'Closing this viewer does not stop the map tests.' -ForegroundColor Yellow
Get-Content -LiteralPath 'logs\joint_mine01.log' -Wait | ForEach-Object {
    if ($_ -match '^(START|CLOSED|TOTAL|RESULT|MINE_START) '){Write-Host $_ -ForegroundColor Green}
    elseif ($_ -match '^(STAGE|DAY_EVENT) '){Write-Host $_ -ForegroundColor Cyan}
    elseif ($_ -match '^PROGRESS '){Write-Host $_}
    elseif ($_ -match 'Traceback|Error:'){Write-Host $_ -ForegroundColor Red}
}
