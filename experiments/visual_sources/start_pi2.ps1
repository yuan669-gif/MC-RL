param([switch]$Reconnect)
$Host.UI.RawUI.WindowTitle='MineRL GPU | Pi 2.0 | wood03 > hunt06 > close01'
Set-Location -LiteralPath $PSScriptRoot
$account=Read-Host 'HPC username'
if ($account -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,60}$') {throw 'Invalid account'}
$opts=@('-o','ConnectTimeout=20','-o','NumberOfPasswordPrompts=1','-o','ForwardAgent=no','-o','ClearAllForwardings=yes')
$remote='mc_yolo_20261222_b01'
$log=Join-Path $PSScriptRoot 'pi2_train.log'
function Write-RunStatus([string]$Message) {
    $Message | Tee-Object -FilePath $log -Append
}
if (!$Reconnect) {
    if (Test-Path -LiteralPath 'pi2_uploaded.ok') {throw 'Use -Reconnect for the existing remote directory'}
    Write-RunStatus 'STEP 2 | Upload the training package to data.hpc.sjtu.edu.cn'
    Write-Host 'Verify any new host key before accepting. Use your HPC password only at OpenSSH prompts.'
    & scp.exe @opts -r pi2_batch01 "${account}@data.hpc.sjtu.edu.cn:$remote"
    if ($LASTEXITCODE -ne 0) {
        Write-RunStatus 'UPLOAD_FAILED'
        Read-Host 'Press Enter to close'
        exit 1
    }
    Set-Content -LiteralPath 'pi2_uploaded.ok' -Value $remote
    Write-RunStatus 'UPLOAD_OK'
}
Write-RunStatus 'STEP 3 | pilogin.hpc.sjtu.edu.cn | Submit one GPU job and stream training output'
& ssh.exe @opts -l $account pilogin.hpc.sjtu.edu.cn "cd $remote && bash submit.sh" | Tee-Object -FilePath $log -Append
$code=$LASTEXITCODE
Write-RunStatus "SSH_EXIT=$code"
Read-Host 'Press Enter to close'
