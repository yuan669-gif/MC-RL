$ErrorActionPreference = 'Stop'
$Host.UI.RawUI.WindowTitle = 'SJTU Pi 2.0 | DGX2 access check only'
$status = Join-Path $PSScriptRoot 'pi2_status.txt'
Set-Content -LiteralPath $status -Value 'WAITING_FOR_LOCAL_SIGN_IN'
Write-Host 'SJTU Pi 2.0 / pilogin.hpc.sjtu.edu.cn'
Write-Host 'Read-only queue information and sbatch --test-only. No job submission.'
Write-Host 'Verify the SSH host key with your school before accepting a new key.'
Write-Host 'Enter the password only at the OpenSSH prompt. It will not echo.'
$login = Read-Host 'SJTU HPC username'
if ($login -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}$') {throw 'Invalid account format'}
$query = 'sinfo -p dgx2 -s && sbatch --test-only --partition=dgx2 --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=00:10:00 --wrap=true'
& ssh.exe -o ConnectTimeout=18 -o NumberOfPasswordPrompts=1 -o ForwardAgent=no -o ClearAllForwardings=yes -l $login pilogin.hpc.sjtu.edu.cn $query
$result = $LASTEXITCODE
if ($result -eq 0) {
    $message = 'DGX2_TEST_ONLY_OK'
} elseif ($result -eq 255) {
    $message = 'SSH_NOT_CONNECTED'
} else {
    $message = "QUEUE_CHECK_FAILED_$result"
}
Set-Content -LiteralPath $status -Value $message
Write-Host $message
Read-Host 'Press Enter to close'
