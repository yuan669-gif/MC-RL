$Host.UI.RawUI.WindowTitle = 'SJTU | Step 1 | GPU software check'
Set-Location -LiteralPath $PSScriptRoot
Write-Host 'Query the Pi 2.0 module list. No compute on pilogin.'
$account=Read-Host 'HPC username'
if ($account -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,60}$') {throw 'Invalid account'}
$query='module -t avail pytorch singularity apptainer cuda miniconda3 2>&1 | head -100; ls -1 /lustre/share/singularity/modules/pytorch/ 2>/dev/null; command -v singularity; command -v apptainer; sbatch --test-only --partition=dgx2 --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=02:00:00 --wrap=true'
& ssh.exe -o ConnectTimeout=20 -o NumberOfPasswordPrompts=1 -o ForwardAgent=no -o ClearAllForwardings=yes -l $account pilogin.hpc.sjtu.edu.cn $query | Tee-Object -FilePath pi2_available.txt
$code=$LASTEXITCODE
Set-Content -LiteralPath 'pi2_module_exit.txt' -Value $code
Write-Host "CHECK_EXIT=$code"
if ($code -ne 0) {Read-Host 'Press Enter to close'}
