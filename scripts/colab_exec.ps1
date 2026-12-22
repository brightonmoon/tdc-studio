# colab_exec.ps1 - Run colab exec with command-line arguments on Windows PowerShell
#
# Optional setting (environment variable):
#   COLAB_PROFILE_DIR  Isolated Colab CLI profile folder, e.g. "$HOME\.colab_<name>".
#                      If unset, every "$HOME\.colab_*" folder is searched for the session.
param(
    [Parameter(Position = 0, Mandatory = $true)]
    [string]$Session,

    [Parameter(Position = 1, Mandatory = $true)]
    [string]$FilePath,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

if (-not (Test-Path $FilePath)) {
    Write-Error "File not found: $FilePath"
    exit 1
}

# If an isolated profile contains the session, use it; otherwise use active profile from colab_switch.ps1
if ($env:COLAB_PROFILE_DIR) {
    if (-not (Test-Path $env:COLAB_PROFILE_DIR -PathType Container)) {
        Write-Error "COLAB_PROFILE_DIR points to '$env:COLAB_PROFILE_DIR', which does not exist. Set it to your Colab profile folder."
        exit 1
    }
    $isolatedProfiles = @($env:COLAB_PROFILE_DIR)
} else {
    $isolatedProfiles = @(Get-ChildItem -Path $HOME -Directory -Force -Filter ".colab_*" | ForEach-Object { $_.FullName })
}
foreach ($isolatedProfile in $isolatedProfiles) {
    $isolatedSessions = Join-Path $isolatedProfile ".config\colab-cli\sessions.json"
    if ((Test-Path $isolatedSessions) -and ((Get-Content $isolatedSessions -Raw) -match [regex]::Escape($Session))) {
        $env:USERPROFILE = $isolatedProfile
        break
    }
}
# 1. Read original python script content
$originalCode = [System.IO.File]::ReadAllText($FilePath, [System.Text.Encoding]::UTF8)

# 2. Package and upload workspace zip directly via colab upload
$tempDir = Join-Path $PSScriptRoot "..\.temp_colab"
if (-not (Test-Path $tempDir)) {
    New-Item -ItemType Directory -Path $tempDir -Force | Out-Null
}
$zipPath = Join-Path $tempDir "workspace.zip"

$pyExe = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $pyExe)) {
    $pyExe = "python"
}

# Create zip bundle locally
$zipScript = @"
import zipfile, os
from pathlib import Path
root = Path.cwd().resolve()
zip_file = Path(r'$zipPath')
targets = ['tdc_studio', 'configs', 'deploy', 'data', 'scripts', 'pyproject.toml', 'README.md', 'models']
with zipfile.ZipFile(zip_file, 'w', zipfile.ZIP_DEFLATED) as zf:
    for t in targets:
        tp = root / t
        if tp.is_file():
            zf.write(tp, arcname=t)
        elif tp.is_dir():
            for item in tp.rglob('*'):
                if '__pycache__' in item.parts or item.suffix in ('.pyc', '.pth', '.log', '.npz'):
                    continue
                if item.suffix == '.pt' and not item.name.startswith('best_model'):
                    continue
                if item.is_file() and item.stat().st_size <= 20 * 1024 * 1024:
                    rel_path = item.relative_to(root)
                    zf.write(item, arcname=str(rel_path).replace('\\', '/'))
"@
& $pyExe -c $zipScript

# Upload workspace to remote Colab VM
colab upload -s $Session $zipPath /content/workspace.zip

# 3. Prepare the injection header to override sys.argv and unpack bundle
$argList = @()
foreach ($arg in $ScriptArgs) {
    # Escape single quotes for python string literal
    $escaped = $arg -replace "'", "\'"
    $argList += "'$escaped'"
}
$argsStr = "[" + ($argList -join ", ") + "]"

# Retrieve local W&B API Key if present
$wandbKey = $env:WANDB_API_KEY
if (-not $wandbKey) {
    try {
        $wandbKey = (& $pyExe -c "import wandb; print(wandb.Api().api_key or '')" 2>$null).Trim()
    } catch {
        $wandbKey = ""
    }
}

$header = @"
import sys, os, zipfile
workspace = os.path.abspath('/content/tdc-studio')
if os.path.exists('/content/workspace.zip'):
    try:
        with zipfile.ZipFile('/content/workspace.zip', 'r') as zf:
            zf.extractall(workspace)
    except Exception as _ze:
        print(f"[Warning] Failed to extract workspace.zip: {_ze}")
if workspace not in sys.path:
    sys.path.insert(0, workspace)
os.chdir(workspace)

# Cleanly purge stale in-memory module cache in persistent Colab IPython kernel
for _m in list(sys.modules.keys()):
    if _m == 'tdc_studio' or _m.startswith('tdc_studio.'):
        del sys.modules[_m]

# Idempotent dependency check for Colab VM
try:
    from scripts.install_deps import verify_active_environment
    _env_info = verify_active_environment()
    if not _env_info.get("all_healthy", False):
        import subprocess
        print("[Colab Auto-Setup] Unconfigured dependencies detected. Running scripts/install_deps.py...")
        subprocess.run([sys.executable, "scripts/install_deps.py"], check=False)
except Exception as _e:
    print(f"[Colab Auto-Setup Warning] {_e}")

sys.argv = ['$($FilePath -replace '\\', '/')'] + $($argsStr)
os.environ["FORCE_CLI_ARGS"] = "1"
os.environ["TDC_REMOTE_EXECUTION"] = "1"
if "$wandbKey":
    os.environ["WANDB_API_KEY"] = "$wandbKey"
__file__ = os.path.abspath('$($FilePath -replace '\\', '/')')
"@


$tempFileName = "temp_exec_" + [System.IO.Path]::GetFileName($FilePath)
$tempFile = Join-Path $tempDir $tempFileName

# Combine header and original code
$combinedCode = $header + "`n`n" + $originalCode
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($tempFile, $combinedCode, $utf8NoBom)

# 4. Execute using colab exec
Write-Host "Executing '$FilePath' on Colab session '$Session' with arguments: $($ScriptArgs -join ' ')..." -ForegroundColor Cyan
try {
    # Set encoding to UTF-8 for Colab output and file reading on Windows
    $env:PYTHONIOENCODING = 'utf-8'
    $env:PYTHONUTF8 = '1'
    colab exec -s $Session -f $tempFile --timeout 7200.0
} finally {
    # Clean up temp file
    if (Test-Path $tempFile) {
        Remove-Item -Path $tempFile -Force
    }
}
