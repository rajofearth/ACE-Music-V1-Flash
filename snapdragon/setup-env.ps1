# Run in PowerShell on Windows ARM64 with Python 3.13, Git and llvm-mingw installed.
$ErrorActionPreference = "Stop"
$work = Join-Path $PSScriptRoot ".work"
$python = Join-Path $work "venv\Scripts\python.exe"
if (!(Test-Path $python)) {
    python -m venv "$work\venv"
    if ($LASTEXITCODE) { throw "Failed to create the virtual environment" }
}
& $python -c "import sys, sysconfig; sys.exit(sys.version_info[:2] != (3, 13) or sysconfig.get_platform() != 'win-arm64')"
if ($LASTEXITCODE) { throw "Use ARM64 Python 3.13 for this environment." }
& $python -m pip install "torch==2.9.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE) { throw "Failed to install PyTorch" }
& $python -m pip install -r "$PSScriptRoot\requirements-arm64.txt"
if ($LASTEXITCODE) { throw "Failed to install the Snapdragon dependencies" }
& "$PSScriptRoot\build.ps1"
