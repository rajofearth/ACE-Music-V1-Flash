# Snapdragon X demo environment setup (run from the demo root, PowerShell).
# Creates venv-arm64 with pinned deps and fetches native ARM64 CMake.
# Prerequisites installed separately (see docs/WINDOWS-ARM64.md):
#   winget install MartinStorsjo.LLVM-MinGW.UCRT
#   VS 2022 BuildTools with ARM64 tools (for the Vulkan build)
#   Python 3.13 ARM64 from python.org
[CmdletBinding()]
param([string]$Venv = "venv-arm64")

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
if (-not $here) { $here = (Get-Location).Path }

$py = (Get-Command python -ErrorAction Stop).Source
$machine = & $py -c "import platform; print(platform.machine())"
if ($machine -ne "ARM64") { throw "need ARM64 Python 3.13, got machine=$machine from $py" }
& $py --version

if (-not (Test-Path "$Venv\Scripts\python.exe")) {
    & $py -m venv $Venv
}
$venvPy = "$Venv\Scripts\python.exe"
& $venvPy -m pip install -q -U pip

Write-Host "installing torch 2.9.1+cpu (win_arm64 wheel index) ..."
& $venvPy -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
Write-Host "installing pinned demo deps ..."
& $venvPy -m pip install -r (Join-Path $here "requirements-arm64.txt")

$cmakeExe = "cmake-arm64\cmake-4.3.2-windows-arm64\bin\cmake.exe"
if (-not (Test-Path $cmakeExe)) {
    Write-Host "downloading native ARM64 CMake 4.3.2 ..."
    New-Item -ItemType Directory -Force cmake-arm64 | Out-Null
    $zip = Join-Path $env:TEMP "cmake-4.3.2-windows-arm64.zip"
    Invoke-WebRequest "https://github.com/Kitware/CMake/releases/download/v4.3.2/cmake-4.3.2-windows-arm64.zip" -OutFile $zip
    Expand-Archive $zip -DestinationPath cmake-arm64 -Force
}
& $cmakeExe --version | Select-Object -First 1

Write-Host ""
Write-Host "done. next:"
Write-Host "  winget install MartinStorsjo.LLVM-MinGW.UCRT   (if missing)"
Write-Host "  build-clang.bat        (CPU backend, clang)"
Write-Host "  see snapdragon/README.md for the demo chain"
