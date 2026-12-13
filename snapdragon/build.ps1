[CmdletBinding()]
param(
    [string]$CMake = "$PSScriptRoot\.work\venv\Scripts\cmake.exe",
    [string]$LlvmBin = $env:LLVM_BIN,
    [int]$Jobs = 4
)
$ErrorActionPreference = "Stop"
if (!$LlvmBin) {
    $clang = Get-Item -ErrorAction SilentlyContinue "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT*\llvm-mingw-*-aarch64\bin\clang.exe" |
        Sort-Object FullName -Descending | Select-Object -First 1
    $LlvmBin = $clang.DirectoryName
}
if (!(Test-Path "$LlvmBin\clang++.exe")) { throw "Set LLVM_BIN to the ARM64 llvm-mingw bin directory." }
$originalPath = $env:PATH
$env:PATH = "$LlvmBin;$PSScriptRoot\.work\venv\Scripts;$env:PATH"
$source = Join-Path $PSScriptRoot "..\src\cpp"
$build = Join-Path $PSScriptRoot ".work\build"
$defines = "-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00"
$options = @(
    "-DLLAMA_BUILD_TOOLS=ON", "-DCMAKE_POLICY_VERSION_MINIMUM=3.14", "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_C_COMPILER=$LlvmBin\clang.exe", "-DCMAKE_CXX_COMPILER=$LlvmBin\clang++.exe",
    "-DCMAKE_C_FLAGS=$defines", "-DCMAKE_CXX_FLAGS=$defines"
)
try {
    & $CMake -S $source -B $build -G Ninja @options
    if ($LASTEXITCODE) { throw "CMake configure failed" }
    & $CMake --build $build -j $Jobs --target acemusic-lm acemusic-decode llama-quantize
    if ($LASTEXITCODE) { throw "Native build failed" }
} finally {
    $env:PATH = $originalPath
}
