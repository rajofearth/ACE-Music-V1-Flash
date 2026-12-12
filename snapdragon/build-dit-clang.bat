@echo off
for /d %%D in ("%LocalAppData%\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT*\llvm-mingw-*-aarch64\bin") do set LLVM_BIN=%%D
set PATH=%LLVM_BIN%;%PATH%
"%~dp0cmake-arm64\cmake-4.3.2-windows-arm64\bin\cmake.exe" --build "%~dp0repo\src\cpp\build-arm64-clang" -j 4 --target acemusic-dit acemusic-decode
