@echo off
set LLVM_BIN=C:\Users\Yashraj\AppData\Local\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\llvm-mingw-20260602-ucrt-aarch64\bin
set PATH=%LLVM_BIN%;%PATH%
"%~dp0cmake-arm64\cmake-4.3.2-windows-arm64\bin\cmake.exe" --build "%~dp0repo\src\cpp\build-arm64-clang" -j 4 --target acemusic-dit acemusic-decode
