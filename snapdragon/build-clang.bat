@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" arm64 >nul 2>&1
set LLVM_BIN=C:\Users\Yashraj\AppData\Local\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\llvm-mingw-20260602-ucrt-aarch64\bin
set PATH=%LLVM_BIN%;%PATH%
set CMAKE="%~dp0cmake-arm64\cmake-4.3.2-windows-arm64\bin\cmake.exe"
%CMAKE% -S "%~dp0repo\src\cpp" -B "%~dp0repo\src\cpp\build-arm64-clang" -G Ninja -DLLAMA_BUILD_TOOLS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="%LLVM_BIN%\clang.exe" -DCMAKE_CXX_COMPILER="%LLVM_BIN%\clang++.exe" -DCMAKE_C_FLAGS="-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00" -DCMAKE_CXX_FLAGS="-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00" || exit /b 1
%CMAKE% --build "%~dp0repo\src\cpp\build-arm64-clang" -j 8 --target acemusic-lm acemusic-audio llama-quantize
