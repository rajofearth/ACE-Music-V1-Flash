@echo off
echo START %TIME% %DATE%
set ROOT=%CD%
set PY=%ROOT%\venv-arm64\Scripts\python.exe
set PYTHONPATH=%ROOT%\repo
set ACEMUSIC_CPP_DIR=%ROOT%\repo\src\cpp\build-arm64-clang
set ACEMUSIC_CPU_THREADS=8
set ACEMUSIC_LOOP_DEPTH=1
set PATH=C:\Users\Yashraj\AppData\Local\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\llvm-mingw-20260602-ucrt-aarch64\bin;%PATH%
cd repo
%PY% -m acemusic.generate --backend cpp --models "%ROOT%\models-arm64" --caption "Short instrumental phone ringtone, catchy repeating melodic hook that loops cleanly, bright marimba and synth pluck lead melody, punchy electronic drums, warm bouncy bass, cheerful energetic mood, clean modern production, no vocals" --lyrics "[Hook - Bright synth pluck melody, punchy drums]" --duration 35 --seed 42 --draft-text 0 --draft-music 0 --whole-song --out "%ROOT%\runs-clang-fixed"
echo END %TIME% %DATE%
