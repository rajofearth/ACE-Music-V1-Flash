@echo off
set PY=%CD%\venv-arm64\Scripts\python.exe
set LLAMA=%CD%\repo\src\cpp\build-arm64\_deps\llama-src
set PYTHONPATH=%LLAMA%\gguf-py;%CD%\repo\src\cpp\convert
if not exist models-arm64\gguf mkdir models-arm64\gguf
echo === [1/6] LM safetensors -^> f16 GGUF ===
%PY% "%LLAMA%\convert_hf_to_gguf.py" models-arm64\lm --outfile lm-24.gguf --outtype f16 || exit /b 1
echo === [2/6] patch LM GGUF (loop layout) ===
%PY% repo\src\cpp\convert\convert_lm.py --gguf lm-24.gguf --lm models-arm64\lm --out models-arm64\gguf\lm.gguf || exit /b 1
echo === [3/6] DiT -^> GGUF ===
%PY% repo\src\cpp\convert\convert_dit.py --dit models-arm64\dit --out models-arm64\gguf\dit.gguf || exit /b 1
echo === [4/6] audio decoder -^> GGUF f16 ===
%PY% repo\src\cpp\convert\convert_audio_decoder.py --decoder models-arm64\decoder --out models-arm64\gguf\decoder.gguf --f16 || exit /b 1
echo === [5/6] quantize LM Q4_K_M ===
repo\src\cpp\build-arm64\bin\llama-quantize.exe models-arm64\gguf\lm.gguf models-arm64\gguf\lm-Q4_K_M.gguf Q4_K_M || exit /b 1
echo === [6/6] quantize LM Q8_0 ===
repo\src\cpp\build-arm64\bin\llama-quantize.exe models-arm64\gguf\lm.gguf models-arm64\gguf\lm-Q8_0.gguf Q8_0 || exit /b 1
echo ALL CONVERSIONS DONE
dir models-arm64\gguf
