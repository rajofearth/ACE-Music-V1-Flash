# Snapdragon X hybrid demo (demo plumbing, not upstream code)

This folder holds the scripts behind the measured on-device run documented in
`docs/WINDOWS-ARM64.md`. It is deliberately demo-shaped: fixed graph shapes,
files expected in the working directory, no installer. For the supported
build paths and the upstreamable fixes, see the `snapdragon-arm64-support`
branch / PR.

## What ran (Snapdragon X Plus, Windows ARM64, 16 GB)

| Stage | How | Measured |
|---|---|---|
| LM tokens | llama.cpp CPU (clang build), Q4_K_M, loop-depth 1 | 750 tok decode 11.6 s, plan ~4 s |
| DiT velocity evals (876 frames) | ONNX Runtime CPU EP, compact-GDN fp32 graph | 6.1–9.6 s/eval |
| Audio decoder | QNN EP on Hexagon NPU, fp16 graph + context cache | 2.15 s/chunk, ~18 s/song |
| End to end (35 s song) | warm ≈ 100–120 s, cold ≈ 225 s | steps8 = reference quality |

## Layout these scripts expect

Run from a demo root (a scratch folder works) containing:

- `models-arm64/` — `lm/`, `dit/`, `decoder/` safetensors from
  huggingface.co/ACE-Music/ACE-Music-V1-Flash plus `gguf/` conversions
  (`convert-gguf.bat` in this folder, paths point at the parent scratch layout)
- `venv-arm64/` — Python 3.13 ARM64 venv with torch 2.9.1+cpu (win_arm64 wheel
  from download.pytorch.org), transformers, onnxruntime, onnxruntime-qnn
- exported graphs next to their external tensor files
  (`dit_velocity_v2.onnx`, `decoder_spec_fp16.onnx` + `qnn_decoder_cache/`)
- `dump_out/` or `dump30/` — ggml encoder dumps from `acemusic-dit --dump`

## Reproduce the measured demo

0. Environment: run `setup-env.ps1` (venv + pins + native CMake zip), install
   llvm-mingw (`winget install MartinStorsjo.LLVM-MinGW.UCRT`) and VS 2022
   BuildTools ARM64.
1. Build the clang C++ backend (`build-clang.bat`, see docs/WINDOWS-ARM64.md).
2. Download models and convert GGUF (`convert-gguf.bat`).
3. LM tokens + condition + token ids: `gen_lm_tokens.py`
   (`ACEMUSIC_LOOP_DEPTH=1`).
4. Encode the condition to embeddings: `encode_text.py` with
   `ENCODE_FP32=1` (17 s, matches the ggml dump to ~1e-4). The ggml
   `acemusic-dit --dump` path also works and encodes faster (~2 s),
   see NOTES.md.
5. Export the DiT graph at session shapes (`export_dit_v2.py`; fixed
   L=876, LP=167, LL=25 — re-export for other shapes) and the decoder graph
   (torch SpecDecoder export, then `convert_decoder_fp16.py`).
6. Render: `hybrid_full.py` with `TOKENS_NPY`, `DUMP_DIR`, `DIT_NFE=9`
   (steps8) or `7` (steps6; PCM SNR 16.7 dB vs steps8).

## Caveats

- One heavy job at a time on 16 GB RAM. Parallel builds/generations thrash.
- Whole-graph QNN/DirectML execution of the DiT does not work yet (see docs).
- `NOTES.md` in this folder is the full measured lab notebook for the session
  that produced these numbers, including dead ends. Treat it as history, not
  as a user guide.
