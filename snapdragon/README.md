# Generate music on a Snapdragon X PC

This fork adds a Windows ARM64 command for short tracks. The CPU writes the music tokens and runs the diffusion model. The Hexagon NPU decodes the audio. The result is a 48 kHz stereo WAV.

Test machine: Lenovo IdeaPad Slim 5 14Q8X9, Snapdragon X Plus X1P-42-100, 16 GB RAM, Windows 11 24H2. Other Snapdragon models and drivers may behave differently. The desktop app and the standard ACE Music commands use their usual backends.

## Set up once

Install Git, [ARM64 Python 3.13](https://www.python.org/downloads/windows/) and the current NPU driver for your PC. Allow about 35 GB of free space for the checkpoint, conversion files and build. Use a short checkout path. Run these commands in PowerShell.

```powershell
winget install MartinStorsjo.LLVM-MinGW.UCRT
git clone https://github.com/rajofearth/ACE-Music-V1-Flash.git
cd ACE-Music-V1-Flash
.\snapdragon\setup-env.ps1
$py = ".\snapdragon\.work\venv\Scripts\python.exe"
& $py snapdragon/prepare.py
```

Setup builds the native workers with clang. If you installed llvm-mingw manually, set `$env:LLVM_BIN` to its ARM64 `bin` folder first. Preparation downloads the [pinned model files](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/5d871e92f030e22ff9f2f8b1c61c78ffc7de6549), converts the language model to Q4_K_M, exports the two ONNX graphs and compiles the decoder for your NPU. This takes several minutes. Run one heavy job at a time on a 16 GB PC.

If you already have that checkpoint, put its `lm`, `dit` and `decoder` directories in `snapdragon/.work/models/` and run `& $py snapdragon/prepare.py --offline`. Rerun preparation after an interruption. It skips completed exports. The diffusion exporter uses temporary files for large weights and saves a PyTorch reference before tracing. Preparation checks the exported graph against that reference in a separate process. If verification rejects a broken graph, rerun preparation to regenerate it.

## Make a track

From the repository root, run:

```powershell
.\snapdragon\.work\venv\Scripts\python.exe snapdragon/run.py --caption "A slow instrumental groove with brushed drums and mellow electric piano" --seconds 30 --out groove.wav
```

Use a new output filename for each run. Add `--lyrics` for a short vocal cue, `--seed` to change the variation, or `--evals 7` to try a faster render. The default is nine diffusion evaluations. `--depth 1` runs the language model's core once. Use `--depth 2` for the upstream depth.

The exported graph accepts 6–35 seconds and 192 combined text tokens after the language model expands your description. Shorten the prompt or lyrics if they exceed the limit. Shorter clips still use a padded diffusion window.

## How it works

- `gen_lm_tokens.py` calls the existing C++ language worker and saves its music tokens and text condition.
- `encode_text.py` uses the project's text encoders and prepares the parts of the diffusion input that stay constant across evaluations.
- `hybrid_full.py` runs the exported model in ONNX Runtime on the CPU. The QNN decoder reuses the project's chunk boundaries and stereo reconstruction. Each stage exits before the next loads to release its memory.

All generated models and build files live under the ignored `.work` directory. Keep the ONNX files alongside their external tensors. To rebuild a stale device cache after a driver update, move `.work/graphs/qnn_decoder_cache` aside and run preparation again.

See [measurements and experiments](NOTES.md) for the comparison commands and limits.
