# Snapdragon X Plus measurements

Lenovo IdeaPad Slim 5 14Q8X9, X1P-42-100, 16 GB RAM, Windows 11 24H2. The [setup guide](README.md) builds the unmodified [upstream C++ workers](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/bcd16f844619e1e64dbceabc0e8018a17cb61d8d/src/cpp) with ARM64 clang. Run these commands from the checkout after preparation.

```powershell
$py = ".\snapdragon\.work\venv\Scripts\python.exe"
& $py snapdragon/compare_decoder.py
& $py snapdragon/run.py --out test.wav
& $py snapdragon/run.py --lm-only --depth 2
```

## Decoder

One run on each backend produced 245,760 stereo samples. The NPU path decoded this chunk 38.2 times as fast as the stock CPU path.

| Decoder | Elapsed time |
| --- | ---: |
| Upstream acemusic-decode, CPU (four threads) | 85.531 s |
| QNN, Hexagon NPU plus CPU reconstruction | 2.237 s |

The output signal-to-noise ratio against the CPU waveform was 50.34 dB. QNN logged DMA mapping errors while loading the cached context on this driver. The session still completed with CPU fallback disabled.

The script feeds both decoders the same 128 frames of synthetic noise (NumPy seed 42), equivalent to 5.12 seconds of stereo output. Both timers include waveform reconstruction and exclude model loading and conversion. The CPU uses FP16 GGUF. The NPU uses FP16 ONNX with CPU fallback disabled and reconstructs the waveform in PyTorch. This comparison covers one chunk. It cannot predict the speedup for a full song or establish listening quality.

## Full run

The default 30-second render took 174.11 seconds from launch through WAV output with prepared models, seed 42, depth 1 and nine diffusion evaluations. The file contained 1,440,000 finite stereo frames at 48 kHz with a peak of 0.89. This was one run. We did not time an equivalent full upstream render.

| Stage | Wall time |
| --- | ---: |
| Language model | 20.87 s |
| Text and static inputs | 25.61 s |
| Diffusion, decoding and file output | 127.62 s |

The last stage includes 21.73 seconds to open the diffusion session, 82.43 seconds for sampling, 2.28 seconds to open the NPU session and 17.85 seconds to decode. The rest includes process startup and cleanup.

This test used local copies of the pinned weights. We rebuilt the native workers, converted the language model, exported the decoder, compiled its NPU cache and resumed a prior diffusion export. Its relative L2 error against the PyTorch reference was 1.03e-6 on the deterministic test input. The disk-backed loader ran for that reference check. A complete export from scratch with the new loader remains untested.

## Thread experiment

With the same Q4_K_M model, depth 2, seed 42 and drafting off, the unchanged worker took 17.71, 17.70 and 19.05 seconds for the 750-token music stage. Forcing eight threads took 17.85, 16.22 and 20.50 seconds. The medians were 17.71 and 17.85 seconds. The ranges overlap, so this fork keeps the upstream thread settings.

The [earlier experiment log](https://github.com/rajofearth/ACE-Music-V1-Flash/blob/d3728ccf11cfd286694c2b69ac67928d2f073529/snapdragon/NOTES.md) records the exploratory work. Its estimates and old paths are historical.
