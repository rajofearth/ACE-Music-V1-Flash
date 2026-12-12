# ACE-Music V1 Flash on Snapdragon X Plus (Windows ARM64) — measured state

Goal: generate a ~30 s ringtone on-device in under 3 minutes. All times below measured on this machine (Snapdragon X Plus X1P42100, 8 Oryon cores, Adreno X1-45, Hexagon NPU HTP v73, 16 GB RAM), mostly solo unless noted.

## What works (hybrid pipeline, all pieces proven)

| Stage | Backend | Measured |
|---|---|---|
| LM tokens | llama.cpp Vulkan (Adreno), Q4_K_M, loop-depth 1, int-dot OFF | music decode 875 tok in 39.6 s = 22.1 tok/s solo; plan+music wall ~110 s incl loads (first-ever run paid ~35 s Vulkan pipeline compile in plan prefill) |
| DiT velocity evals (876 frames) | ORT CPU EP on `dit_velocity_session.onnx` (fp32, ~80k nodes, external per-tensor files in scratch root — do not delete) | ~8–10 s/eval typical; AB3 steps8 = 9 evals ≈ 85–97 s solver; steps6 = 7 evals ≈ 63–83 s (some evals spike to 20–30 s, likely arena/page pressure) |
| Audio decoder | QNN EP on Hexagon NPU, fp16 graph + context cache | 2.15 s/chunk warm; 9 chunks ≈ 19.7 s; session create from cache ~2 s (cold compile 217 s once) |
| Text condition | ggml (in LM/audio workers) or overlap | 13–27 s, overlaps LM tail in whole-song mode |

Integrated DiT+decoder one-process run (`hybrid_full.py`, steps6, includes loads + session creates): **151.4 s** for the 35 s session. Decoder alone: 22.0 s script total.

## Budget verdict for <180 s (30 s song)

- **Warm service (models resident, pipelines compiled): ~150 s at steps8, ~135 s at steps6 → under 3 min ✓.** Quality: steps8 = reference; steps6 latent SNR 27.5 dB / PCM SNR 16.7 dB vs steps8; steps4 PCM SNR only 10.6 dB (too smeared, don't ship).
- **Cold one-shot CLI: ~230–260 s ✗.** The gap is one-time costs: Vulkan pipeline compile (~35 s), ORT session create (~35 s), torch/flow loads (~10–25 s), GGUF loads (~15 s). `ORT_ENABLE_ALL` doesn't help (9.2/9.1/7.8 s per eval vs 9.6 s basic; saving optimized graph fails >2 GB protobuf).
- 30 s vs 35 s saves ~14% of LM tokens only; DiT graph here is fixed 876 frames (re-export at 776 for a true 30 s graph, ~5 min one-time).

## Proven dead ends (don't retry)

- PyTorch ARM64 Transformers LM: 0.20 tok/s (BF16 fallback kernels). Torch CPU decoder: 960 s/chunk + 26 GB im2col OOM.
- MSVC-built ggml: NEON branch dead (`__ARM_NEON`/`__fp16` undefined under cl.exe) → scalar kernels, 2.9 tok/s LM even at 8 threads. Fixed by building with native clang (llvm-mingw): FP16_VA + dotprod/i8mm live, prefill 75 s → 2.9 s.
- ggml Vulkan DiT: 33 s/eval (matmul-bound, ~70 GFLOPS effective; no coopmat on Adreno driver; toggles stream-K/fusion/GDN-chunked all no-ops). Full-context AB3 path pathological (>1200 s, killed).
- DirectML (WindowsML) on the 70k-node DiT graph: session init fails (AbiCustomRegistry 80070057; with opt off: FusedGraphKernel OOM, then GPU device-lost → CPU fallback). Small graphs work (smoke 23 ms).
- QNN whole-tower / whole-DiT graphs: NPU execute error 1003 on 2nd partition; GPU finalize 6022. HTP also has an exp() bug for x ≲ −87 (clamp GDN exp args ≥ −30; fix proven on standalone GDN, 17.6 ms).
- FP16 DiT graph via blanket conversion: mixed-type Gemm errors (Resize/timestep subgraphs must stay fp32). ORT transformers fp16 converter not available in pip builds tried (0.1.5 wheel is a stub).
- Drafter (DSpark): music drafting measured slower upstream; text-only gain ≤9% of LM time. Skip.

## Key wins found

- Threads: ACE defaults capped at 4 (SMT heuristic `/2` in `backend.h`, llama.cpp default) on an 8-core no-SMT chip. Patched locally (env `ACEMUSIC_CPU_THREADS`, full concurrency).
- Loop depth 1 (`ACEMUSIC_LOOP_DEPTH=1`): −20% LM layers, quality −0.3% SongBench (repo RESULTS).
- Sampler: whole-song + AB3 steps8 = 56% less DiT compute than default streaming steps15 (sampler agent measured; `generate.py` locally patched: `ACEMUSIC_DIT_STEPS` env, default 8).
- Vulkan int-dot path hangs on Adreno → `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` required. `GGML_VK_VISIBLE_DEVICES=0` selects the real Adreno.
- QNN context cache keys are session config entries (`ep.context_enable` etc.), not provider options: 261 s → 1.0 s session create.
- INT8 QDQ on HTP: 2× warm vs FP16 on matmul proxy (2.2 ms vs 4.4 ms), ~3 s compile, but 4.2% max error — needs per-graph listening validation.

## Artifacts (scratch root)

- `dit_velocity_session.onnx` + ~353 external per-tensor files in scratch root (~5.9 GB fp32 total) — keep together, move together.
- `decoder_spec_fp16.onnx`, `qnn_decoder_cache/` (NPU context cache), `dit_fp16/` (broken mixed-type conversion, ignore).
- Scripts: `hybrid_full.py` (integrated DiT+decoder), `hybrid_dit_loop.py`, `hybrid_decode.py`, `bench_lm_cpp.py` (ready, unrun solo CPU-LM number), `run-vulkan.bat`, `run-clang.bat`, `build-vulkan.bat`, `build-clang.bat`.
- Audio: `dit_hybrid_music.wav` (steps8, via separate scripts), `dit_hybrid_full.wav` (steps6 integrated), `ringtone-local.mp3/.m4r` (first fully-local CPU-clang generation, 28m46s wall contended).
- Local source patches (uncommitted): `repo/src/cpp/src/backend.h`, `repo/src/cpp/tools/acemusic-lm.cpp` (threads), `repo/acemusic/generate.py` (steps env).

## RAM-at-idle (local agent verdict)

Normal Windows behavior under real committed load, not a leak: Memory Compression ~250 MB resident (1.6%), nonpaged pool flat ~1.05 GB, standby squeezed near zero under load. Baseline commit ~15 GB from always-on stack (Steam, Hex, T3/Electron, WebViews) leaves little headroom on 16 GB. Historical pagefile peak 31 GB = our parallel-job spikes. General Copilot+ PC question continues in its own thread.

## Next steps ranked

1. Service-ize the hybrid (one warm process: LM subprocess + ORT DiT + NPU decoder sessions resident) — this is what actually delivers <3 min.
2. Re-export DiT graph at 30 s shapes (L=776) and prompt-length buckets (167/25 here; lengths vary per song).
3. Layerwise NPU DiT (per-layer sessions + exp-clamp fix) — biggest remaining speed pool, partition bug is the risk.
4. Solo CPU-clang LM number via `bench_lm_cpp.py` (for LM-CPU vs LM-Vulkan choice when GPU is busy).

## Morning demo (2026-12-12, fresh 30 s, reboot resumed)

- 06:13 laptop rebooted on a Windows Update planned restart (MoUsoCoreWorker 06:13:07 after Lenovo driver update); session and all background work died with T3. Resumed 10:26.
- CPU-clang LM solo (depth1, NEON, 8 threads): plan 161 tok decode 4.3 s total, music 750 tok decode 11.6 s (61 tok/s). Faster than Vulkan LM solo (22 tok/s music).
- Fresh 30 s chain as run: LM gen+tokenize 30.5 s → encoder dump 34.7 s (demo plumbing only; in-process tower encode is ~2 s) → integrated DiT+decoder (`hybrid_full.py`, steps6, 876-frame graph padded) 159.4 s (prep 14.5 + ORT create 38 + solver 85.9 over 7 evals + decoder create 2.3 + decode 17.7). Sum as-run ≈ 225 s.
- Warm projection (sessions resident, no loads/compiles): LM stages ~16 s + DiT solver ~65 s (steps6 typical evals ~9 s) + decoder ~18 s ≈ 100 s. Steps8 ≈ 120 s. Under 3 min warm ✓, cold one-shot ✗ (~225 s).
- Quality: steps6 vs steps8 PCM SNR 16.7 dB, steps4 10.6 dB (skip steps4). Demo wav: `dit_hybrid30.wav` (steps6). Caveat: lyric condition cropped 34→25 rows to fit the fixed graph (LL=25).
- ORT_DISABLE_ALL is worse (115 s create, ~19 s/eval). ENABLE_ALL barely helps (7.8–9.2 s/eval). Basic opts stay.

## Night-cap results (2026-12-12 late)

- 06:13 laptop rebooted on a Windows Update planned restart (MoUsoCoreWorker, after Lenovo driver update). Everything tied to the T3 session died; resumed 10:26. Lesson: no persistence across reboots — keep heavy work in short foreground runs.
- **CPU-clang LM solo is fast**: plan 161 tok decode 4.3 s, music 750 tok decode 11.6 s (**61 tok/s**, depth1, NEON, 8 threads). Faster than Vulkan LM (22 tok/s). All earlier 2.9–4.3 tok/s readings were contention artifacts.
- Dynamic INT8 and QDQ on the DiT ONNX graph: dead ends. Most MatMul weights sit behind Transpose nodes so ORT quantization skips them (model stays 5.58 GB); the little QDQ that applies destroys accuracy (RMS err 0.90 vs ref RMS 1.39). FP16 conversion via onnxconverter-common: killed after ~50 min thrashing on the 5.9 GB load (also >2 GB protobuf walls). Manual cast-insertion remains untested.
- QNN whole-graph compile killed at ~30 min (single-threaded compiler, ~1 core, 6.3 GB resident). Layerwise NPU (Astra's top remaining route) not yet attempted on DiT layers; tower agent's findings stand: HTP exp bug (clamp ≥ −30), whole-graph execute 1003, GPU finalize 6022.
- Compact GDN (tower block solver, leaf 16) verified on captured DiT layer-0 inputs: rel RMS 2e-7 vs reference. Re-exported graph `dit_velocity_v2.onnx`: 20,549 nodes (was ~80k), CPU EP eval 6.1–6.5 s at 876 tokens, session create 23.8 s. This is the current best DiT graph.
- Integrated DiT+decoder (`hybrid_full.py`, steps6, v1 graph): 151.4 s incl loads/creates; solver 83 s/7 evals. Fresh 30 s demo chain as run: LM gen+tokenize 30.5 s + encoder dump 34.7 s (demo plumbing only) + integrated 159.4 s ≈ 225 s cold.
- **Warm totals (sessions resident): LM ~16 s + DiT steps8 ~85 s (steps6 ~65 s) + decoder ~18 s ≈ 120 s (steps8) / ~100 s (steps6) for 35 s; ~110 s / ~90 s for 30 s.** Under 3 min warm ✓. Under 60 s needs DiT ≤ ~4 s/eval: only layerwise-NPU or a working fp16/DirectML path gets there; neither is proven yet.
- Quality gates: steps8 = reference. Steps6 PCM SNR 16.7 dB vs steps8 (borderline). Steps4 PCM SNR 10.6 dB (too smeared, skip).
