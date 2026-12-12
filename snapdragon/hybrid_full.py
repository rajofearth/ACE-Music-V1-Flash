"""Integrated hybrid render: DiT loop (ORT CPU) + audio decoder (QNN NPU) in one process.

Inputs (defaults reuse the Vulkan-LM session 06242b42 artifacts):
  dit_repro_music_tokens.npy, dump_out/prompt.npy, dump_out/lyric.npy
Env: DIT_NFE (default 7 = AB3 steps6), DIT_OUT_WAV, DIT_MODEL (onnx path)
Output: wav from the decoder, normalized to 0.89 peak.
"""
import gc
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repo"))

import export_dit_session as spike  # noqa: E402
from acemusic.backend.pytorch.audio_decoder_model import istft_center_true  # noqa: E402
from acemusic.backend.pytorch.dit_noise import seeded_noise  # noqa: E402
from acemusic.backend.pytorch.dit_sampling import flow_sample  # noqa: E402

ASSETS = ROOT / "models-arm64" / "dit"
L, LP, LL = 876, 167, 25
HIDDEN = 2048
NFE = int(os.environ.get("DIT_NFE", "7"))


def read_one_tensor(path, candidates):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for name in candidates:
        if name in header:
            entry = header[name]
            begin = 8 + header_len + entry["data_offsets"][0]
            end = 8 + header_len + entry["data_offsets"][1]
            raw = mm[begin:end].tobytes()
            shape = entry["shape"]
            if entry["dtype"] == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = ((u16.astype(np.uint32) << 16).view(np.float32)).reshape(shape)
            elif entry["dtype"] == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            elif entry["dtype"] == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
            else:
                raise ValueError(entry["dtype"])
            return name, np.array(arr, copy=True)
    raise KeyError(candidates)


def main():
    t_all = time.perf_counter()
    config, flow, tower = spike.load_flow_and_tower(ASSETS)
    shift = float(config.get("sampler", {}).get("shift", 1.0))

    _, silence_np = read_one_tensor(ASSETS / "weights.safetensors",
                                    ["model.silence_latents", "silence_latents"])
    silence_np = silence_np.reshape(-1, 128)
    reps = -(-L // len(silence_np))
    source_np = np.tile(silence_np, (reps, 1))[:L].astype(np.float32)

    codes_list = np.load(ROOT / os.environ.get("TOKENS_NPY", "dit_repro_music_tokens.npy")).tolist()
    frames = len(codes_list)
    codes_np = np.asarray(codes_list + [codes_list[-1]] * (L - frames), dtype=np.int64)
    chunk_mask_np = (np.arange(L) < frames).astype(np.int64)

    dump_dir = ROOT / os.environ.get("DUMP_DIR", "dump_out")
    prompt_raw = np.load(dump_dir / "prompt.npy").astype(np.float32)
    lyric_raw = np.load(dump_dir / "lyric.npy").astype(np.float32)

    def fit_rows(a, n):
        if len(a) >= n:
            return a[:n]
        return np.pad(a, ((0, n - len(a)), (0, 0)))

    prompt_raw, lyric_raw = fit_rows(prompt_raw, LP), fit_rows(lyric_raw, LL)
    print(f"prompt_raw={prompt_raw.shape} lyric_raw={lyric_raw.shape} (graph LP={LP} LL={LL})", flush=True)

    with torch.inference_mode():
        source = torch.from_numpy(source_np)
        chunk_mask = torch.from_numpy(chunk_mask_np)
        codes = torch.from_numpy(codes_np)
        pos = torch.arange(L)
        table = flow.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        src_emb = flow.src_proj(source)
        mask_emb = flow.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        music_h = flow.embeddings.ace_music_token_proj(flow.embeddings.ace_music_token_embed(codes))
        w = flow.proj_in.weight[:, :, 0]
        audio_static_h = (
            F.linear(src_emb, w[:, HIDDEN:2 * HIDDEN])
            + F.linear(mask_emb, w[:, 2 * HIDDEN:3 * HIDDEN])
            + F.linear(time_emb, w[:, 3 * HIDDEN:4 * HIDDEN])
            + flow.proj_in.bias
            + music_h
        )
        prompt_h = flow.prompt_proj(torch.from_numpy(prompt_raw)[None])
        lyric_h = flow.lyric_proj(torch.from_numpy(lyric_raw)[None])
    static_np = np.ascontiguousarray(audio_static_h.numpy(), dtype=np.float32)
    prompt_np = np.ascontiguousarray(prompt_h.numpy(), dtype=np.float32)
    lyric_np = np.ascontiguousarray(lyric_h.numpy(), dtype=np.float32)
    del flow, tower
    gc.collect()
    print(f"[prep] static/prompt/lyric ready at {time.perf_counter()-t_all:.1f}s", flush=True)

    import onnxruntime as ort

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(ROOT / os.environ.get("DIT_MODEL", "dit_velocity_session.onnx")),
                                providers=["CPUExecutionProvider"])
    print(f"[dit] session created in {time.perf_counter()-t0:.1f}s", flush=True)

    noise = seeded_noise(frames, 42)
    if not isinstance(noise, torch.Tensor):
        noise = torch.as_tensor(np.asarray(noise), dtype=torch.float32)
    initial_np = np.concatenate([noise.numpy(), source_np[frames:]], axis=0).astype(np.float32)
    mask_t = torch.from_numpy(chunk_mask_np.astype(bool))
    source_t = torch.from_numpy(source_np)
    calls = {"n": 0, "t": 0.0}

    def predict(x0, eps, t):
        state = (1 - t) * x0 + t * eps
        value = torch.where(mask_t[:, None], state, source_t)
        feed = {
            "noisy": np.ascontiguousarray(value.numpy(), dtype=np.float32),
            "audio_static_h": static_np,
            "prompt_h": prompt_np,
            "lyric_h": lyric_np,
            "t": np.asarray([t], dtype=np.float32),
        }
        t1 = time.perf_counter()
        out = sess.run(None, feed)[0]
        calls["t"] += time.perf_counter() - t1
        calls["n"] += 1
        print(f"  dit eval {calls['n']} done (cum {calls['t']:.1f}s)", flush=True)
        return torch.from_numpy(np.array(out, copy=True))

    t1 = time.perf_counter()
    result = flow_sample("ab3", predict, torch.from_numpy(initial_np), NFE, shift)
    latent = result[:frames].numpy().astype(np.float32)
    print(f"[dit] solver {time.perf_counter()-t1:.1f}s over {calls['n']} evals", flush=True)
    del sess
    gc.collect()

    # --- audio decoder on NPU (QNN EP, context-cached) ---
    import onnxruntime_qnn as qnn_ep

    ctx_model = ROOT / "qnn_decoder_cache" / "decoder_npu_ctx.onnx"
    ort.register_execution_provider_library("QNNExecutionProvider", qnn_ep.get_library_path())
    devs = ort.get_ep_devices()
    npu = [d for d in devs if d.ep_name == "QNNExecutionProvider" and "NPU" in repr(d.device.type)][0]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    model_path = str(ROOT / "decoder_spec_fp16.onnx")
    if ctx_model.exists():
        model_path = str(ctx_model)
    else:
        so.add_session_config_entry("ep.context_enable", "1")
        so.add_session_config_entry("ep.context_file_path", str(ctx_model))
        so.add_session_config_entry("ep.context_embed_mode", "0")
    so.add_provider_for_devices([npu], {"backend_path": qnn_ep.get_qnn_htp_path(),
                                        "htp_performance_mode": "burst"})
    t1 = time.perf_counter()
    dsess = ort.InferenceSession(model_path, sess_options=so)
    print(f"[decoder] session created in {time.perf_counter()-t1:.1f}s", flush=True)
    in_name = dsess.get_inputs()[0].name

    chunk, overlap, spl = 128, 32, 1920
    window = torch.hann_window(4096)
    total = len(latent)
    last = max(0, total - chunk)
    starts = list(range(0, last, chunk - overlap)) + [last]
    pieces = []
    position = 0
    t1 = time.perf_counter()
    for start in starts:
        end = min(total, start + chunk)
        stable_end = end if start == last else end - overlap // 2
        if stable_end * spl <= position:
            continue
        feats = np.ascontiguousarray(latent[start:end].T[None], dtype=np.float16)
        left_np, right_np = dsess.run(None, {in_name: feats})
        waves = []
        for spec in (left_np, right_np):
            ch = torch.from_numpy(np.array(spec, copy=True)).float()
            spectrum = torch.complex(ch[:, 0], ch[:, 1]).transpose(1, 2)
            spectrum = F.pad(spectrum, (0, 0, 0, 1))
            waves.append(istft_center_true(spectrum, 4096, 480, 4096, window, (end - start) * spl)[0])
        audio = torch.stack(waves, dim=1)
        pieces.append(audio[position - start * spl: (stable_end - start) * spl])
        position = stable_end * spl
    pcm = torch.cat(pieces).numpy().astype(np.float32)
    print(f"[decoder] {len(pcm)/48000:.2f}s audio in {time.perf_counter()-t1:.1f}s", flush=True)

    peak = float(np.abs(pcm).max()) if len(pcm) else 0.0
    if peak > 0:
        pcm = pcm * (0.89 / peak)
    import soundfile as sf

    out = ROOT / os.environ.get("DIT_OUT_WAV", "dit_hybrid_full.wav")
    sf.write(str(out), pcm, 48000, subtype="FLOAT")
    print(f"saved {out} TOTAL {time.perf_counter()-t_all:.1f}s (DiT+decoder, LM excluded)", flush=True)


if __name__ == "__main__":
    main()
