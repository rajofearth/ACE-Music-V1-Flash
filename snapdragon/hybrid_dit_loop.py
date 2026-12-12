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
from acemusic.backend.pytorch.dit_noise import seeded_noise  # noqa: E402
from acemusic.backend.pytorch.dit_sampling import flow_sample  # noqa: E402

ASSETS = ROOT / "models-arm64" / "dit"
L, LP, LL = 876, 167, 25
HIDDEN = 2048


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
    print(f"shift={shift}", flush=True)

    silence_name, silence_np = read_one_tensor(
        ASSETS / "weights.safetensors", ["model.silence_latents", "silence_latents"]
    )
    print(f"silence tensor {silence_name}: {silence_np.shape} {silence_np.dtype}", flush=True)
    silence_np = silence_np.reshape(-1, 128)
    reps = -(-L // len(silence_np))
    source_np = np.tile(silence_np, (reps, 1))[:L].astype(np.float32)

    codes_list = np.load(ROOT / "dit_repro_music_tokens.npy").tolist()
    codes_np = np.asarray(codes_list + [codes_list[-1]], dtype=np.int64)  # repeat last token (dit.py)
    assert codes_np.shape == (L,), codes_np.shape
    chunk_mask_np = (np.arange(L) < len(codes_list)).astype(np.int64)

    prompt_raw = np.load(ROOT / "dump_out" / "prompt.npy").astype(np.float32)
    lyric_raw = np.load(ROOT / "dump_out" / "lyric.npy").astype(np.float32)
    print(f"prompt_raw={prompt_raw.shape} lyric_raw={lyric_raw.shape}", flush=True)
    assert prompt_raw.shape == (LP, 1024) and lyric_raw.shape == (LL, 1024)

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

    import onnxruntime as ort

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(ROOT / os.environ.get("DIT_MODEL", "dit_velocity_session.onnx")), providers=["CPUExecutionProvider"])
    print(f"ort session created in {time.perf_counter()-t0:.1f}s providers={sess.get_providers()}", flush=True)

    frames = len(codes_list)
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
        t0 = time.perf_counter()
        out = sess.run(None, feed)[0]
        calls["t"] += time.perf_counter() - t0
        calls["n"] += 1
        print(f"  eval {calls['n']}: cumulative onnx {calls['t']:.1f}s", flush=True)
        return torch.from_numpy(np.array(out, copy=True))

    t0 = time.perf_counter()
    nfe = int(os.environ.get("DIT_NFE", "9"))
    result = flow_sample("ab3", predict, torch.from_numpy(initial_np), nfe, shift)
    solver_s = time.perf_counter() - t0
    latent = result[:frames].numpy().astype(np.float32)
    out_path = ROOT / os.environ.get("DIT_OUT", "dit_hybrid_latent.npy")
    np.save(out_path, latent)
    print(f"saved {out_path} shape={latent.shape} finite={np.isfinite(latent).all()}", flush=True)
    print(f"solver {solver_s:.1f}s over {calls['n']} evals ({solver_s/max(calls['n'],1):.2f}s/eval); total {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
