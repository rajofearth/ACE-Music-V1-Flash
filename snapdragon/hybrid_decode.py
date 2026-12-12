import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repo"))

from acemusic.backend.pytorch.audio_decoder_model import istft_center_true  # noqa: E402

t_all = time.perf_counter()

import onnxruntime as ort
import onnxruntime_qnn as qnn_ep

cache_dir = ROOT / "qnn_decoder_cache"
ctx_model = cache_dir / "decoder_npu_ctx.onnx"
ort.register_execution_provider_library("QNNExecutionProvider", qnn_ep.get_library_path())
devs = ort.get_ep_devices()
npu = [d for d in devs if d.ep_name == "QNNExecutionProvider" and "NPU" in repr(d.device.type)][0]

so = ort.SessionOptions()
so.log_severity_level = 3
so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
model_path = str(ROOT / "decoder_spec_fp16.onnx")
if ctx_model.exists():
    model_path = str(ctx_model)
    print(f"using cached context {ctx_model}", flush=True)
else:
    so.add_session_config_entry("ep.context_enable", "1")
    so.add_session_config_entry("ep.context_file_path", str(ctx_model))
    so.add_session_config_entry("ep.context_embed_mode", "0")
so.add_provider_for_devices([npu], {"backend_path": qnn_ep.get_qnn_htp_path(), "htp_performance_mode": "burst"})
t0 = time.perf_counter()
sess = ort.InferenceSession(model_path, sess_options=so)
print(f"session created in {time.perf_counter()-t0:.1f}s providers={sess.get_providers()}", flush=True)
in_name = sess.get_inputs()[0].name

latent = np.load(ROOT / sys.argv[1]).astype(np.float32) if len(sys.argv) > 1 else np.load(ROOT / "dit_hybrid_latent.npy").astype(np.float32)
print(f"latent {latent.shape}", flush=True)

chunk, overlap, spl = 128, 32, 1920
window = torch.hann_window(4096)
total = len(latent)
last = max(0, total - chunk)
starts = list(range(0, last, chunk - overlap)) + [last]
print(f"chunk starts: {starts}", flush=True)

pieces = []
position = 0
t_dec = time.perf_counter()
for start in starts:
    end = min(total, start + chunk)
    stable_end = end if start == last else end - overlap // 2
    if stable_end * spl <= position:
        continue
    feats = np.ascontiguousarray(latent[start:end].T[None], dtype=np.float16)  # [1,128,frames]
    left_np, right_np = sess.run(None, {in_name: feats})
    waves = []
    for spec in (left_np, right_np):
        ch = torch.from_numpy(np.array(spec, copy=True)).float()
        spectrum = torch.complex(ch[:, 0], ch[:, 1]).transpose(1, 2)
        spectrum = F.pad(spectrum, (0, 0, 0, 1))
        waves.append(istft_center_true(spectrum, 4096, 480, 4096, window, (end - start) * spl)[0])
    audio = torch.stack(waves, dim=1)  # [samples, 2]
    pieces.append(audio[position - start * spl: (stable_end - start) * spl])
    position = stable_end * spl
    print(f"  chunk @{start}: cumulative {time.perf_counter()-t_dec:.1f}s", flush=True)

pcm = torch.cat(pieces).numpy().astype(np.float32)
decode_s = time.perf_counter() - t_dec
peak = float(np.abs(pcm).max()) if len(pcm) else 0.0
print(f"pcm {pcm.shape} ({len(pcm)/48000:.2f}s) peak={peak:.3f} decode_wall={decode_s:.1f}s", flush=True)
if peak > 0:
    pcm = pcm * (0.89 / peak)
import soundfile as sf

out = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "dit_hybrid_music.wav")
sf.write(str(out), pcm, 48000, subtype="FLOAT")
print(f"saved {out} total_elapsed={time.perf_counter()-t_all:.1f}s", flush=True)
