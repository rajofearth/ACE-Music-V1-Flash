"""Sample the latent on the CPU, then decode overlapping windows on the Hexagon NPU."""

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
from acemusic.backend.pytorch.dit_noise import seeded_noise
from acemusic.backend.pytorch.dit_sampling import flow_sample

GRAPHS = Path(os.environ.get("ACE_GRAPHS", Path(__file__).resolve().parent / ".work/graphs"))


def sample(evals, seed):
    with np.load("inputs.npz") as inputs:
        frames = int(inputs["frames"])
        source = torch.from_numpy(inputs["source"])
        shift = float(inputs["shift"])
        feed = {key: inputs[key] for key in ("audio_static_h", "prompt_h", "lyric_h")}
    initial = torch.cat((seeded_noise(frames, seed), source[frames:]))
    started = time.perf_counter()
    session = ort.InferenceSession(str(GRAPHS / "dit_velocity_v2.onnx"), providers=["CPUExecutionProvider"])

    print(f"DiT session: {time.perf_counter() - started:.2f} s", flush=True)

    def predict(x0, eps, t):
        state = (1 - t) * x0 + t * eps
        state[frames:] = source[frames:]
        feed["noisy"] = state.numpy()
        feed["t"] = np.asarray([t], dtype=np.float32)
        return torch.from_numpy(session.run(None, feed)[0])

    start = time.perf_counter()
    result = flow_sample("ab3", predict, initial, evals, shift)
    print(f"DiT: {evals} evaluations in {time.perf_counter() - start:.2f} s", flush=True)
    return result[:frames].numpy()


def decoder_session():
    import onnxruntime_qnn as qnn

    ort.register_execution_provider_library("QNNExecutionProvider", qnn.get_library_path())
    devices = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider" and "NPU" in repr(d.device.type)]
    if not devices:
        raise RuntimeError("No QNN NPU detected. Check the Snapdragon NPU driver.")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    cache = GRAPHS / "qnn_decoder_cache" / "decoder_npu_ctx.onnx"
    cache.parent.mkdir(exist_ok=True)
    model = cache
    if not cache.exists() or not cache.with_name("decoder_npu_ctx_qnn.bin").is_file():
        model = GRAPHS / "decoder_spec_fp16.onnx"
        options.add_session_config_entry("ep.context_enable", "1")
        options.add_session_config_entry("ep.context_file_path", str(cache))
        options.add_session_config_entry("ep.context_embed_mode", "0")
    options.add_provider_for_devices(
        [devices[0]], {"backend_path": qnn.get_qnn_htp_path(), "htp_performance_mode": "burst"}
    )
    return ort.InferenceSession(str(model), sess_options=options)


class QnnDecoder(AceMusicFlashAudioDecoder):
    """Keep upstream chunk boundaries and inverse STFT, replacing just the spectral network."""

    def __init__(self):
        # The graph is exported for one 128-frame chunk. Avoid loading a second
        # copy of its weights through the PyTorch network constructor.
        self.device = torch.device("cpu")
        self.chunk = 128
        self.overlap = 32
        self.samples_per_latent = 1920
        self.window = torch.hann_window(4096)
        self.half = True
        self.session = decoder_session()
        self.input_name = self.session.get_inputs()[0].name

    def forward(self, features):
        output = self.session.run(None, {self.input_name: features.contiguous().numpy()})
        return tuple(torch.from_numpy(channel) for channel in output)

    def decode(self, latent, *, start_sample=0):
        if len(latent) < self.chunk:
            raise ValueError(f"Need at least {self.chunk} latent frames for the QNN graph")
        return super().decode(latent, start_sample=start_sample)


def render(evals, seed, path):
    latent = sample(evals, seed)
    gc.collect()
    started = time.perf_counter()
    decoder = QnnDecoder()
    print(f"QNN session: {time.perf_counter() - started:.2f} s", flush=True)
    started = time.perf_counter()
    pcm = decoder.decode(latent).numpy()
    print(f"Decoded {len(pcm) / 48000:.2f} s in {time.perf_counter() - started:.2f} s", flush=True)
    if not np.isfinite(pcm).all() or len(pcm) != len(latent) * decoder.samples_per_latent or not np.any(pcm):
        raise RuntimeError("Invalid decoder output")
    with open(path, "xb") as output:
        sf.write(output, pcm * (0.89 / np.abs(pcm).max()), 48000, subtype="FLOAT", format="WAV")


if __name__ == "__main__":
    render(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
