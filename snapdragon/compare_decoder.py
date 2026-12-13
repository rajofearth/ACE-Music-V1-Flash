"""Compare the stock C++ CPU decoder and QNN on the same 128 latent frames."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from run import HERE, WORK, add_llvm


def main():
    build = WORK / "build"
    env = os.environ.copy()
    add_llvm(env)
    env["PYTHONPATH"] = str(build / "_deps/llama-src/gguf-py")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        gguf = folder / "decoder.gguf"
        subprocess.run(
            [
                sys.executable,
                HERE.parent / "src/cpp/convert/convert_audio_decoder.py",
                "--decoder",
                WORK / "models/decoder",
                "--out",
                gguf,
                "--f16",
            ],
            check=True,
            env=env,
        )
        latent = np.random.default_rng(42).standard_normal((128, 128), dtype=np.float32)
        np.save(folder / "latent.npy", latent)
        subprocess.run(
            [
                build / "acemusic-decode.exe",
                "--device",
                "CPU",
                "--model",
                gguf,
                "--latent",
                folder / "latent.npy",
                "--out",
                folder / "cpu.npy",
            ],
            check=True,
            env=env,
        )
        reference = np.load(folder / "cpu.npy")

    sys.path.insert(0, str(HERE.parent))
    from snapdragon.hybrid_full import QnnDecoder

    decoder = QnnDecoder()
    start = perf_counter()
    result = decoder.decode(latent).numpy()
    elapsed = perf_counter() - start
    if result.shape != reference.shape or not np.isfinite(result).all():
        raise RuntimeError("Invalid QNN output")
    snr = 20 * np.log10(np.linalg.norm(reference) / np.linalg.norm(result - reference))
    print(f"QNN: {elapsed:.3f} s for {len(result)} stereo samples. SNR vs CPU: {snr:.2f} dB")


if __name__ == "__main__":
    main()
