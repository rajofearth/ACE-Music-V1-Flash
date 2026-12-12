"""Encode a session condition to DiT text-tower embeddings (prompt.npy/lyric.npy).

Closes the LM -> DiT chain gap: takes the condition dict stored in a session
state (caption/lyrics/duration/bpm/keyscale/timesignature/vocal_language) and
writes the [L,1024] fp32 encoder outputs the hybrid DiT loop consumes.
Usage: python encode_text.py [condition.json] [out_dir]
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "repo"))
os.environ.setdefault("ACEMUSIC_COMPILE", "0")
os.environ.setdefault("ACEMUSIC_ENCODER_BITS", "0")

import numpy as np
import torch  # noqa: E402

from acemusic.backend.pytorch.dit import AceMusicFlashDiT  # noqa: E402


def main():
    cond_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dit30_condition.json"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "encode_out"
    out_dir.mkdir(exist_ok=True)
    condition = json.loads(cond_path.read_text(encoding="utf-8"))
    print(f"condition: { {k: str(v)[:60] for k, v in condition.items()} }", flush=True)

    t0 = time.perf_counter()
    dit = AceMusicFlashDiT(ROOT / "models-arm64" / "dit", "cpu")
    print(f"loaded DiT (encoders) in {time.perf_counter()-t0:.1f}s", flush=True)

    if os.environ.get("ENCODE_FP32") == "1":
        for embed, tower in dit.encoders.values():
            embed.weight.data = embed.weight.data.float()
            tower.float()
        print("encoders cast to fp32", flush=True)

    t1 = time.perf_counter()
    with torch.inference_mode():
        hidden, hits = dit._conditions(condition)
    print(f"encoded in {time.perf_counter()-t1:.1f}s hits={hits}", flush=True)

    for name, tensor in zip(("prompt", "lyric"), hidden):
        arr = tensor[0].float().numpy()
        out = out_dir / f"{name}.npy"
        np.save(out, arr)
        print(f"saved {out} shape={arr.shape} rms={np.sqrt((arr.astype(np.float64)**2).mean()):.4f}", flush=True)

    dump = ROOT / "dump30"
    for name in ("prompt", "lyric"):
        ref_path = dump / f"{name}.npy"
        if ref_path.exists():
            ref = np.load(ref_path).astype(np.float32)
            mine = np.load(out_dir / f"{name}.npy")
            n = min(len(ref), len(mine))
            d = np.abs(ref[:n].astype(np.float64) - mine[:n].astype(np.float64))
            print(f"vs ggml dump {name}: n={n} maxdiff={d.max():.5f} rms={np.sqrt((d**2).mean()):.5f} ref_rms={np.sqrt((ref[:n].astype(np.float64)**2).mean()):.4f}", flush=True)


if __name__ == "__main__":
    main()
