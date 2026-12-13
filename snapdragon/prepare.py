"""Build the language model and both ONNX graphs from the published checkpoint."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from run import HERE, WORK, add_llvm

REVISION = "5d871e92f030e22ff9f2f8b1c61c78ffc7de6549"


def verify_dit(path):
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_prepacking", "1")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    with np.load(path.parent / "dit-check.npz") as sample:
        ref = sample["reference"]
        output = session.run(None, {i.name: sample[i.name] for i in session.get_inputs()})[0]
    error = np.linalg.norm(output - ref) / np.linalg.norm(ref)
    print(f"ONNX velocity relative L2 error vs PyTorch: {error:.3g}", flush=True)
    if output.shape != ref.shape or not np.isfinite(error) or error > 0.001:
        raise RuntimeError("Exported DiT failed its PyTorch comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=WORK / "models")
    parser.add_argument("--offline", action="store_true", help="Use an existing local checkpoint")
    args = parser.parse_args()
    models = args.models.resolve()
    build = WORK / "build"
    llama = build / "_deps/llama-src"
    graphs = WORK / "graphs"
    graphs.mkdir(parents=True, exist_ok=True)
    if not args.offline:
        from huggingface_hub import snapshot_download

        snapshot_download(
            "ACE-Music/ACE-Music-V1-Flash",
            revision=REVISION,
            local_dir=models,
            allow_patterns=["lm/*", "dit/*", "decoder/*"],
            max_workers=2,
        )
    for name in ("lm/model.safetensors", "dit/weights.safetensors", "decoder/weights.safetensors"):
        if not (models / name).is_file():
            parser.error(f"Missing {models / name}")

    env = os.environ.copy()
    env.update(
        ACE_MODELS=str(models),
        ACE_GRAPHS=str(graphs),
        ACEMUSIC_COMPILE="0",
        PYTHONUTF8="1",
        PYTHONPATH=os.pathsep.join(map(str, (HERE.parent, llama / "gguf-py"))),
    )

    add_llvm(env)

    def run(*command):
        subprocess.run(command, cwd=graphs, env=env, check=True)

    target = models / "gguf/lm-Q4_K_M.gguf"
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            raw = Path(temp) / "raw.gguf"
            looped = Path(temp) / "looped.gguf"
            quantized = Path(temp) / target.name
            run(sys.executable, llama / "convert_hf_to_gguf.py", models / "lm", "--outfile", raw, "--outtype", "f16")
            run(
                sys.executable,
                HERE.parent / "src/cpp/convert/convert_lm.py",
                "--gguf",
                raw,
                "--lm",
                models / "lm",
                "--out",
                looped,
            )
            run(build / "bin/llama-quantize.exe", looped, quantized, "Q4_K_M")
            quantized.replace(target)

    for module, name in (("export_decoder_onnx", "decoder_spec_fp16.onnx"), ("export_dit_v2", "dit_velocity_v2.onnx")):
        complete = graphs / (name + ".ready")
        if not (complete.is_file() and (graphs / name).is_file()):
            complete.unlink(missing_ok=True)
            graph = graphs / name
            if module == "export_dit_v2":
                if not (graph.is_file() and (graphs / "dit-check.npz").is_file()):
                    run(sys.executable, "-m", "snapdragon." + module)
                try:
                    verify_dit(graph)
                except Exception:
                    graph.replace(graph.with_suffix(".incomplete"))
                    raise
            else:
                run(sys.executable, "-m", "snapdragon." + module)
            complete.touch()
    print("Preparing the NPU decoder. The first compilation can take several minutes.", flush=True)
    run(sys.executable, "-c", "from snapdragon.hybrid_full import decoder_session; decoder_session()")
    print("Ready. Run snapdragon/run.py with this Python environment.")


if __name__ == "__main__":
    main()
