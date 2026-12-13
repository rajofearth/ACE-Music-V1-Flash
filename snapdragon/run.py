"""Run each model in a separate process so Windows can release its memory between stages."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
WORK = HERE / ".work"
CAPTION = (
    "Short instrumental phone ringtone, catchy repeating melodic hook that loops cleanly, "
    "bright marimba and synth pluck lead melody, punchy electronic drums, warm bouncy bass, "
    "cheerful energetic mood, clean modern production, no vocals"
)
LYRICS = "[Hook - Bright synth pluck melody, punchy drums]\n\n[Hook - Catchy melody repeats]"


def add_llvm(env):
    llvm = env.get("LLVM_BIN")
    if not llvm and "LOCALAPPDATA" in env:
        packages = Path(env["LOCALAPPDATA"]) / "Microsoft/WinGet/Packages"
        llvm = next(packages.glob("MartinStorsjo.LLVM-MinGW.UCRT*/llvm-mingw-*-aarch64/bin"), None)
    if llvm:
        env["PATH"] = str(llvm) + os.pathsep + env["PATH"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caption", default=CAPTION)
    parser.add_argument("--lyrics", help="Short lyrics or an instrumental cue")
    parser.add_argument("--seconds", type=int, default=30, choices=range(6, 36), metavar="6..35")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--evals", type=int, choices=range(2, 33), default=9, metavar="2..32")
    parser.add_argument("--models", type=Path, default=WORK / "models")
    parser.add_argument("--build", type=Path, default=WORK / "build")
    parser.add_argument("--graphs", type=Path, default=WORK / "graphs")
    parser.add_argument("--out", type=Path, default=Path("song.wav"))
    parser.add_argument("--lm-only", action="store_true", help="Time the language model alone")
    args = parser.parse_args()
    if args.lyrics is None:
        args.lyrics = LYRICS if args.caption == CAPTION else "[Instrumental]"
    if not (args.build / "acemusic-lm.exe").is_file():
        parser.error("Missing native language model worker. Run snapdragon/setup-env.ps1 first.")
    if not (args.models / "gguf/lm-Q4_K_M.gguf").is_file():
        parser.error("Missing converted language model. Run snapdragon/prepare.py first.")
    if not args.lm_only:
        for name in ("dit_velocity_v2.onnx", "decoder_spec_fp16.onnx"):
            if not (args.graphs / name).is_file() or not (args.graphs / (name + ".ready")).is_file():
                parser.error(f"Preparation of {name} is incomplete. Run snapdragon/prepare.py first.")
        if args.out.exists():
            parser.error(f"{args.out} exists. Pick a new --out path.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(HERE.parent),
        PYTHONUTF8="1",
        ACEMUSIC_COMPILE="0",
        ACEMUSIC_CPP_DIR=str(args.build.resolve()),
        ACEMUSIC_LOOP_DEPTH=str(args.depth),
        ACE_MODELS=str(args.models.resolve()),
        ACE_GRAPHS=str(args.graphs.resolve()),
    )
    add_llvm(env)
    started = perf_counter()
    with tempfile.TemporaryDirectory() as temp:
        job = {key: getattr(args, key) for key in ("caption", "lyrics", "seconds", "seed")}
        Path(temp, "job.json").write_text(json.dumps(job), encoding="utf-8")

        def stage(module, *arguments):
            start = perf_counter()
            print(f"Starting {module}...", flush=True)
            command = [sys.executable, "-m", "snapdragon." + module, *arguments]
            with tempfile.TemporaryFile() as log:
                result = subprocess.run(command, cwd=temp, env=env, stderr=log, check=False)
                if result.returncode:
                    log.seek(0)
                    sys.stderr.buffer.write(log.read())
                    raise SystemExit(f"{module} failed with exit code {result.returncode}")
            print(f"{module} wall time: {perf_counter() - start:.2f} s", flush=True)

        stage("gen_lm_tokens")
        if not args.lm_only:
            stage("encode_text")
            stage("hybrid_full", str(args.evals), str(args.seed), str(args.out.resolve()))
    print(f"Total: {perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
