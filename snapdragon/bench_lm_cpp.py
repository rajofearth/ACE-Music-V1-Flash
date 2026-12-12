import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "repo"))
os.environ["ACEMUSIC_CPP_DIR"] = str(ROOT / "repo" / "src" / "cpp" / "build-arm64-clang")
os.environ["PATH"] = (
    r"C:\Users\Yashraj\AppData\Local\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\llvm-mingw-20260602-ucrt-aarch64\bin;"
    + os.environ.get("PATH", "")
)
os.environ.setdefault("ACEMUSIC_CPU_THREADS", "8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from acemusic.backend.cpp.lm import AceMusicFlashLoopLM
from acemusic.lm.stages import Cancel, Paused

GGUF = str(ROOT / "models-arm64" / "gguf" / "lm-Q4_K_M.gguf")
CKPT = str(ROOT / "models-arm64" / "lm")
CANCEL = Cancel(ROOT / "bench_lm_cancel.flag", touch=True)
CANCEL.path.unlink(missing_ok=True)
TARGET_MUSIC = 300

t0 = time.time()
print(f"[bench] loading clang ggml LM (depth env={os.environ.get('ACEMUSIC_LOOP_DEPTH', 'default')}) ...", flush=True)
lm = AceMusicFlashLoopLM(GGUF, drafter=None, draft_text=0, draft_music=0, checkpoint=CKPT)
print(f"[bench] loaded in {time.time()-t0:.1f}s precision={lm.weight_precision}", flush=True)

stats = {"deltas": {}, "first": {}, "last": {}}

def emit(event, **fields):
    now = time.time()
    stage = fields.get("stage")
    if event == "delta":
        stats["deltas"][stage] = stats["deltas"].get(stage, 0) + 1
        stats["first"].setdefault(stage, now)
        stats["last"][stage] = now
        if stage == "music" and stats["deltas"][stage] >= TARGET_MUSIC:
            CANCEL.set()
    elif event == "stage_end":
        n = fields.get("tokens", 0)
        s = fields.get("seconds", 0)
        print(f"[bench] stage_end {stage}: {n} tokens decode {s:.1f}s -> {n/max(s,1e-9):.2f} tok/s", flush=True)

job = {
    "options": {
        "caption": (
            "Short instrumental phone ringtone, catchy repeating melodic hook that loops cleanly, "
            "bright marimba and synth pluck lead melody, punchy electronic drums, warm bouncy bass, "
            "cheerful energetic mood, clean modern production, no vocals"
        ),
        "lyrics": "[Hook - Bright synth pluck melody, punchy drums]\n\n[Hook - Catchy melody repeats]",
        "abc": False,
        "music": True,
        "seed": 42,
        "duration": 35,
    }
}

print("[bench] running plan -> music (aborting after %d music tokens) ..." % TARGET_MUSIC, flush=True)
try:
    lm.run_stages(job, CANCEL, emit)
    print("[bench] run_stages returned (completed without cancel)", flush=True)
except Paused:
    print("[bench] paused via cancel (expected)", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print("[bench] ERROR:", e, flush=True)
finally:
    print(f"=== total {time.time()-t0:.1f}s ===", flush=True)
    for stage, n in sorted(stats["deltas"].items()):
        span = stats["last"][stage] - stats["first"][stage]
        print(f"stage={stage}: {n} deltas span {span:.1f}s -> {n/max(span,1e-9):.2f} tok/s (incl. gaps)", flush=True)
    os._exit(0)
