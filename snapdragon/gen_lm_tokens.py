import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "repo"))
os.environ["ACEMUSIC_CPP_DIR"] = str(ROOT / "repo" / "src" / "cpp" / "build-arm64-clang")
import glob as _glob

_llvm_bins = _glob.glob(str(Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages" / "MartinStorsjo.LLVM-MinGW.UCRT*" / "llvm-mingw-*-aarch64" / "bin"))
if _llvm_bins:
    os.environ["PATH"] = _llvm_bins[0] + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("ACEMUSIC_CPU_THREADS", "8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np  # noqa: E402
from acemusic.backend.cpp.lm import AceMusicFlashLoopLM  # noqa: E402
from acemusic.lm.stages import Cancel  # noqa: E402

GGUF = str(ROOT / "models-arm64" / "gguf" / "lm-Q4_K_M.gguf")
CKPT = str(ROOT / "models-arm64" / "lm")
DURATION = float(os.environ.get("DEMO_DURATION", "30"))

t0 = time.perf_counter()
lm = AceMusicFlashLoopLM(GGUF, drafter=None, draft_text=0, draft_music=0, checkpoint=CKPT)
print(f"loaded in {time.perf_counter()-t0:.1f}s", flush=True)

stage_times = []


captured = {"tokens": [], "condition": None}


def emit(event, **fields):
    if event == "metadata":
        captured["condition"] = fields.get("condition")
    if event == "delta" and fields.get("music_tokens"):
        captured["tokens"].extend(fields["music_tokens"])
    if event == "stage_end":
        stage_times.append((fields.get("stage"), fields.get("tokens"), fields.get("seconds")))
        print(f"[gen] stage_end {fields.get('stage')}: {fields.get('tokens')} tok decode {fields.get('seconds'):.1f}s", flush=True)


def find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


cancel = Cancel(ROOT / "gen_lm_cancel.flag", touch=True)
cancel.path.unlink(missing_ok=True)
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
        "duration": DURATION,
    }
}

t1 = time.perf_counter()
result = lm.run_stages(job, cancel, emit)
gen_s = time.perf_counter() - t1
tokens = captured["tokens"]
condition = captured["condition"]
print(f"gen wall {gen_s:.1f}s stages={stage_times}", flush=True)
print(f"tokens: {len(tokens) if tokens else 0} condition keys: {sorted(condition.keys()) if isinstance(condition, dict) else type(condition)}", flush=True)

np.save(ROOT / "dit30_music_tokens.npy", np.asarray(tokens, dtype=np.int32))
(ROOT / "dit30_condition.json").write_text(json.dumps(condition, ensure_ascii=False, indent=1))

sys.path.insert(0, str(ROOT / "repo"))
from acemusic.lm.conditions import Condition, format_condition  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

fields = {"caption", "lyrics", "duration_seconds", "bpm", "timesignature", "keyscale", "vocal_language", "caption_source"}
cond = Condition(**{k: v for k, v in condition.items() if k in fields})
prompt_text, lyric_text = format_condition(cond)
tok = AutoTokenizer.from_pretrained(str(ROOT / "models-arm64" / "lm"))
for name, text, limit in (("prompt", prompt_text, 512), ("lyric", lyric_text, 2048)):
    ids = tok.encode(text, add_special_tokens=False)[:limit]
    np.save(ROOT / f"dit30_{name}.npy", np.asarray(ids, np.int32))
    print(f"dit30_{name}.npy: {len(ids)} tokens", flush=True)
print(f"TOTAL gen+tokenize {time.perf_counter()-t0:.1f}s", flush=True)
