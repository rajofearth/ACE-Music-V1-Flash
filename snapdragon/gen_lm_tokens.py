"""Generate the plan, text condition and music tokens using the C++ worker."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from acemusic.backend.cpp.lm import AceMusicFlashLoopLM
from acemusic.lm.stages import Cancel


def generate(models, output, caption, lyrics, seconds, seed):
    started = perf_counter()
    lm = AceMusicFlashLoopLM(
        str(models / "gguf/lm-Q4_K_M.gguf"),
        draft_text=0,
        draft_music=0,
        checkpoint=models / "lm",
    )
    tokens = []
    condition = None

    def emit(event, **fields):
        nonlocal condition
        if event == "metadata":
            condition = fields.get("condition")
        elif event == "delta":
            tokens.extend(fields.get("music_tokens", ()))
        elif event == "stage_end":
            print(f"{fields['stage']}: {fields['tokens']} tokens in {fields['seconds']:.2f} s", flush=True)

    options = {"caption": caption, "lyrics": lyrics, "duration": seconds, "seed": seed, "abc": False, "music": True}
    cancel = Cancel(output / "cancel", touch=True)
    cancel.path.unlink(missing_ok=True)
    try:
        lm.run_stages({"options": options}, cancel, emit)
    finally:
        lm.close()
    if not condition or not tokens:
        raise RuntimeError("The language model returned an empty condition or token sequence.")
    np.save(output / "tokens.npy", np.asarray(tokens, dtype=np.int32))
    (output / "condition.json").write_text(json.dumps(condition, ensure_ascii=False), encoding="utf-8")
    print(f"LM including load: {perf_counter() - started:.2f} s", flush=True)


if __name__ == "__main__":
    job = json.loads(Path("job.json").read_text(encoding="utf-8"))
    generate(Path(os.environ["ACE_MODELS"]), Path.cwd(), **job)
