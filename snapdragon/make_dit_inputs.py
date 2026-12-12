import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "repo"))

from acemusic.lm.conditions import Condition, format_condition

d = np.load(ROOT / "runs-vulkan-fixed/06242b42c012481181c17cbd4a213a72/state.npz", allow_pickle=True)
meta = json.loads(str(d["metadata"]))
condition = meta["state"]["condition"]
print("condition:", {k: str(v)[:80] for k, v in condition.items()})

fields = {"caption", "lyrics", "duration_seconds", "bpm", "timesignature", "keyscale", "vocal_language", "caption_source"}
cond = Condition(**{k: v for k, v in condition.items() if k in fields})
prompt_text, lyric_text = format_condition(cond)
print("prompt_text head:", prompt_text[:160].replace("\n", " | "))
print("lyric_text head:", lyric_text[:160].replace("\n", " | "))

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(str(ROOT / "models-arm64" / "lm"))
for name, text, limit in (("prompt", prompt_text, 512), ("lyric", lyric_text, 2048)):
    ids = tok.encode(text, add_special_tokens=False)[:limit]
    out = ROOT / f"dit_repro_{name}.npy"
    np.save(out, np.asarray(ids, np.int32))
    print(f"saved {out.name}: {len(ids)} tokens, head={ids[:6]}")
print("total text tokens should be 192 (Vulkan run graph line)")
