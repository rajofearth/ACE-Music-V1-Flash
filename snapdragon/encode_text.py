"""Prepare the fixed ONNX inputs while the text encoders still have the checkpoint mapped."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from acemusic.backend.pytorch.dit import AceMusicFlashDiT

from .shapes import FRAMES, LYRIC, PROMPT


@torch.inference_mode()
def main():
    tokens = torch.from_numpy(np.load("tokens.npy")).long()
    frames = len(tokens)
    if not 128 <= frames <= FRAMES:
        raise ValueError(f"Expected 128 to {FRAMES} music tokens, got {frames}")
    condition = json.loads(Path("condition.json").read_text(encoding="utf-8"))
    dit = AceMusicFlashDiT(Path(os.environ["ACE_MODELS"]) / "dit", "cpu")
    for embedding, tower in dit.encoders.values():
        embedding.float()
        tower.float()
    (prompt, lyric), _ = dit._conditions(condition)

    # The ONNX graph concatenates these two inputs immediately. Project each with its
    # own weights first, then use the combined space so a long lyric isn't silently cut.
    flow = dit.model
    text = torch.cat((flow.prompt_proj.float()(prompt.float()), flow.lyric_proj.float()(lyric.float())), dim=1)
    remaining = PROMPT + LYRIC - text.shape[1]
    if remaining < 0:
        raise ValueError(
            f"Encoded text needs {text.shape[1]} rows, max {PROMPT + LYRIC}. Shorten the caption or lyrics."
        )
    text = F.pad(text, (0, 0, 0, remaining))

    positions = torch.arange(FRAMES)
    silence = dit.silence.float().reshape(-1, 128)
    source = silence[positions % len(silence)]
    codes = tokens[positions.clamp_max(frames - 1)]
    embeddings = flow.embeddings.float()
    table = embeddings.time_embed
    marks = torch.where(positions % 5 == 0, (positions // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
    features = torch.cat(
        (
            flow.src_proj.float()(source),
            embeddings.mask_embed((positions < frames).long()),
            table(marks),
        ),
        dim=-1,
    )
    # The remaining quarter of proj_in depends on the noise at each solver step.
    projection = flow.proj_in.float()
    static = F.linear(features, projection.weight[:, flow.src_proj.out_features :, 0], projection.bias)
    static += embeddings.ace_music_token_proj(embeddings.ace_music_token_embed(codes))
    np.savez(
        "inputs.npz",
        source=source.numpy(),
        frames=frames,
        shift=dit.settings.get("shift", 1.0),
        audio_static_h=static.numpy(),
        prompt_h=text[:, :PROMPT].numpy(),
        lyric_h=text[:, PROMPT:].numpy(),
    )


if __name__ == "__main__":
    main()
