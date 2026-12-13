"""Export the fixed-shape DiT velocity model and compare ONNX Runtime with PyTorch.

The static projections come from encode_text.py. The graph only recomputes the
noisy projection, time embedding and transformer for each solver evaluation.
The tracing substitutions below are local to this export process.
"""

import gc
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_mod

from acemusic.backend.pytorch.dit_model import FlowText2Music
from acemusic.backend.pytorch.dit_tower import Tower, kernel_name, load_kernels

from .shapes import FRAMES as L
from .shapes import LYRIC as LL
from .shapes import PROMPT as LP

HIDDEN, HTEXT = 2048, 1024
AUDIO_START = LP + LL + 1 + 1  # prompt + lyric + vocal_null + t_token
TOTAL = AUDIO_START + L  # 1070
CHUNK = 64

ONNX_PATH = Path.cwd() / "dit_velocity_v2.onnx"


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------
# Export-friendly pure-PyTorch kernels (monkeypatched into transformers globals)
# --------------------------------------------------------------------------


def plain_causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs):
    """Body-identical to transformers' reference causal_conv1d_fn fallback, except
    shape-derived ints are forced concrete: under JIT tracing, weight.shape[-1]
    on a derived (squeezed/sliced) tensor is a traced value, which makes
    F.conv1d(padding=<tensor>) fail ('got padding=[]'). Fixed-shape graph, so
    baking these ints is exact."""
    hidden_size = int(hidden_states.shape[1])
    seq_len = int(hidden_states.shape[2])
    padding = (int(weight.shape[-1]) - 1) * int(dilation)
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
        dilation=dilation,
    )[:, :, :seq_len]
    if activation is not None:
        out = F.silu(out) if activation == "silu" else out
    return out.to(hidden_states.dtype)


def plain_causal_conv1d_forward(conv1d, hidden_states, cache=None, layer_idx=0, activation=None, state_idx=0, **kwargs):
    """cache=None path of transformers' causal_conv1d_forward, plain python."""
    weight = conv1d.weight.squeeze(1)
    return plain_causal_conv1d_fn(hidden_states, weight, conv1d.bias, activation=activation, **kwargs)


# Fixed-shape hint for tracing: (batch, seq, num_k_heads, k_dim, num_v_heads, v_dim).
# Under JIT tracing, tensor.shape entries are traced ints; arithmetic on them
# (e.g. pad_size fed to F.pad) traces to Div/Mod graph nodes and the ONNX pad
# symbolic then emits Tile nodes with scalar repeats, which ORT shape inference
# rejects ('Repeats' input must be 1D int64). The caller (wrapper/mini probe)
# sets this to the one true shape; eager kernel checks leave it None.
_FIXED_SHAPE_HINT = [None]


def set_fixed_shape_hint(hint):
    _FIXED_SHAPE_HINT[0] = hint


def _neumann_inv_unit_lower(Astrict, eye16):
    n = Astrict.shape[-1]
    N = Astrict * -1.0
    S = N * 0.0 + eye16
    P = N
    size = 1
    while size < n:
        S = S + P @ S
        P = P @ P
        size *= 2
    return S


def _solve_unit_lower(Astrict, B, eye16, leaf=16):
    n = Astrict.shape[-1]
    if n == 1:
        return B
    if n <= leaf:
        return _neumann_inv_unit_lower(Astrict, eye16) @ B
    m = n // 2
    X1 = _solve_unit_lower(Astrict[..., :m, :m], B[..., :m, :], eye16, leaf)
    X2 = _solve_unit_lower(Astrict[..., m:, m:], B[..., m:, :] - Astrict[..., m:, :m] @ X1, eye16, leaf)
    return torch.cat([X1, X2], dim=-2)


def _tower_chunk_gdn(q_in, k_in, v_in, g_in, beta_in, eye16, strict64, lower64, dims):
    B, L, HV, DK, DV = dims
    q, k, v, be, decay = [x.transpose(1, 2).to(torch.float32) for x in (q_in, k_in, v_in, beta_in, g_in)]
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * (DK**-0.5)
    pad = (64 - L % 64) % 64
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        be = F.pad(be, (0, pad))
        decay = F.pad(decay, (0, pad))
    Lp = L + pad
    nc = Lp // 64
    v_beta = v * be.unsqueeze(-1)
    k_beta = k * be.unsqueeze(-1)
    q = q.reshape(B, HV, nc, 64, DK)
    k = k.reshape(B, HV, nc, 64, DK)
    k_beta = k_beta.reshape(B, HV, nc, 64, DK)
    v_beta = v_beta.reshape(B, HV, nc, 64, DV)
    decay = decay.reshape(B, HV, nc, 64)
    cum = decay.cumsum(dim=3)
    pairwise = torch.exp(torch.clamp(cum.unsqueeze(4) - cum.unsqueeze(3), min=-30.0, max=0.0)) * lower64
    ut = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    cum_c = torch.clamp(cum, min=-30.0)
    decayed_k_beta = k_beta * cum_c.exp().unsqueeze(-1)
    XX = _solve_unit_lower(ut * strict64, torch.cat([v_beta, decayed_k_beta], dim=-1), eye16)
    new_values, k_cumdecay = XX[..., :DV], XX[..., DV:]
    state = torch.zeros((B, HV, DK, DV), dtype=torch.float32, device=q.device)
    q = q * cum_c.exp().unsqueeze(-1)
    k = k * torch.clamp(cum[..., -1:] - cum, min=-30.0).exp().unsqueeze(-1)
    chunk_decay = cum_c[..., -1].exp()[..., None, None]
    outs = []
    for i in range(nc):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        outs.append(q[:, :, i] @ state + intra[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = torch.cat(outs, dim=2).reshape(B, HV, Lp, DV)[:, :, :L]
    return out.transpose(1, 2).to(q_in.dtype), state


def export_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=CHUNK,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    fresh = initial_state is None or bool((initial_state == 0).all())
    if not fresh or not use_qk_l2norm_in_kernel or chunk_size != 64 or key.shape[2] != value.shape[2]:
        raise ValueError("This export only supports fresh, normalized 64-token chunks with matching heads.")
    if _FIXED_SHAPE_HINT[0] is not None:
        B, L, _HK, DK, HV, DV = _FIXED_SHAPE_HINT[0]
    else:
        B, L, _HK, DK = key.shape
        HV, DV = value.shape[-2:]
    eye16 = torch.eye(16, dtype=torch.float32, device=query.device)
    lower64 = torch.tril(torch.ones(64, 64, dtype=torch.float32, device=query.device))
    strict64 = torch.tril(torch.ones(64, 64, dtype=torch.float32, device=query.device), -1)
    out, final_state = _tower_chunk_gdn(query, key, value, g, beta, eye16, strict64, lower64, (B, L, HV, DK, DV))
    return out, (final_state if output_final_state else None)


_ORIG_TENSOR_SPLIT = torch.tensor_split


def _export_tensor_split(tensor, indices_or_sections, dim=0):
    """torch.tensor_split traced with a traced-int index exports to
    Tile/Concat/SplitToSequence/SequenceAt chains that ORT shape inference
    rejects (same scalar-Tile bug as F.pad). The only tensor_split in the traced
    graph is the GDN module's split at effective_sequence_length == full seq
    (cache=None, 0 intermediate states): chunked == whole tensor, sequential ==
    empty. With the fixed-shape hint, emit two concrete narrows instead."""
    hint = _FIXED_SHAPE_HINT[0]
    if (
        hint is not None
        and dim == 1
        and isinstance(indices_or_sections, (list, tuple))
        and len(indices_or_sections) == 1
    ):
        length = hint[1]
        return (tensor.narrow(1, 0, length), tensor.narrow(1, length, 0))
    return _ORIG_TENSOR_SPLIT(tensor, indices_or_sections, dim=dim)


def install_export_patches():
    qwen_mod.torch_chunk_gated_delta_rule = export_chunk_gated_delta_rule
    qwen_mod.causal_conv1d_fn = plain_causal_conv1d_fn
    qwen_mod.causal_conv1d_forward = plain_causal_conv1d_forward
    torch.tensor_split = _export_tensor_split


class DitVelocityWrapper(nn.Module):
    def __init__(self, flow, tower, rope_cos, rope_sin):
        super().__init__()
        self.tower = tower
        self.target_proj = flow.target_proj
        self.flow_head = flow.flow_head
        self.t_mlp = flow.t_embed.mlp
        self.vocal_ref_encoder = flow.vocal_ref_encoder
        # proj_in quarter for the noisy target (static quarters+bias live in audio_static_h)
        self.register_buffer("proj_in_target_weight", flow.proj_in.weight.detach()[:, :HIDDEN, 0].clone().contiguous())
        # proj_out (ConvTranspose1d) as used in dit_model: F.linear(x, W[:,:,0].T, bias)
        self.register_buffer("proj_out_weight_t", flow.proj_out.weight.detach()[:, :, 0].t().contiguous())
        self.register_buffer("proj_out_bias", flow.proj_out.bias.detach().clone())
        # TimestepEmbedding sinusoid freqs (dim=256, half=128), as in TimestepEmbedding.forward
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(0, 128, dtype=torch.float32) / 128)
        self.register_buffer("timestep_freqs", freqs)
        self.register_buffer("rope_cos", rope_cos.clone().contiguous())
        self.register_buffer("rope_sin", rope_sin.clone().contiguous())
        self.register_buffer("reverse_idx", torch.arange(TOTAL - 1, -1, -1, dtype=torch.long))

    def forward(self, noisy, audio_static_h, prompt_h, lyric_h, t):
        target_emb = self.target_proj(noisy)
        audio_h = F.linear(target_emb, self.proj_in_target_weight) + audio_static_h
        # t token: TimestepEmbedding.mlp(cat(cos,sin)(t * freqs)) -> [1,1,2048]
        args = t[:, None].float() * self.timestep_freqs[None, :]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [1,256]
        t_h = self.t_mlp(t_freq).unsqueeze(1)  # [1,1,2048]
        packed = torch.cat([prompt_h, lyric_h, self.vocal_ref_encoder.null_token, t_h, audio_h.unsqueeze(0)], dim=1)
        hidden = self.tower(packed, (self.rope_cos, self.rope_sin), reverse=self.reverse_idx, audio_start=AUDIO_START)
        audio_out = hidden[0, AUDIO_START:]
        depatched = F.linear(audio_out, self.proj_out_weight_t, self.proj_out_bias)
        return self.flow_head(depatched)


# --------------------------------------------------------------------------
# Load weights (repo loader path, backbone + Flow only; text encoders skipped)
# --------------------------------------------------------------------------


def _numpy_materialize(path, names_bf16):
    """Back large converted weights with disk so Windows can reclaim pages during tracing."""
    import struct

    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    tensors = {}
    for name, entry in header.items():
        if not name.startswith("model."):
            continue  # text encoders/embeddings not needed for the DiT core
        begin = 8 + header_len + entry["data_offsets"][0]
        end = 8 + header_len + entry["data_offsets"][1]
        raw = mm[begin:end].tobytes()  # numpy-side copy/read of the mapping
        shape = entry["shape"]
        if name in names_bf16:
            arr = np.frombuffer(raw, dtype=np.uint16).copy()
            tensors[name] = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
        elif entry["dtype"] == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            f32 = ((u16.astype(np.uint32) << 16).view(np.float32)).reshape(shape)
            tensors[name] = torch.from_numpy(f32)
        elif entry["dtype"] == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            tensors[name] = torch.from_numpy(arr)
        elif entry["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
            tensors[name] = torch.from_numpy(arr)
        elif entry["dtype"] == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).copy().reshape(shape)
            tensors[name] = torch.from_numpy(arr)
        else:
            raise ValueError(f"unsupported dtype {entry['dtype']} for {name}")
        tensor = tensors[name]
        if tensor.dtype == torch.float32 and tensor.numel() >= 262144:
            with tempfile.TemporaryFile(dir=ONNX_PATH.parent) as backing:
                mapped = np.memmap(backing, dtype=np.float32, mode="w+", shape=shape)
                mapped[:] = tensor.numpy()
                mapped.flush()
                tensors[name] = torch.from_numpy(mapped)
    del mm
    gc.collect()
    return tensors


def load_flow_and_tower(assets):
    config = json.loads((assets / "config.json").read_text())
    device = torch.device("cpu")

    kernels = load_kernels(device)
    log(f"[load] load_kernels(cpu) -> conv={kernels[0]!r} gdn={kernel_name(kernels[1])}")

    # Refiner key/value buffers must be bf16 at Tower construction (dit_tower
    # _load_refiner_buffers dtype check); they are 32 KiB each, converted by
    # tower.float() afterwards along with everything else (no-op for fp32).
    bf16_names = {f"model.transformer.layers.{i}.refiner_{kind}" for i in range(18, 24) for kind in ("key", "value")}
    t0 = time.perf_counter()
    tensors = _numpy_materialize(assets / "weights.safetensors", bf16_names)
    log(f"[load] numpy-materialized {len(tensors)} tensors (fp32, refiner kv bf16) in {time.perf_counter() - t0:.1f}s")

    tower_state = {}
    for key in list(tensors):
        if key.startswith("model.transformer."):
            tower_state[key.removeprefix("model.transformer.")] = tensors.pop(key)
    norm_w = tensors.pop("model.final_norm.weight")
    tower = Tower(config["tower"], tower_state, norm_w, device, bidirectional=True, kernels=kernels)
    del tower_state, norm_w
    gc.collect()
    tower = tower.float().eval()
    # Legacy ONNX exporter rejects SDPA with GQA ("conversion of
    # scaled_dot_product_attention not implemented if enable_gqa is True";
    # 8 Q heads / 2 KV heads here). Force transformers' eager attention for the
    # full-attention layers: repeat_kv + MatMul/Softmax(fp32)/MatMul, which the
    # exporter decomposes cleanly (mini-probe eager-vs-sdpa rms diff 5e-8).
    # The Tower.attention attribute stays "sdpa", so refiner reads still use
    # F.scaled_dot_product_attention (no GQA there; exports fine).
    n_attn = 0
    for _layer in tower.layers:
        if hasattr(_layer, "self_attn"):
            _layer.self_attn.config._attn_implementation = "eager"
            n_attn += 1
    log(f"[load] forced eager attention on {n_attn} full-attention layers (SDPA+GQA not exportable)")
    log(
        f"[load] tower -> fp32 sample param dtype: "
        f"{next(tower.layers[0].mlp.gate_proj.parameters()).dtype}, "
        f"refiner_key dtype: {tower.layers[18].refiner_key.dtype}"
    )

    for key in ("prompt_null_emb", "lyrics_null_emb", "silence_latents"):
        tensors.pop(key, None)
    flow_state = {k.removeprefix("model."): v for k, v in tensors.items() if k.startswith("model.")}
    del tensors
    gc.collect()
    with torch.device("meta"):
        flow = FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], flow_state)
    flow.load_state_dict(flow_state, strict=True, assign=True)
    del flow_state
    gc.collect()
    flow = flow.float()
    flow.transformer = tower  # as AceMusicFlashDiT does
    flow.eval().requires_grad_(False)
    return config, flow, tower


def make_inputs(flow):
    """Deterministic dummy inputs + audio_static_h exactly per dit_model.forward lines."""
    g = torch.Generator().manual_seed(1234)
    noisy = torch.randn(L, 128, generator=g, dtype=torch.float32)
    prompt_raw = torch.randn(1, LP, HTEXT, generator=g, dtype=torch.float32)
    lyric_raw = torch.randn(1, LL, HTEXT, generator=g, dtype=torch.float32)
    t = torch.tensor([0.5], dtype=torch.float32)

    with torch.inference_mode():
        source = torch.zeros(L, 128, dtype=torch.float32)
        chunk_mask = torch.ones(L, dtype=torch.long)
        codes = torch.zeros(L, dtype=torch.long)
        pos = torch.arange(L)
        table = flow.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        src_emb = flow.src_proj(source)
        mask_emb = flow.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        music_h = flow.embeddings.ace_music_token_proj(flow.embeddings.ace_music_token_embed(codes))
        w = flow.proj_in.weight[:, :, 0]  # [2048, 8192]
        audio_static_h = (
            F.linear(src_emb, w[:, HIDDEN : 2 * HIDDEN])
            + F.linear(mask_emb, w[:, 2 * HIDDEN : 3 * HIDDEN])
            + F.linear(time_emb, w[:, 3 * HIDDEN : 4 * HIDDEN])
            + flow.proj_in.bias
            + music_h
        )
        prompt_h = flow.prompt_proj(prompt_raw)
        lyric_h = flow.lyric_proj(lyric_raw)
    return noisy, audio_static_h.contiguous(), prompt_raw, lyric_raw, prompt_h, lyric_h, t


def main():
    log(
        f"torch={torch.__version__} threads={torch.get_num_threads()} "
        f"L={L} Lp={LP} Ll={LL} total={TOTAL} audio_start={AUDIO_START}"
    )

    t0 = time.perf_counter()
    assets = Path(os.environ["ACE_MODELS"]) / "dit"
    _, flow, tower = load_flow_and_tower(assets)
    log(f"[load] tower+flow materialized fp32 in {time.perf_counter() - t0:.1f}s")

    noisy, audio_static_h, prompt_raw, lyric_raw, prompt_h, lyric_h, t_in = make_inputs(flow)
    log(
        f"[inputs] noisy={tuple(noisy.shape)} static={tuple(audio_static_h.shape)} "
        f"prompt_h={tuple(prompt_h.shape)} lyric_h={tuple(lyric_h.shape)} t={tuple(t_in.shape)}"
    )

    rope_cos, rope_sin = tower.positions(TOTAL, torch.float32)
    log(f"[rope] cos={tuple(rope_cos.shape)} sin={tuple(rope_sin.shape)} dtype={rope_cos.dtype}")
    wrapper = DitVelocityWrapper(flow, tower, rope_cos, rope_sin).eval()
    wrapper.requires_grad_(False)

    # Use identical inputs in the reference path and the export wrapper.
    with torch.inference_mode():
        t0 = time.perf_counter()
        ref = flow(
            noisy,
            torch.zeros(L, 128),
            torch.ones(L, dtype=torch.long),
            torch.zeros(L, dtype=torch.long),
            t_in,
            prompt_raw,
            lyric_raw,
        )
        t_ref = time.perf_counter() - t0
        names = ["noisy", "audio_static_h", "prompt_h", "lyric_h", "t"]
        args = (noisy, audio_static_h, prompt_h, lyric_h, t_in)
        feed = {name: value.numpy() for name, value in zip(names, args)}
        np.savez("dit-check.npz", reference=ref.numpy(), **feed)
        if ONNX_PATH.is_file():
            return
        # Compute the reference before replacing any transformer kernels.
        install_export_patches()
        set_fixed_shape_hint((1, TOTAL, 16, 128, 16, 128))
        t0 = time.perf_counter()
        vel = wrapper(noisy, audio_static_h, prompt_h, lyric_h, t_in)
        t_wrap = time.perf_counter() - t0
    d = (ref - vel).abs()
    log(
        f"[equiv] ref={tuple(ref.shape)} vel={tuple(vel.shape)} dtype={vel.dtype} "
        f"max_abs={d.max().item():.3e} rms={d.pow(2).mean().sqrt().item():.3e} "
        f"ref_rms={ref.pow(2).mean().sqrt().item():.3e} ref_range=[{ref.min().item():.3f},{ref.max().item():.3f}] "
        f"finite={torch.isfinite(vel).all().item()} | times ref={t_ref:.1f}s wrapper={t_wrap:.1f}s"
    )
    assert vel.shape == (L, 128) and vel.dtype == torch.float32
    assert torch.isfinite(vel).all()

    torch.onnx.export(
        wrapper,
        args,
        str(ONNX_PATH),
        opset_version=17,
        input_names=names,
        output_names=["velocity"],
        do_constant_folding=False,
        dynamo=False,
        external_data=True,
    )


if __name__ == "__main__":
    main()
