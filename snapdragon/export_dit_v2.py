"""Hands-dirty spike: export ACE-Music DiT denoiser core to fixed-shape ONNX.

Wrapper (opset 17, no dynamic axes, fp32 boundary):
    forward(noisy [768,128], audio_static_h [768,2048],
            prompt_h [1,128,2048], lyric_h [1,68,2048], t [1]) -> velocity [768,128]

- prompt_h/lyric_h are *post* prompt_proj/lyric_proj hidden states (2048), i.e. the
  tensors dit_model.FlowText2Music.pack_* receives. Shapes 128/68 per task spec.
- audio_static_h precomputes, exactly as dit_model.forward does with dummy
  source=zeros, chunk_mask=ones, music_codes=zeros:
      proj_in contributions of [src_emb, mask_emb, site_time_emb] (quarters 2..4 of
      proj_in.weight) + proj_in.bias
      + ace_music_token_proj(ace_music_token_embed(codes=0))
  The wrapper adds the remaining quarter: F.linear(target_proj(noisy), proj_in_w[:, :2048]).
  (Scalar diffusion t does NOT enter audio_static_h; it only makes the t_token.
   Site-time marks are position-derived, hence static.)
- Packing is specialized for batch=1 static shapes: plain torch.cat / slice.
  Rope cos/sin, timestep sinusoid freqs and the Tower reverse index are precomputed
  buffers (no .item()/boolean-index pack logic in the graph).
- Weights are materialized to fp32 CPU from the numpy memmap (same header parsing
  as the repo's map_tensors in dit.py, but values are read with NumPy and converted
  there). Reason: torch CPU ops on map_tensors' memmap-backed tensors are unsafe
  here - Module.float() over the tower died with a Windows access violation
  (faulthandler: torch/nn/modules/module.py _apply/float), while a single
  >4 GiB-offset tensor converted fine standalone; the failure correlates with
  cumulative commit pressure (concurrent export_decoder_onnx.py process).
  Numpy-materializing avoids torch ever dereferencing >4 GiB-offset memmap
  tensors, and Tower/Flow then receive anonymous fp32 tensors (refiner
  key/value buffers stay bf16 only to pass Tower's dtype check; .float()
  converts those tiny buffers after construction, everything else is a no-op).
- Transformers Qwen3.5 dispatch is monkeypatched (this script only, repo untouched):
  torch_chunk_gated_delta_rule -> export_chunk_gated_delta_rule (pure torch, no
  aten::linalg_solve_triangular which the legacy exporter rejects at opset 17;
  direct forward substitution on the RHS (no explicit inverse - Neumann doubling
  of the inverse overflows on real ut entries, see probe_chunk.py), chunk scan built
  with list+cat instead of in-place index_put), causal_conv1d_fn/_forward ->
  plain F.conv1d fallbacks (identical bodies to the transformers reference impls).
  CPU device in dit_tower.load_kernels already selects (None, torch fallback);
  on transformers 5.27.1 the GDN layers dispatch via module globals in
  modeling_qwen3_5, so patching those globals is the effective switch
  (verified in probe_patch.py: patched chunk fn was called by the layer).

Run from scratch root:  PYTHONPATH=repo ACEMUSIC_COMPILE=0 venv-arm64/Scripts/python.exe export_dit_spike.py
Outputs: dit_velocity_spike.onnx, dit_spike_inputs.npz (inputs + torch reference velocity).
"""
import os

os.environ.setdefault("ACEMUSIC_COMPILE", "0")

import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "repo"))

from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_mod  # noqa: E402

from acemusic.backend.pytorch.dit_model import FlowText2Music  # noqa: E402
from acemusic.backend.pytorch.dit_tower import Tower, kernel_name, load_kernels  # noqa: E402

L, LP, LL = 876, 167, 25
HIDDEN, HTEXT = 2048, 1024
AUDIO_START = LP + LL + 1 + 1  # prompt + lyric + vocal_null + t_token
TOTAL = AUDIO_START + L  # 1070
CHUNK = 64

ONNX_PATH = ROOT / "dit_velocity_v2.onnx"
NPZ_PATH = ROOT / "dit_v2_inputs.npz"


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------
# Export-friendly pure-PyTorch kernels (monkeypatched into transformers globals)
# --------------------------------------------------------------------------

def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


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


def plain_causal_conv1d_forward(conv1d, hidden_states, cache=None, layer_idx=0, activation=None,
                                state_idx=0, **kwargs):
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


def _subst_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=CHUNK,
                                  initial_state=None, output_final_state=False,
                                  use_qk_l2norm_in_kernel=False, **kwargs):
    """Mathematically identical to transformers torch_chunk_gated_delta_rule, but:
    - UT triangular solve replaced by direct forward substitution on the RHS
      (functional cat-update rows - no in-place indexing, no explicit inverse
      (Neumann doubling overflows on real data), no
      aten::linalg_solve_triangular).
    - Sequential chunk scan collects outputs in a list and cats them
      (no zeros_like + in-place slice assignment).
    Signature/behaviour otherwise copied from the reference implementation.
    """
    initial_dtype = query.dtype
    # Force concrete ints: traced shape values otherwise leak into the graph as
    # Shape/Gather chains and dynamic Tile repeats (ORT shape-inference rejects
    # those). This graph is fixed-shape by construction.
    if _FIXED_SHAPE_HINT[0] is not None:
        (batch_size, sequence_length, num_k_heads, k_head_dim,
         num_v_heads, v_head_dim) = _FIXED_SHAPE_HINT[0]
    else:
        batch_size = int(key.shape[0])
        sequence_length = int(key.shape[1])
        num_k_heads = int(key.shape[2])
        k_head_dim = int(key.shape[3])
        num_v_heads = int(value.shape[2])
        v_head_dim = int(value.shape[3])

    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    decay = g
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query * (k_head_dim ** -0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query = query.reshape(batch_size, num_k_heads, -1, chunk_size, k_head_dim)
    key = key.reshape(batch_size, num_k_heads, -1, chunk_size, k_head_dim)
    k_beta = k_beta.reshape(batch_size, num_k_heads, -1, chunk_size, k_head_dim)
    v_beta = v_beta.reshape(batch_size, num_v_heads, -1, chunk_size, v_head_dim)
    decay = decay.reshape(batch_size, num_v_heads, -1, chunk_size)

    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool,
                                     device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    # Solve (I + tril(ut,-1)) X = B by direct forward substitution on the RHS
    # (both RHS stacked when head dims match), NOT via an explicit inverse.
    # Measured on a captured real layer-0 call (probe_chunk.py): Neumann
    # doubling of the inverse explodes (intermediates to 2.8e11, chunk output
    # NaN) because ut entries reach ~0.9 over long ranges, while direct
    # substitution matches solve_triangular to max_abs 1.1e-6.
    strict_lower = ut_system.tril(-1)

    def subst_solve(rhs):
        # Functional cat-update rows. (An in-place index_put_ variant was also
        # tried: it exports correctly but the ScatterND decomposition bloats
        # the graph 2103 -> 7792 nodes per GDN layer in the mini-probe, so the
        # cat-update form is kept despite retaining traced intermediates.)
        sol = torch.zeros_like(rhs)
        for i in range(chunk_size):
            if i == 0:
                row = rhs[..., 0:1, :]
            else:
                row = rhs[..., i:i + 1, :] - strict_lower[..., i:i + 1, :i] @ sol[..., :i, :]
            sol = torch.cat([sol[..., :i, :], row, sol[..., i + 1:, :]], dim=-2)
        return sol

    if k_head_dim == v_head_dim:
        stacked = subst_solve(torch.cat([v_beta, decayed_k_beta], dim=-1))
        new_values = stacked[..., :v_head_dim]
        k_cumdecay = stacked[..., v_head_dim:]
    else:
        new_values = subst_solve(v_beta)
        k_cumdecay = subst_solve(decayed_k_beta)

    if initial_state is None:
        state = torch.zeros((batch_size, num_v_heads, k_head_dim, v_head_dim),
                            dtype=new_values.dtype, device=new_values.device)
    else:
        state = initial_state.to(new_values.dtype)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]        # [B,H,Cnum,1,1]

    outputs = []
    for ci in range(num_chunks):
        v_new = new_values[:, :, ci] - k_cumdecay[:, :, ci] @ state
        inter_chunk_attn = query[:, :, ci] @ state
        outputs.append(inter_chunk_attn + intra_chunk_attn[:, :, ci] @ v_new)
        state = state * chunk_decay[:, :, ci] + key[:, :, ci].transpose(-1, -2) @ v_new

    core_attn_out = outputs[0] if num_chunks == 1 else torch.cat(outputs, dim=2)
    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, (state if output_final_state else None)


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
    X2 = _solve_unit_lower(Astrict[..., m:, m:],
                           B[..., m:, :] - Astrict[..., m:, :m] @ X1, eye16, leaf)
    return torch.cat([X1, X2], dim=-2)


def _tower_chunk_gdn(q_in, k_in, v_in, g_in, beta_in, eye16, strict64, lower64, dims):
    B, L, HV, DK, DV = dims
    q, k, v, be, decay = [x.transpose(1, 2).to(torch.float32) for x in (q_in, k_in, v_in, beta_in, g_in)]
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * (DK ** -0.5)
    pad = (64 - L % 64) % 64
    if pad:
        q = F.pad(q, (0, 0, 0, pad)); k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
        be = F.pad(be, (0, pad)); decay = F.pad(decay, (0, pad))
    Lp = L + pad
    nc = Lp // 64
    v_beta = v * be.unsqueeze(-1)
    k_beta = k * be.unsqueeze(-1)
    q = q.reshape(B, HV, nc, 64, DK); k = k.reshape(B, HV, nc, 64, DK)
    k_beta = k_beta.reshape(B, HV, nc, 64, DK); v_beta = v_beta.reshape(B, HV, nc, 64, DV)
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


def export_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=CHUNK,
                                  initial_state=None, output_final_state=False,
                                  use_qk_l2norm_in_kernel=False, **kwargs):
    fresh = initial_state is None or bool((initial_state == 0).all())
    if (not fresh or not use_qk_l2norm_in_kernel
            or chunk_size != 64 or key.shape[2] != value.shape[2]):
        return _subst_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=chunk_size,
                                             initial_state=initial_state,
                                             output_final_state=output_final_state,
                                             use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
    if _FIXED_SHAPE_HINT[0] is not None:
        B, L, HK, DK, HV, DV = _FIXED_SHAPE_HINT[0]
    else:
        B, L, HK, DK = key.shape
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
    if (hint is not None and dim == 1
            and isinstance(indices_or_sections, (list, tuple))
            and len(indices_or_sections) == 1):
        length = hint[1]
        return (tensor.narrow(1, 0, length), tensor.narrow(1, length, 0))
    return _ORIG_TENSOR_SPLIT(tensor, indices_or_sections, dim=dim)


def install_export_patches():
    orig_chunk = qwen_mod.torch_chunk_gated_delta_rule
    orig_conv = qwen_mod.causal_conv1d_fn
    orig_conv_fwd = qwen_mod.causal_conv1d_forward
    qwen_mod.torch_chunk_gated_delta_rule = export_chunk_gated_delta_rule
    qwen_mod.causal_conv1d_fn = plain_causal_conv1d_fn
    qwen_mod.causal_conv1d_forward = plain_causal_conv1d_forward
    torch.tensor_split = _export_tensor_split
    return orig_chunk, orig_conv, orig_conv_fwd


def verify_kernel_rewrites(orig_chunk, orig_conv):
    """Compare rewrites vs transformers reference impls on small random tensors (pre-patch)."""
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 200, 4, 32, generator=g)
    k = torch.randn(1, 200, 4, 32, generator=g)
    v = torch.randn(1, 200, 4, 32, generator=g)
    gg = -torch.rand(1, 200, 4, generator=g) * 0.2
    beta = torch.rand(1, 200, 4, generator=g)
    with torch.inference_mode():
        ref, _ = orig_chunk(q, k, v, g=gg, beta=beta, use_qk_l2norm_in_kernel=True)
        new, _ = export_chunk_gated_delta_rule(q, k, v, g=gg, beta=beta,
                                               use_qk_l2norm_in_kernel=True)
        d = (ref - new).abs()
        log(f"[kernel-check] chunk_gdn rewrite vs reference: max_abs={d.max().item():.3e} "
            f"rms={d.pow(2).mean().sqrt().item():.3e} ref_rms={ref.pow(2).mean().sqrt().item():.3e}")
        # causal conv: depthwise weight [channels, kernel], hidden [1, C, T]
        hh = torch.randn(1, 48, 200, generator=g)
        ww = torch.randn(48, 4, generator=g) * 0.2
        bb = torch.randn(48, generator=g) * 0.1
        cr = orig_conv(hh, ww, bb, activation="silu")
        cn = plain_causal_conv1d_fn(hh, ww, bb, activation="silu")
        dc = (cr - cn).abs()
        log(f"[kernel-check] causal_conv1d plain vs reference: max_abs={dc.max().item():.3e} "
            f"rms={dc.pow(2).mean().sqrt().item():.3e}")


# --------------------------------------------------------------------------
# Wrapper
# --------------------------------------------------------------------------

class DitVelocityWrapper(nn.Module):
    def __init__(self, flow, tower, rope_cos, rope_sin):
        super().__init__()
        self.tower = tower
        self.target_proj = flow.target_proj
        self.flow_head = flow.flow_head
        self.t_mlp = flow.t_embed.mlp
        self.vocal_ref_encoder = flow.vocal_ref_encoder
        # proj_in quarter for the noisy target (static quarters+bias live in audio_static_h)
        self.register_buffer(
            "proj_in_target_weight",
            flow.proj_in.weight.detach()[:, :HIDDEN, 0].clone().contiguous())
        # proj_out (ConvTranspose1d) as used in dit_model: F.linear(x, W[:,:,0].T, bias)
        self.register_buffer(
            "proj_out_weight_t",
            flow.proj_out.weight.detach()[:, :, 0].t().contiguous())
        self.register_buffer("proj_out_bias", flow.proj_out.bias.detach().clone())
        # TimestepEmbedding sinusoid freqs (dim=256, half=128), as in TimestepEmbedding.forward
        freqs = torch.exp(-torch.log(torch.tensor(10000.0))
                          * torch.arange(0, 128, dtype=torch.float32) / 128)
        self.register_buffer("timestep_freqs", freqs)
        self.register_buffer("rope_cos", rope_cos.clone().contiguous())
        self.register_buffer("rope_sin", rope_sin.clone().contiguous())
        self.register_buffer("reverse_idx",
                             torch.arange(TOTAL - 1, -1, -1, dtype=torch.long))

    def forward(self, noisy, audio_static_h, prompt_h, lyric_h, t):
        target_emb = self.target_proj(noisy)                                # [768,2048]
        audio_h = F.linear(target_emb, self.proj_in_target_weight) + audio_static_h
        # t token: TimestepEmbedding.mlp(cat(cos,sin)(t * freqs)) -> [1,1,2048]
        args = t[:, None].float() * self.timestep_freqs[None, :]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)      # [1,256]
        t_h = self.t_mlp(t_freq).unsqueeze(1)                               # [1,1,2048]
        packed = torch.cat([prompt_h, lyric_h, self.vocal_ref_encoder.null_token,
                            t_h, audio_h.unsqueeze(0)], dim=1)              # [1,966,2048]
        hidden = self.tower(packed, (self.rope_cos, self.rope_sin),
                            reverse=self.reverse_idx, audio_start=AUDIO_START)
        audio_out = hidden[0, AUDIO_START:]                                 # [768,2048]
        depatched = F.linear(audio_out, self.proj_out_weight_t, self.proj_out_bias)
        return self.flow_head(depatched)                                    # [768,128]


# --------------------------------------------------------------------------
# Load weights (repo loader path, backbone + Flow only; text encoders skipped)
# --------------------------------------------------------------------------

def _numpy_materialize(path, names_bf16):
    """Read safetensors entries via NumPy memmap (header parse identical to
    dit.map_tensors) and return anonymous-memory tensors: fp32 for everything
    except names in names_bf16, which stay bf16. Never touches torch CPU ops
    on memmap-backed tensors (see module docstring: access violation)."""
    import struct

    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    tensors = {}
    for name, entry in header.items():
        if not name.startswith("model."):
            continue  # text encoders/embeddings not needed for the DiT core spike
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
            tensors[name] = torch.from_numpy(np.array(f32, copy=True))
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
    del mm
    gc.collect()
    return tensors


def load_flow_and_tower(assets):
    config = json.loads((assets / "config.json").read_text())
    device = torch.device("cpu")

    kernels = load_kernels(device)
    log(f"[load] load_kernels(cpu) -> conv={kernels[0]!r} "
        f"gdn={kernel_name(kernels[1])}")

    # Refiner key/value buffers must be bf16 at Tower construction (dit_tower
    # _load_refiner_buffers dtype check); they are 32 KiB each, converted by
    # tower.float() afterwards along with everything else (no-op for fp32).
    bf16_names = {
        f"model.transformer.layers.{i}.refiner_{kind}"
        for i in range(18, 24) for kind in ("key", "value")
    }
    t0 = time.perf_counter()
    tensors = _numpy_materialize(assets / "weights.safetensors", bf16_names)
    log(f"[load] numpy-materialized {len(tensors)} tensors "
        f"(fp32, refiner kv bf16) in {time.perf_counter()-t0:.1f}s")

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
    log(f"[load] tower -> fp32 sample param dtype: "
        f"{next(tower.layers[0].mlp.gate_proj.parameters()).dtype}, "
        f"refiner_key dtype: {tower.layers[18].refiner_key.dtype}")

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
            F.linear(src_emb, w[:, HIDDEN:2 * HIDDEN])
            + F.linear(mask_emb, w[:, 2 * HIDDEN:3 * HIDDEN])
            + F.linear(time_emb, w[:, 3 * HIDDEN:4 * HIDDEN])
            + flow.proj_in.bias
            + music_h
        )
        prompt_h = flow.prompt_proj(prompt_raw)
        lyric_h = flow.lyric_proj(lyric_raw)
    return noisy, audio_static_h.contiguous(), prompt_raw, lyric_raw, prompt_h, lyric_h, t


def main():
    log(f"torch={torch.__version__} threads={torch.get_num_threads()} "
        f"L={L} Lp={LP} Ll={LL} total={TOTAL} audio_start={AUDIO_START}")
    t_all = time.perf_counter()

    # 1) validate kernel rewrites against reference impls, then patch transformers globals
    from transformers.models.qwen3_5 import modeling_qwen3_5 as _qm
    verify_kernel_rewrites(_qm.torch_chunk_gated_delta_rule, _qm.causal_conv1d_fn)
    install_export_patches()
    set_fixed_shape_hint((1, TOTAL, 16, 128, 16, 128))
    log("[patch] transformers globals patched: chunk_gdn=export rewrite, causal_conv=plain F.conv1d; "
        "chunk shape hint=(1,966,16,128,16,128)")

    # 2) load tower + flow in fp32
    t0 = time.perf_counter()
    assets = ROOT / "models-arm64" / "dit"
    _, flow, tower = load_flow_and_tower(assets)
    log(f"[load] tower+flow materialized fp32 in {time.perf_counter()-t0:.1f}s")

    noisy, audio_static_h, prompt_raw, lyric_raw, prompt_h, lyric_h, t_in = make_inputs(flow)
    log(f"[inputs] noisy={tuple(noisy.shape)} static={tuple(audio_static_h.shape)} "
        f"prompt_h={tuple(prompt_h.shape)} lyric_h={tuple(lyric_h.shape)} t={tuple(t_in.shape)}")

    rope_cos, rope_sin = tower.positions(TOTAL, torch.float32)
    log(f"[rope] cos={tuple(rope_cos.shape)} sin={tuple(rope_sin.shape)} dtype={rope_cos.dtype}")
    wrapper = DitVelocityWrapper(flow, tower, rope_cos, rope_sin).eval()
    wrapper.requires_grad_(False)

    # 3) equivalence: wrapper vs original FlowText2Music.forward (same dummy conditions)
    with torch.inference_mode():
        t0 = time.perf_counter()
        ref = flow(noisy, torch.zeros(L, 128), torch.ones(L, dtype=torch.long),
                   torch.zeros(L, dtype=torch.long), t_in, prompt_raw, lyric_raw)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        vel = wrapper(noisy, audio_static_h, prompt_h, lyric_h, t_in)
        t_wrap = time.perf_counter() - t0
    d = (ref - vel).abs()
    log(f"[equiv] ref={tuple(ref.shape)} vel={tuple(vel.shape)} dtype={vel.dtype} "
        f"max_abs={d.max().item():.3e} rms={d.pow(2).mean().sqrt().item():.3e} "
        f"ref_rms={ref.pow(2).mean().sqrt().item():.3e} ref_range=[{ref.min().item():.3f},{ref.max().item():.3f}] "
        f"finite={torch.isfinite(vel).all().item()} | times ref={t_ref:.1f}s wrapper={t_wrap:.1f}s")
    assert vel.shape == (L, 128) and vel.dtype == torch.float32
    assert torch.isfinite(vel).all()

    np.savez(NPZ_PATH, noisy=noisy.numpy(), audio_static_h=audio_static_h.numpy(),
             prompt_h=prompt_h.numpy(), lyric_h=lyric_h.numpy(), t=t_in.numpy(),
             velocity_torch=vel.numpy(), velocity_ref_flow=ref.numpy(),
             prompt_raw=prompt_raw.numpy(), lyric_raw=lyric_raw.numpy())
    log(f"[save] {NPZ_PATH.name} ({NPZ_PATH.stat().st_size/1e6:.1f} MB)")

    # 4) export ONNX opset 17, fixed shapes
    args = (noisy, audio_static_h, prompt_h, lyric_h, t_in)
    t0 = time.perf_counter()
    # external_data=True first: with a concurrent export process holding most of
    # the commit limit, embedding 5.5 GB of fp32 initializers in one protobuf
    # (another full copy in RAM) is the peak-commit risk; external data streams
    # initializers to the .data sidecar. ORT/QNN resolve it relative to the .onnx.
    try:
        torch.onnx.export(
            wrapper, args, str(ONNX_PATH), opset_version=17,
            input_names=["noisy", "audio_static_h", "prompt_h", "lyric_h", "t"],
            output_names=["velocity"], dynamic_axes=None,
            do_constant_folding=False, dynamo=False, external_data=True,
        )
        log(f"[export] external_data=True done in {time.perf_counter()-t0:.1f}s")
    except Exception as e:
        log(f"[export] external_data=True FAILED ({type(e).__name__}: {e}); retrying external_data=False")
        import traceback; traceback.print_exc()
        torch.onnx.export(
            wrapper, args, str(ONNX_PATH), opset_version=17,
            input_names=["noisy", "audio_static_h", "prompt_h", "lyric_h", "t"],
            output_names=["velocity"], dynamic_axes=None,
            do_constant_folding=False, dynamo=False, external_data=False,
        )
        log(f"[export] external_data=False done in {time.perf_counter()-t0:.1f}s")
    data_path = ROOT / (ONNX_PATH.name + ".data")
    log(f"[export] {ONNX_PATH.name}: {ONNX_PATH.stat().st_size} bytes "
        f"({ONNX_PATH.stat().st_size/1e6:.1f} MB); data sidecar: "
        f"{data_path.stat().st_size if data_path.exists() else 'none'} bytes")

    # free the ~5.5 GB fp32 torch model before onnx/ORT load
    vel_np = vel.numpy().copy()
    del wrapper, flow, tower, ref, vel, noisy, audio_static_h, prompt_h, lyric_h
    gc.collect()
    log(f"[mem] freed torch model; total elapsed {time.perf_counter()-t_all:.1f}s")

    # 5) graph stats
    try:
        import onnx
        t0 = time.perf_counter()
        m = onnx.load(str(ONNX_PATH), load_external_data=False)
        hist = Counter(n.op_type for n in m.graph.node)
        log(f"[onnx] ir={m.ir_version} opsets={[(o.domain, o.version) for o in m.opset_import]} "
            f"nodes={len(m.graph.node)} initializers={len(m.graph.initializer)} "
            f"graph_inputs={len(m.graph.input)} (load {time.perf_counter()-t0:.1f}s)")
        for vi in m.graph.input:
            dims = [d.dim_value if d.HasField('dim_value') else d.dim_param
                    for d in vi.type.tensor_type.shape.dim]
            log(f"[onnx] graph input {vi.name}: {dims} elem_type={vi.type.tensor_type.elem_type}")
        for vi in m.graph.output:
            dims = [d.dim_value if d.HasField('dim_value') else d.dim_param
                    for d in vi.type.tensor_type.shape.dim]
            log(f"[onnx] graph output {vi.name}: {dims} elem_type={vi.type.tensor_type.elem_type}")
        log(f"[onnx] op histogram: {dict(sorted(hist.items(), key=lambda kv: -kv[1]))}")
        del m
        gc.collect()
    except Exception as e:
        import traceback; traceback.print_exc()
        log(f"[onnx] stats FAILED: {type(e).__name__}: {e}")

    # 6) ORT CPU verification, same inputs
    data = np.load(NPZ_PATH)
    feed = {k: data[k] for k in ("noisy", "audio_static_h", "prompt_h", "lyric_h", "t")}
    feed = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in feed.items()}
    import onnxruntime as ort
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    log(f"[ort-cpu] session created in {time.perf_counter()-t0:.1f}s providers={sess.get_providers()}")
    log(f"[ort-cpu] inputs: {[(i.name, i.shape, i.type) for i in sess.get_inputs()]}")
    t0 = time.perf_counter()
    out = sess.run(None, feed)[0]
    t_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    out2 = sess.run(None, feed)[0]
    t_second = time.perf_counter() - t0
    d = np.abs(out.astype(np.float64) - vel_np.astype(np.float64))
    log(f"[ort-cpu] out shape={out.shape} dtype={out.dtype} first_run={t_first:.1f}s second_run={t_second:.1f}s "
        f"rerun_max={np.abs(out-out2).max():.3e}")
    log(f"[ort-cpu] vs torch wrapper: max_abs={d.max():.3e} rms={np.sqrt((d**2).mean()):.3e} "
        f"torch_rms={np.sqrt((vel_np.astype(np.float64)**2).mean()):.4f} finite={np.isfinite(out).all()}")
    np.save(ROOT / "dit_ort_cpu_velocity.npy", out)
    log(f"[done] total {time.perf_counter()-t_all:.1f}s")


if __name__ == "__main__":
    main()
