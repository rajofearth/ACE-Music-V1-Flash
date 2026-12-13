"""Export the decoder with fake tensors to avoid a full CPU convolution on a 16 GB PC."""

import os
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn

from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder, _FoldedSnake


class FunctionalSnake(nn.Module):
    """Out-of-place equivalent of repo _FoldedSnake.

    Original: y=x*alpha; sin(y,out=y); y=y*y*inverse_beta; y+=x
    Here:     x + sin(x*alpha)**2 * inverse_beta   (written as s*s to avoid Pow)
    Buffers alpha / inverse_beta are copied verbatim (already folded by the
    portable bundle), shape preserved.
    """

    def __init__(self, folded: _FoldedSnake):
        super().__init__()
        self.register_buffer("alpha", folded.alpha.detach().clone())
        self.register_buffer("inverse_beta", folded.inverse_beta.detach().clone())
        self.shape = folded.shape

    def forward(self, x):
        a = self.alpha.view(self.shape)
        ib = self.inverse_beta.view(self.shape)
        s = torch.sin(x * a)
        return x + s * s * ib


class DecoderWrapper(nn.Module):
    """forward(latent [1,128,128] fp32) -> (left, right) each [1,2,512,2048]."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec

    def forward(self, latent):
        left, right = self.spec(latent)
        return left, right


def main():
    torch.manual_seed(1234)
    g = torch.Generator().manual_seed(1234)
    latent = torch.randn(1, 128, 128, generator=g, dtype=torch.float32)

    t0 = time.perf_counter()
    dec = AceMusicFlashAudioDecoder(Path(os.environ["ACE_MODELS"]) / "decoder", device="cpu")
    model = dec.model
    print(
        f"loaded via AceMusicFlashAudioDecoder in {time.perf_counter() - t0:.1f}s; "
        f"device={dec.device} half={dec.half} chunk={dec.chunk}",
        flush=True,
    )

    model.eval()
    snakes = [(n, m) for n, m in list(model.named_modules()) if isinstance(m, _FoldedSnake)]
    print(f"_FoldedSnake modules to replace functionally: {len(snakes)}", flush=True)
    gen = torch.Generator().manual_seed(7)
    for name, mod in snakes:
        fn_mod = FunctionalSnake(mod)
        if len(mod.shape) == 3:  # (1,-1,1) 1-D snake
            x = torch.randn(1, mod.alpha.numel(), 5, generator=gen)
        else:  # (1,1,1,-1) 2-D snake
            x = torch.randn(1, 2, 3, mod.alpha.numel(), generator=gen)
        with torch.inference_mode():
            a = mod(x)
            b = fn_mod(x)
        assert torch.equal(a, b), f"functional snake mismatch at {name}: {(a - b).abs().max()}"
        print(f"  snake {name}: shape={mod.shape} bitwise-equal on {tuple(x.shape)}", flush=True)
        model.set_submodule(name, fn_mod)

    wrapper = DecoderWrapper(model).eval()

    # A real fp32 forward can allocate a 26 GB im2col buffer. Trace with fake tensors.
    out = Path("decoder_spec.onnx")
    torch.onnx.export(
        wrapper,
        (latent,),
        str(out),
        opset_version=17,
        input_names=["latent"],
        output_names=["left", "right"],
        dynamo=True,
        external_data=False,
    )
    graph = onnx.load(out)
    keep_fp32 = set()
    for node in graph.graph.node:
        if node.op_type == "Resize":
            keep_fp32.update(node.input[1:])
        if node.op_type == "Split":
            # The torch 18 -> 17 conversion leaves an opset 18 attribute behind.
            for attribute in list(node.attribute):
                if attribute.name == "num_outputs":
                    node.attribute.remove(attribute)
    for tensor in graph.graph.initializer:
        if tensor.data_type == onnx.TensorProto.FLOAT and tensor.name not in keep_fp32:
            array = numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))
    for value in [*graph.graph.input, *graph.graph.output]:
        value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
    del graph.graph.value_info[:]
    onnx.checker.check_model(graph)
    onnx.save(graph, "decoder_spec_fp16.onnx")
    out.unlink()


if __name__ == "__main__":
    main()
