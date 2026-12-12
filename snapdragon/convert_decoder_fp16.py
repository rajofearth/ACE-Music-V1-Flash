import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load("decoder_spec_fp16.onnx") if False else onnx.load("decoder_spec.onnx")

keep_fp32 = set()
for node in m.graph.node:
    if node.op_type == "Resize":
        keep_fp32.update(node.input[1:])
print(f"keeping fp32 (Resize inputs): {sorted(keep_fp32)}")

converted = 0
for init in m.graph.initializer:
    t = numpy_helper.to_array(init)
    if t.dtype == np.float32 and init.name not in keep_fp32:
        init.CopyFrom(numpy_helper.from_array(t.astype(np.float16), init.name))
        converted += 1
for vi in list(m.graph.input) + list(m.graph.output):
    if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
        vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
del m.graph.value_info[:]
print(f"converted {converted} initializers to fp16")
onnx.save(m, "decoder_spec_fp16.onnx")
print("saved decoder_spec_fp16.onnx")
