import sys
from pathlib import Path

import onnx
from onnx import TensorProto

src_model = Path(sys.argv[1] if len(sys.argv) > 1 else "dit_velocity_v2.onnx")
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "dit_v2_single")
out_dir.mkdir(exist_ok=True)
data_name = "weights.data"
data_path = out_dir / data_name

m = onnx.load(str(src_model), load_external_data=False)
src_dir = src_model.parent

offset = 0
count = 0
with open(data_path, "wb") as out:
    for init in m.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL:
            continue
        loc = None
        for e in init.external_data:
            if e.key == "location":
                loc = e.value
        if not loc:
            continue
        raw = (src_dir / loc).read_bytes()
        out.write(raw)
        # rewrite external_data entries: location / offset / length
        seen = {}
        for e in init.external_data:
            seen[e.key] = e
        for key, val in (("location", data_name), ("offset", str(offset)), ("length", str(len(raw)))):
            if key in seen:
                seen[key].value = val
            else:
                kv = init.external_data.add()
                kv.key = key
                kv.value = val
        offset += len(raw)
        count += 1

    for node in m.graph.node:
        if node.op_type != "Constant":
            continue
        for a in node.attribute:
            if a.type != onnx.AttributeProto.TENSOR or a.t.data_location != TensorProto.EXTERNAL:
                continue
            loc = None
            for e in a.t.external_data:
                if e.key == "location":
                    loc = e.value
            if not loc:
                continue
            raw = (src_dir / loc).read_bytes()
            out.write(raw)
            seen = {}
            for e in a.t.external_data:
                seen[e.key] = e
            for key, val in (("location", data_name), ("offset", str(offset)), ("length", str(len(raw)))):
                if key in seen:
                    seen[key].value = val
                else:
                    kv = a.t.external_data.add()
                    kv.key = key
                    kv.value = val
            offset += len(raw)
            count += 1

out_model = out_dir / src_model.name
onnx.save(m, str(out_model))
print(f"consolidated {count} tensors, {offset/1e6:.0f} MB -> {data_path}")
print(f"saved {out_model}")
