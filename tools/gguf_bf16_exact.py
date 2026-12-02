#!/usr/bin/env python3
"""Copy a GGUF and store as BF16 the F32 MUL_MAT weights whose values are exact in BF16 (low 16 bits are zero).

Lossless: every value stays identical; decode only reads half the bytes for these tensors.
Aborts if a selected tensor is not exact in BF16.

Usage: GGUF_PY=llama.cpp/gguf-py python3 gguf_bf16_exact.py input.gguf output.gguf
Needs numpy and the gguf-py package of the patched llama.cpp tree (set GGUF_PY to its path).
"""
import os
import re
import sys

gguf_py = os.environ.get("GGUF_PY")
if gguf_py:
    sys.path.insert(0, gguf_py)
import numpy as np  # noqa: E402
import gguf  # noqa: E402

# Inkling 2: MoE router and loop-control projections, stored as F32 in the Unsloth GGUF.
PAT = re.compile(r'^blk\.\d+\.(ffn_gate_inp|loop_(q|k|v|ffn)_ctrl_(down|gain|forget))\.weight$')

if len(sys.argv) != 3:
    sys.exit(__doc__)
src, dst = sys.argv[1], sys.argv[2]
reader = gguf.GGUFReader(src, 'r')
arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)

# Key/value metadata: copied unchanged (same logic as gguf_new_metadata.py).
for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

conv = {}
for t in reader.tensors:
    if t.tensor_type == gguf.GGMLQuantizationType.F32 and PAT.match(t.name):
        u = np.asarray(t.data).view(np.uint32)
        if np.any(u & 0xFFFF):
            sys.exit(f"{t.name}: not exact in BF16, refusing to convert")
        b = (u >> 16).astype(np.uint16)
        conv[t.name] = b.view(np.uint8).reshape(*u.shape[:-1], u.shape[-1] * 2)
for t in reader.tensors:
    if t.name in conv:
        d = conv[t.name]
        writer.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, gguf.GGMLQuantizationType.BF16)
    else:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for t in reader.tensors:
    writer.write_tensor_data(conv.get(t.name, t.data), tensor_endianess=reader.endianess)
writer.close()
saved = sum(d.nbytes for d in conv.values())
print(f"converted {len(conv)} tensors to BF16: {saved/1e6:.1f} MB (was {2*saved/1e6:.1f} MB)")
