#!/usr/bin/env python3
"""Check that a bf16x GGUF holds exactly the same model as the original Unsloth GGUF.

  python3 verify_bf16x.py Inkling-2-Mini-UD-Q4_K_XL.gguf Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf

Checks, in order:
  1. the key/value metadata is the same (same keys, same values);
  2. the tensors have the same names, order and shapes;
  3. every tensor is either byte-identical, or F32 in the original and BF16 in bf16x with
     (bf16 << 16) == the original f32 bit pattern for every element (bit-exact, signs and zeros included).
Any other difference is an error. Exit code 0 only if every check passes.

Needs numpy and gguf-py from a llama.cpp checkout that knows NVFP4: GGUF_PY=<llama.cpp>/gguf-py.
Reads both files completely (~35 GB of I/O); takes a few minutes on an NVMe disk.
"""
import os
import sys

gguf_py = os.environ.get("GGUF_PY")
if gguf_py:
    sys.path.insert(0, gguf_py)
import numpy as np  # noqa: E402
import gguf  # noqa: E402

CHUNK = 64 << 20  # compare large tensors in 64 MiB slices to keep memory flat


def fields(reader):
    out = {}
    for f in reader.fields.values():
        if f.name.startswith("GGUF."):
            continue  # file-format bookkeeping (version, counts), not model content
        out[f.name] = (tuple(int(t) for t in f.types), repr(f.contents()))
    return out


def raw(t):
    return np.asarray(t.data).reshape(-1).view(np.uint8)


def same_bytes(a, b):
    a, b = raw(a), raw(b)
    if a.size != b.size:
        return False
    return all(np.array_equal(a[i:i + CHUNK], b[i:i + CHUNK]) for i in range(0, a.size, CHUNK))


def bf16_exact(orig, conv):
    """orig F32, conv BF16: widening every bf16 must give the original f32 bits."""
    u32 = raw(orig).view(np.uint32)
    u16 = raw(conv).view(np.uint16)
    if u32.size != u16.size:
        return False
    step = CHUNK // 4
    for i in range(0, u32.size, step):
        if not np.array_equal(u16[i:i + step].astype(np.uint32) << 16, u32[i:i + step]):
            return False
    return True


def main(a_path, b_path):
    a, b = gguf.GGUFReader(a_path, "r"), gguf.GGUFReader(b_path, "r")
    errors = []

    fa, fb = fields(a), fields(b)
    for k in sorted(set(fa) | set(fb)):
        if fa.get(k) != fb.get(k):
            errors.append(f"metadata differs: {k}")

    if [t.name for t in a.tensors] != [t.name for t in b.tensors]:
        sys.exit("FAIL: tensor names or order differ")

    F32, BF16 = gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.BF16
    n_same = n_conv = 0
    saved = 0
    for ta, tb in zip(a.tensors, b.tensors):
        if list(ta.shape) != list(tb.shape):
            errors.append(f"{ta.name}: shape {list(ta.shape)} vs {list(tb.shape)}")
            continue
        if ta.tensor_type == tb.tensor_type:
            if same_bytes(ta, tb):
                n_same += 1
            else:
                errors.append(f"{ta.name}: same type {ta.tensor_type.name}, different bytes")
        elif ta.tensor_type == F32 and tb.tensor_type == BF16:
            if bf16_exact(ta, tb):
                n_conv += 1
                saved += int(ta.n_bytes) - int(tb.n_bytes)
            else:
                errors.append(f"{ta.name}: F32 -> BF16 is NOT exact")
        else:
            errors.append(f"{ta.name}: type {ta.tensor_type.name} -> {tb.tensor_type.name} not allowed")

    print(f"tensors: {len(a.tensors)}  byte-identical: {n_same}  F32->BF16 bit-exact: {n_conv}  "
          f"saved: {saved / 1e6:.1f} MB")
    print(f"metadata keys compared: {len(set(fa) | set(fb))}")
    if errors:
        print("FAIL")
        for e in errors[:50]:
            print("  " + e)
        sys.exit(1)
    print("OK: same metadata, same tensors, every value identical")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
