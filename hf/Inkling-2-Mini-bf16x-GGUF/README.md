---
license: apache-2.0
base_model:
  - unsloth/Inkling-2-Mini-GGUF
base_model_relation: quantized
tags:
  - gguf
  - llama.cpp
  - inkling2
  - vulkan
---

# Inkling-2-Mini-bf16x-GGUF

The Unsloth `Inkling-2-Mini-UD-Q4_K_XL.gguf` with **the same weight values in fewer bytes**. 168 weight tensors that
the original stores as F32 (141.6 MB) are stored here as BF16 (70.8 MB). In each of them every value is exactly representable in BF16,
so no value changes. The converter refuses to write the file if a single value would change.

| File | Size | Notes |
|---|---:|---|
| `Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf` | 17.56 GB | this repo |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | original, [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |

Base model: [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab
(Apache-2.0). Quantization: Unsloth UD-Q4_K_XL (Apache-2.0). This repo changes only the storage type of 168
tensors.

## Why this is lossless by construction

An F32 number is 1 sign bit, 8 exponent bits and 23 mantissa bits. BF16 is the top 16 of those 32 bits: the same
sign, the same 8-bit exponent and the top 7 mantissa bits. If the low 16 bits of an F32 value are zero, BF16 holds
all of its bits, and widening back (`bf16 << 16`) gives the original bit pattern. Signs, zeros, subnormals and
special values included.

In the Unsloth GGUF, 168 F32 tensors have this property for every element:

- `blk.*.ffn_gate_inp.weight` (MoE router, 24 tensors)
- `blk.*.loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight` (loop controller projections, 144 tensors on the 12 layers that have them)

They were most likely BF16 in the source checkpoint and widened to F32 during conversion (our inference; Unsloth
does not say). The converter (`gguf_bf16_exact.py`) selects these tensors by name, checks every element
(`u32 & 0xFFFF == 0`), stores the top 16 bits, and **aborts** if any element fails the check. Metadata and all other
tensors are copied byte for byte.

## Verify it yourself

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp   # for gguf-py; it must know the NVFP4 type
pip install numpy
GGUF_PY=llama.cpp/gguf-py python3 verify_bf16x.py Inkling-2-Mini-UD-Q4_K_XL.gguf Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf
```

`verify_bf16x.py` compares the two files and exits with an error unless:

1. the metadata is the same (same keys, same values);
2. the tensors have the same names, order and shapes;
3. every tensor is byte-identical, or F32 in the original and BF16 here with `(bf16 << 16) == f32 bits` for every
   element.

Our run (2026-12-04):

```
tensors: 744  byte-identical: 576  F32->BF16 bit-exact: 168  saved: 70.8 MB
metadata keys compared: 63
OK: same metadata, same tensors, every value identical
```

SHA-256:

| File | SHA-256 |
|---|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` (Unsloth) | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` |
| `Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf` | `20e6bcbcced479bc40eaf6c8a4370c0123f6e9909ebae9950ed66b101dd7706a` |

To rebuild the file from the original: `python3 gguf_bf16_exact.py Inkling-2-Mini-UD-Q4_K_XL.gguf out.gguf`

The output is reproducible byte for byte: two conversions made on different days have the same SHA-256.
`gguf_bf16_exact.py` is in this repo; it needs `numpy` and `gguf`.

## Same weights, but is the output the same?

The weights are identical. Whether the **computed output** is identical depends on how the runtime multiplies BF16
weights:

- **[inkling-vulkan-880m](https://github.com/enruben/inkling-vulkan-880m) (patched llama.cpp, Vulkan):** yes. Its
  decode mat-vec for BF16 weights is bit-identical to F32, and for prompt batches it casts these weights back to F32
  before the matmul. Greedy output and logprobs are identical to the original file.
- **Upstream llama.cpp, Vulkan:** decode (one token) uses the same BF16 mat-vec, but prompt processing uses a BF16
  matmul that also rounds the *activations* to BF16. Output then differs slightly from the original file:
  measured on upstream llama.cpp `8d60873` (Vulkan, Radeon 880M), greedy decoding of 5 prompts × 192 tokens
  diverges from the original file in 4 of 5 prompts, with |Δlogprob| up to 0.21 before the first different
  token. This is a property of the runtime, not of the weights. For bit-identical output on upstream, use the
  original Unsloth file.
- Other backends (CPU, CUDA, Metal): not measured.

## Speed

On a Radeon 880M (Strix Point, DDR5-5600) the 168 tensors are read on every token in decode. Halving their bytes gave
about +2–3 % decode with the patched build (server 17.80 vs 17.30 tok/s, `llama-bench` tg64 17.94 vs 17.42).
Details: [HISTORY.md](https://github.com/enruben/inkling-vulkan-880m/blob/main/docs/HISTORY.md).

## Usage

```bash
llama-server -m Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf --jinja -c 65536 -ngl 99 -fa on \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
```

Recommended sampling (from the GGUF metadata): temperature 1.0, no top-k / top-p / min-p truncation.
For vision, add `--mmproj mmproj-F32.gguf` from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).

## License

Apache-2.0, like the base model and the Unsloth GGUF. Credit: Thinking Machines Lab (model), Unsloth (quantization).
