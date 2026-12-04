# Publishing the bf16x GGUF (draft, not done)

Target repo: `enruben/Inkling-2-Mini-bf16x-GGUF` (does not exist yet). Nothing has been uploaded.

Files to upload from `hf/Inkling-2-Mini-bf16x-GGUF/` plus the model:

| File | Source | SHA-256 |
|---|---|---|
| `README.md` | this folder (model card) | — |
| `verify_bf16x.py` | this folder | — |
| `gguf_bf16_exact.py` | copy of `tools/gguf_bf16_exact.py` | — |
| `Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf` (17.56 GB) | `install.sh` output | `20e6bcbcced479bc40eaf6c8a4370c0123f6e9909ebae9950ed66b101dd7706a` |

Open decision: re-host `mmproj-F32.gguf` (Apache-2.0 allows it) or only link to Unsloth. The card links to Unsloth.

Commands, to run only after approval:

```bash
hf auth login
hf repo create enruben/Inkling-2-Mini-bf16x-GGUF --repo-type model
hf upload enruben/Inkling-2-Mini-bf16x-GGUF hf/Inkling-2-Mini-bf16x-GGUF . 
hf upload enruben/Inkling-2-Mini-bf16x-GGUF models/Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf Inkling-2-Mini-UD-Q4_K_XL-bf16x.gguf
```

After the upload: download the GGUF again, check its SHA-256, and run `verify_bf16x.py` against the Unsloth file.
