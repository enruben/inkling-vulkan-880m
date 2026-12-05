# inkling-vulkan-880m

Faster local inference of **Inkling 2 Mini** on an **AMD Radeon 880M** iGPU (Strix Point) with llama.cpp's Vulkan backend.
Nothing is quantized further and no weight changes value. Each fused kernel is bit-identical to the unfused path it
replaces, and each step was greedy-identical to the previous one. Compared with upstream, an early graph reordering
changes logprobs by up to ~0.2, which is the same size as switching upstream's own fusions on or off
(details in [`docs/HISTORY.md`](docs/HISTORY.md)).

It has three parts:

1. **A llama.cpp patch series** (`patches/`, 27 commits on top of upstream `8d60873`). It adds fused Vulkan kernels
   for the Inkling 2 graph, a faster NVFP4 decode GEMV and GPU-side sampling.
2. **A lossless model conversion** (`tools/gguf_bf16_exact.py`). Some F32 weights in the Unsloth GGUF are exact in
   BF16, so storing them as BF16 halves their bytes without changing a single value.
3. **A system recipe** for Strix Point laptops (`docs/SYSTEM.md`): power limits, EC mode, and the DDR5 thermal throttle
   that decides sustained speed.

The full record of what worked and what did not is in [`docs/HISTORY.md`](docs/HISTORY.md).

## Results

Same laptop, same session, same model (Unsloth `Inkling-2-Mini-UD-Q4_K_XL`), single user, llama-server with 64K context.
Upstream is llama.cpp at the base commit `8d60873` without patches (original GGUF, CPU sampling). "This repo" is the
build that `install.sh` produces (patches + bf16x + GPU sampling). Runs alternated upstream / this repo / upstream /
this repo; each value is the mean of the two runs (48K: one run each).

| | Upstream llama.cpp Vulkan | This repo | Change |
|---|---:|---:|---:|
| Decode, short context | 14.25 tok/s | **18.11 tok/s** | +27 % |
| Prefill, 16K prompt | 139.7 tok/s | **320.7 tok/s** ⁴ | +130 % |
| Decode at 16K context | 12.22 tok/s | **15.53 tok/s** | +27 % |
| Prefill, 48K prompt | 94.9 tok/s | **276.3 tok/s** ⁴ | +191 % |
| Decode at 48K context | 8.2 tok/s | **12.78 tok/s** | +56 % ¹ |
| Needle retrieval at 16K / 48K | 3/3, 3/3 | 3/3, 3/3 | |
| Memory after the 48K run | 29.81 GiB | **25.41 GiB** ³ ⁴ | −4.4 GiB |

¹ The upstream 48K run ended with the RAM at 79 °C (this repo: 77.75 °C), so part of that gap may be thermal.
³ With patch 0027 (2026-12-04), which keeps the relative bias out of the graph. Before it: 30.24 GiB. The other rows did
not change (A/B in [`docs/HISTORY.md`](docs/HISTORY.md#update-2026-12-04-the-relative-bias-leaves-the-graph-patch-0027)).
⁴ With `-ub 2048`, the `serve.sh` default since 2026-12-05: mean of 4 runs, against 3 alternated runs of `-ub 512`
(291.2 / 250.8 tok/s, 23.58 GiB). Decode and needles did not change. Prompts that fit in one batch give identical
output; longer prompts are split differently, and the mean KL divergence against `-ub 512` (0.0028) equals what
`-ub 256` gives, so it is rounding, not loss
([`docs/HISTORY.md`](docs/HISTORY.md#update-2026-12-05-prompt-batch-of-2048-tokens)).

- Measured with patches 0001–0025 (memory: 0001–0027). Patch 0026 changes only the speculative-decoding path, and
  0027 only where the attention bias lives; greedy output is identical with both.
- Decode reaches about 93 % of the memory-bandwidth ceiling (19.4 tok/s at 82 GB/s usable).
- Measured 2026-12-01/02. Machine: Ryzen AI 9 365, Radeon 880M (12 CU), 2×32 GB DDR5-5600 SO-DIMM, Fedora 44, Mesa RADV.
  Power profile `performance`, EC turbo mode, on AC, lid open, no browser running, RAM ≤ 55 °C before every run.
- Bench: short decode is the median of 6 × 256 tokens; prefill and decode at 16K/48K use one cold prompt with three
  hidden codes to retrieve.

### KV turbo (opt-in, lossy)

The table above is lossless. `KV_TURBO` quantizes the KV cache: long-context decode gets faster and memory drops, but
**the output changes** (it is no longer the original model's output bit for bit). Off by default.
Same build, separate A/B against f16 KV (2026-12-03/04, alternated runs, mean of 2).

| | f16 KV (default) | `KV_TURBO=1` (q8_0) | `KV_TURBO=q4` (q4_0) |
|---|---:|---:|---:|
| Decode, short context | 18.10 tok/s | 17.90 (−1 %) | 17.90 (−1 %) |
| Prefill, 16K prompt ⁵ | 298.1 tok/s | 287.0 (−4 %) | 285.1 (−4 %) |
| Decode at 16K context | 15.47 tok/s | **15.87 (+3 %)** | **16.08 (+4 %)** |
| Prefill, 48K prompt | 260.3 tok/s | 247.6 (−5 %) | 231.3 (−11 %) ² |
| Decode at 48K context | 12.73 tok/s | **13.63 (+7 %)** | **13.96 (+10 %)** ² |
| Needle retrieval at 16K / 48K | 3/3, 3/3 | 3/3, 3/3 | 3/3, 3/3 |
| Memory after the 48K run ³ | 23.58 GiB | 21.29 GiB | not re-measured |
| Mean KL divergence vs f16 KV | 0 | 0.0030 | 0.0079 |
| Same top token as f16 KV | 100 % | 98.5 % | 97.4 % |

² One of the q4 48K runs fell into the RAM slow mode (11.33 tok/s at 79 °C); the value is the mean of the other two.
³ With patch 0027; before it 30.25 / 27.96 / 26.55 GiB. 0027 also lets the q8_0/q4_0 prefill compute the bias inside
flash attention; one q8_0 run gave 289.9 / 242.4 tok/s at 16K / 48K (other rows measured before 0027).
⁵ Measured with `-ub 512`. The KL divergence of q8_0 (0.0030) is close to the rounding floor of a batch-size change
(0.0028, see ⁴ above), so at this corpus size q8_0 is hard to tell apart from rounding; q4_0 (0.0079) is clearly above it.

Use it for long sessions where memory or decode speed at 32K+ matters more than exact output: `KV_TURBO=1 ./serve.sh`.
Greedy divergence points and interactions are in
[`docs/HISTORY.md`](docs/HISTORY.md#update-2026-12-0304-kv-turbo-opt-in-lossy). FP8 KV is not offered: it aborts on
Vulkan ([llama.cpp #32315](https://github.com/ggml-org/llama.cpp/issues/32315)).

**Sustained speed depends on RAM temperature.** Under long decode the DDR5 modules reach ~78–80 °C, and the memory can
enter a throttled state (reads capped near 38 GB/s, decode near 9 tok/s). See [`docs/SYSTEM.md`](docs/SYSTEM.md).

## Install

Requirements: Linux, a Vulkan driver (Mesa RADV), `git cmake g++ glslc python3 (with venv) curl`, about 45 GB of free disk
and 32 GB+ of RAM (64 GB recommended for 64K context).

```bash
git clone https://github.com/enruben/inkling-vulkan-880m
cd inkling-vulkan-880m
./install.sh        # clones llama.cpp at the base commit, applies the patches, builds, downloads and converts the model
./serve.sh          # OpenAI-compatible server at http://127.0.0.1:8080/v1, model "inkling-2-mini"
```

Options (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_DIR` | `./llama.cpp` | where to clone and build llama.cpp |
| `MODEL_DIR` | `./models` | where to put the model files |
| `SKIP_MODEL=1` | off | build only |
| `KEEP_ORIGINAL=0` | keep | delete the original GGUF after conversion |
| `CTX`, `HOST`, `PORT` | `65536`, `127.0.0.1`, `8080` | server settings (`serve.sh`) |
| `MMPROJ=` | `mmproj-F32.gguf` | set empty to start without the vision projector |
| `BACKEND_SAMPLING=0` | on | sample on the CPU instead of the GPU |
| `KV_TURBO=1` / `q4` | off | **lossy** quantized KV cache (q8_0 / q4_0), see [KV turbo](#kv-turbo-opt-in-lossy) |
| `UBATCH` | `2048` | prompt batch size; `512` saves 1.8 GiB and costs ~9 % of prefill |

### Before you run: power and RAM temperature

The patches give the speed-up on any power setting, but the absolute numbers above need the laptop in its fastest mode.
Details, commands and how to revert each one are in [`docs/SYSTEM.md`](docs/SYSTEM.md).

- **Power profile `performance`** (`powerprofilesctl set performance`, or `/sys/firmware/acpi/platform_profile`).
- **Embedded-controller turbo mode.** On this laptop (QC71-family EC) the turbo mode raised the SoC power budget from
  ~28 W to ~38–40 W and was the biggest single system change. Other laptops have their own vendor tool or key.
- **On AC power, lid open**, with nothing else using the GPU (browsers included).

> [!WARNING]
> **Watch the RAM temperature.** Decode reads ~60 GB/s from the DDR5 SO-DIMMs, and in this laptop they go from 55 °C to
> ~75 °C in under two minutes. Near 78–80 °C the memory can throttle to a flat ~38 GB/s and decode drops to ~9 tok/s.
> In long sessions the modules reached 88 °C (the sensor's critical limit is 85 °C). Check them with
> `for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = spd5118 ] && echo $(( $(cat $h/temp1_input) / 1000 )) °C; done`,
> improve airflow, and see
> [`docs/SYSTEM.md` §4](docs/SYSTEM.md#4-ram-thermals-and-the-memory-slow-mode) for a simple guard script.

`serve.sh` uses the recommended sampling for Inkling 2 (temperature 1.0, no top-k/top-p/min-p truncation) and
`--backend-sampling` (sampling on the GPU, +2–3 % decode). Extra arguments go to `llama-server`.

## What the patches do

All fused kernels are checked against the unfused path bit for bit (90 unit cases), and each step was checked for
greedy-identical output against the previous step.

| Area | Change |
|---|---|
| Graph | share the normalized block stack across `mix()`; read the depth stack through a view instead of a concat |
| Fused kernels | row clip, loop control tail, short convolution (static and dynamic taps), relative position bias mask + sink, MoE `situ` activation, MoE expert reduction, `mix()` of one token in one dispatch |
| Matmul | small-K f32 matmul with the same summation order as `mul_mat_vec`; NVFP4 per-expert scale inside `MUL_MAT_ID`; NVFP4 decode GEMV without shared tables or branches |
| Attention | relative bias computed inside the coopmat1 flash attention; no per-head bias mask in the graph (−6.7 GiB at 64K), also with a quantized KV cache |
| Scheduling | `graph_optimize` keeps fusable sequences together |
| Sampling | GPU sampling chain, also with tools; two-level `dist` sampling |

Upstreaming: most patches are specific to the Inkling 2 graph and to Vulkan; a few are general (NVFP4 decode GEMV,
MoE expert reduction, GPU sampling with lazy grammars, two-level `dist`). Upstream has changed the Inkling 2 graph
since `8d60873`, so the series does not rebase mechanically. Classification and draft PR texts:
[`docs/UPSTREAM.md`](docs/UPSTREAM.md). No PR has been sent.

## Known limits

- Tested only on the Radeon 880M. Other RDNA 3.5 iGPUs (890M, Strix Halo) should work but are not measured.
- Speculative decoding with `--backend-sampling` crashed in earlier versions of this repo (our own bug, fixed in
  patch 0026). With 0026 both work together; tested with `ngram-mod` only.
- **Experimental:** n-gram speculation speeds up copy-heavy agent output: rewriting a file 2.7× (46 vs 17 tok/s),
  edit tool calls +58 %, with a ~3–5 % loss on plain prose. Try `./serve.sh --spec-type ngram-mod`. Not the default yet: one greedy difference is unexplained. Numbers in
  [`docs/HISTORY.md`](docs/HISTORY.md#update-2026-12-01-n-gram-speculation-works-for-copy-heavy-output).
- The patch series targets upstream commit `8d60873`. Newer upstream versions may need a rebase.

## License

MIT, like llama.cpp. The model is not included: `install.sh` downloads it from
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (Apache-2.0).
