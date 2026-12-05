# History of the hill-climb

This is the log of a lossless speed-up of Inkling 2 Mini on llama.cpp's Vulkan backend, on a
Radeon 880M laptop iGPU. It covers 22 November to 1 December 2026, with an update on 3–4 December (KV turbo, patch
0026). It lists what was tried, what
was kept, what was dropped, and why.

## Setup

| Item | Value |
|---|---|
| CPU / GPU | AMD Ryzen AI 9 365, Radeon 880M iGPU (RDNA 3.5, 12 CU, gfx1150) |
| Memory | 2×32 GB DDR5-5600 SO-DIMM, 128-bit. Spec 89.6 GB/s. GTT 61.6 GiB |
| Driver | Mesa RADV 26.2.6, Vulkan 1.4, Linux 7.3 |
| Model | Inkling 2 Mini, Unsloth UD-Q4_K_XL GGUF, 17.6 GB, arch `inkling2_loop` |
| Weights | Experts NVFP4 (layers 0–19) and Q8_0 (layers 20–23). Attention and LM head Q8_0. 128 experts, top-8. Vocab ~201K |
| Loop | 24 physical layers, 48 layer applications per token: each pass re-reads the same weights |
| KV | 48 cache slots: 8 global, 40 sliding-window (window 1024) |
| Base | llama.cpp `8d60873`, Vulkan, Release build |
| Server | `llama-server -c 65536 -ngl 99 -np 1 -fa auto --jinja` |

## Goal and rules

- **Goal:** faster decode and prefill without changing the model. No requantization, no lossy
  shortcuts.
- **Lossless check, per step:**
  - every new kernel is bit-exact against the unfused ops in a unit test that forces the fused path;
  - greedy output (5 prompts × 192 tokens, with logprobs) is identical to the previous accepted build;
  - 3/3 needle-in-a-haystack retrievals at 16K (and at 48K when qualifying).
- **One exception, accepted on day 1.** From step g2 on, the graph is reordered. That makes an
  existing upstream fusion (`RMS_NORM_VIEW_SET_ROWS`) fire more often, and that fusion rounds
  differently from the unfused ops. Logprobs drift by up to 0.15–0.22 against mainline. Turning off
  all upstream fusions on mainline gives the same size of drift (0.21). This was accepted as
  "lossless, fusion rounding". After that, every step was checked against the previous build
  (reference g6, later g18) and matched it bit for bit.
- **A/B method:** control, candidate, control (later control, candidate, control, candidate).
  Accept only if the candidate beats both controls and nothing else gets worse by more than ~3 %.
- **Environment:** AC power, platform profile `performance`, laptop EC in turbo mode, lid open, no
  browser or other GPU work. All builds and GPU jobs run under one lock, so no compile runs during
  a measurement. Before each run the harness waits until the RAM sensor reads ≤ 55 °C.

## Benchmarks used

| Name | What it measures |
|---|---|
| `dec_short` | llama-server decode at short context, median of 6 responses |
| `pp16K` / `dec16K` | Cold prefill of a 16,468-token prompt, then decode at 16K (one sample: noisy) |
| `pp48K` / `dec48K` | Same at 49,258 tokens. Used to qualify a winner |
| deepb 24K | Agent turn: 24.7K base prefill, +1K incremental prefill from cache, decode at 24K |
| tg64 | `llama-bench` tg64, 5 repetitions. Used from g21 on, where gains were < 1 % |

All numbers are tokens per second unless stated.

## Theoretical ceiling

Decode is bandwidth-bound. The best measured read kernel (q4_K GEMV) reached **82 GB/s**, 92 % of
spec. Copy bandwidth was 72 GB/s.

| Bytes per token (decode) | GB |
|---|---:|
| Routed experts (44 NVFP4 + 4 Q8_0 applications, 8 of 128) | 1.847 |
| Dense weights (attention Q8_0, loop control F32, router), 48 applications | 1.785 |
| LM head (Q8_0) | 0.492 |
| **Weights total** | **4.124** |
| SWA KV | 0.168 |
| Global KV | 0.033 per 1K of context |

| Context | Decode ceiling at 82 GB/s | Prefill ceiling (hard, 4.9 TFLOPS) |
|---:|---:|---:|
| 512 | 19.4 | 500 |
| 16K | 17.0 | 448 |
| 32K | 15.3 | 416 |
| 64K | 12.7 | 366 |

The dense part is almost as large as the experts, because the loop triples the attention reads.
After the BF16 weight change (g32) the bytes dropped a little; the practical ceiling was then
estimated at ~19.5–20 tok/s for short decode.

Prefill also had a "practical" ceiling of ~224 tok/s at 16K, based on 50 % of the measured GEMM
peak. The final build (302.9) passed it, so that estimate was too low.

## Phases

1. **Day 1 (22 Nov): environment and first fusions.** The SoC ran at a flat 20 W, and many runs
   hit an intermittent "slow mode". Numbers from this phase are not comparable with later ones.
2. **22–24 Nov: graph fusions and prefill.** After switching the EC to turbo, the SoC got ~38–52 W.
   Prefill doubled.
3. **26–27 Nov: decode kernels.** NVFP4 GEMV and the MIX kernel.
4. **29 Nov – 1 Dec: small decode fusions, GPU sampling, BF16 weights.** Gains of 0.4–3 % each,
   then a plateau.

## Accepted steps

Format: candidate vs control 1 / control 2. "—" means not measured or not reported.

### Phase 1: 20 W SoC cap, then 28 W

| Step | Change | Decode short | Dec 16K | PP 16K | Lossless check |
|---|---|---|---|---|---|
| g1 | `mix()` reuses the normalized block stack; skip the query REPEAT for one token | not measured alone | — | — | greedy bit-identical to mainline |
| g2 | `CLIP_ROWS`: 8 ops of the row clip in one shader | profile only: 7,161 → 6,037 dispatches/token | — | — | unit test bit-exact; model drift is upstream fusion rounding (see rules) |
| g3 | `CONTROL_TAIL`: tanh, mul, sub, tanh, mul, add of `control()` in one shader | 13.75 vs 13.16 / 13.06 | — | 123.2 vs 119.6 / 116.5 | unit test bit-exact, 1 and 512 tokens |
| g4 | Keep the control tail together in `graph_optimize` (was 24/96 fused, now 96/96) | 13.91 vs 13.11 / 13.16 | 11.96 vs 11.42 / 11.41 | 121.1 vs 119.9 / 119.6 | needles 3/3 |
| g5b | `SHORTCONV`: concat, state store, ssm_conv, residual add, scale in one shader | 14.54 vs 13.36 / 13.39 | 12.37 vs 11.53 / 11.56 | 124.8 vs 118.6 / 118.9 | unit tests require the fusion to fire; needles 3/3 at 16K, 32K, 60K |

The g5b A/B above ran at 28 W with the GPU clock capped at 2200 MHz. Re-measured after the EC
switch to turbo, with clocks on auto, g5b gave **15.73 / 13.23 / 147.6** against mainline
**14.61 / 12.44 / 139.1** (`au-ctl-a`). That mainline run is the baseline used at the end.

### Phase 2: EC turbo, server bench

| Step | Change | Decode short | Dec 16K | PP 16K | Lossless check |
|---|---|---|---|---|---|
| g6 | `MUL_MAT_SMALLK`: one thread per output for f32 matmul with K ≤ 8 (mix weighted sum). Only K 3,4,5,7,8, one column | 15.79 vs 15.74 / 15.67 | 13.29 vs 10.59 (thermal) / 13.29 | **158.0** vs 148.3 / 148.5 | unit tests 22/22 exact; greedy identical to g5b |
| g7 | `REL_BIAS_MASK`: write the per-head f16 attention mask from bias table, positions and base mask in one kernel (replaces 7 nodes) | 15.93 vs 15.80 / 15.75 | 13.90 vs 13.28 / 13.31 | **213.5** vs 157.4 / 158.2 | unit tests 29/29; greedy identical to g6 |
| bs4 | `GGML_VK_SUBALLOCATION_BLOCK_SIZE=4 GiB` (env only). g7 had opened a third 3 GiB buffer chunk | 15.54–15.58 vs 15.61 / 15.56 | same | same | −2.1 GiB resident; greedy identical to g7 |
| g8 | `SITU`: the 9-op MoE activation in one kernel | 16.06 vs 15.93 / 15.95 | 13.99 vs 13.89 / 13.90 | **232.8** vs 213.6 / 213.6 | unit tests 33/33; greedy identical to g7 |
| g9 | `REL_BIAS_SINK`: fold sink subtraction and table permute into the mask kernel | 16.04 vs 16.05 / 16.08 | 13.98 vs 13.99 / 13.60 | **247.5** vs 232.2 / 232.4 | unit tests 39/39; greedy identical to g8 |
| g10 | `MOE_WSUM`: per-expert scale, router weights and 7 ADDs of the expert sum in one kernel | 16.21 vs 16.12 / 16.13 | 14.05 vs 14.06 / 14.04 | **260.3** vs 248.7 / 249.0 | unit tests 46/46; greedy identical to g9 |
| g11 | smallk for K = 2 and 6 (the partial sum starts from an opaque zero, so the compiler builds the same fma chain) | 16.14 vs 16.17 / 16.18 | 14.06 vs 14.07 / 14.08 | **265.3** vs 260.6 / 259.9 | unit tests 51/51; greedy identical to g10 |
| g12 | `CONT_SMALLK`: smallk reads the transposed view directly | 16.23 vs 16.19 / 16.17 | 14.12 vs 14.07 / 14.08 | **271.7** vs 265.2 / 265.2 | unit tests 54/54; greedy identical to g11 |
| g14 | `mix()` reads the depth stack through a view of a persistent region, no full CONCAT per call | 15.71 vs 15.65 / 15.66 | 13.73 vs 13.63 / 13.60 | **267.1** vs 257.0 / 260.4 | greedy identical to g12 |
| g15 | NVFP4 per-expert scale inside the `MUL_MAT_ID` matmul (`mmid_scale`) | 16.03 vs 15.98 / 16.01 | 13.94 vs 13.90 / 13.79 | **285.0** vs 279.8 / 279.0 | unit tests 60/60; greedy identical to g14 |
| g16 | `fa_rel`: compute the relative bias inside the flash-attention shader, no per-head mask | 16.01 vs 16.05 / 16.02 | 13.78 vs 13.94 / 13.88 | **298.3** vs 285.5 / 285.0 | unit tests 70/70; greedy identical to g15 |
| g17 | NVFP4 decode GEMV without shared-memory tables or branches; same split and sum order | **16.36** vs 15.93 / 15.98 | **14.20** vs 13.86 / 13.84 | 293.8 vs 297.2 / 297.1 | GEMV bit-identical to g16; unit tests 71/71; greedy identical |
| g18 | `MIX`: depth scores, softmax, CONT and weighted sum of one `mix()` in one dispatch | **16.70** vs 16.40 / 16.41 | **14.44** vs 14.19 / 14.20 | 297.6 vs 298.0 / 297.8 | unit tests 84/84; greedy identical to g17 |

Notes:

- g14 ran with the EC in balanced mode (~35 W), so its absolute numbers are 3–5 % lower than its
  neighbours. The A/B is still valid: all three runs used the same mode.
- g16 also lifted pp48K from 239.4 (g15) to 254.4.
- g7 alone took the 24K agent turn from 104–106 to 162–166 tok/s (incremental prefill). Its
  microbenchmark: 14.4 ms fused vs 183 ms unfused at 25,856 KV, 512 tokens, 24 heads.
- g17 microbenchmark: gate_up 311 → 298 µs, down 178 → 161 µs.
- g18 removed ~277 dispatches per token.

### Phase 3: small decode fusions and sampling

From here the A/B uses `llama-bench` tg64 (two runs each side, alternated) and the server
`dec_short`. Differences are below 1 % per step.

| Step | Change | tg64 | Server dec_short | Lossless check |
|---|---|---|---|---|
| g21 | `topk_moe`: sigmoid, bias, eps, argsort, get_rows, sum, div, scale of the router in one dispatch | 17.359 / 17.305 vs 17.197 / 17.236 | — | unit tests exact; greedy identical to g18 |
| g22 + g23 | No `ggml_cont` on contiguous views; RMS_NORM writes straight into the depth-stack slot. Segments 2,109 → 1,955 per token | 17.438 / 17.370 vs 17.350 / 17.300 | — | greedy identical to g18 |
| g25 | `MIX_NORM`: one-query mix + RMS_NORM·weight in one 512-thread group. Segments → 1,911 | 17.527 / 17.510 vs 17.473 / 17.422 | 16.87 | greedy identical to g18 |
| backend sampling | `--backend-sampling`: sampling on the GPU | — | 16.99 / 17.02 vs 16.83 / 16.86 | greedy identical to g18 |
| g30 | Keep GPU sampling while a lazy tool-call grammar waits for its trigger; move the slot to CPU once it fires | — | with tools: 16.965 / 16.94 vs 16.79 / 16.78 / 16.81 | greedy identical; tool calls correct |
| g31 | Two-level dist: the 201K-wide SUM ran in one workgroup (812 µs). Now pad + sum_rows + sum; lazy candidates | — | 17.27 / 17.30 vs 17.00 / 17.02 | same tokens as CPU sampling at temp 1 |
| g32 + bf16x | 168 F32 weights whose low 16 bits are zero stored as BF16 (same values, half the bytes). Batches > 1 token cast them back to F32 | bf16x: 17.918 / 17.960 vs 17.511 / 17.324 | 17.80 / 17.80 vs 17.30 / 17.30 | converter aborts if any value is not exact; greedy identical to g18 |
| g33 | `CONTROL_TAIL_NORM`: control() tail + next RMS_NORM + MUL in one workgroup. Segments 1,911 → 1,815 | 18.019 / 18.053 vs 18.016 / 17.973 | 17.84 / 17.88 vs 17.76 / 17.79 | unit tests 90 exact; greedy identical to g18 |
| g34 | `DYN_SHORTCONV`: the short convolution with input-dependent taps (35 nodes) in one kernel. Segments → 1,699 | 18.260 / 18.266 vs 18.090 / 17.969 | 18.14 / 18.11 vs 17.81 / 17.84 | unit tests 90 exact; greedy identical to g18; needles 3/3 at 16K and 48K |

Notes:

- bf16x first ran without the g32 cast. Prefill then used a BF16 matmul that rounds activations to
  BF16, and greedy output changed (max |Δlogprob| 0.265). The BF16 mat-vec used in decode is
  bit-identical to F32 for up to 8 columns, so the fix was to cast back to F32 only for batches.
- g34's first version forced a node order in the model graph. That broke 8 `RMS_NORM_VIEW_SET_ROWS`
  and 4 `RMS_NORM_CPY` fusions and changed the output. The fix moved the ordering into
  `graph_optimize` and left the model graph alone.
- With GPU sampling the server's own CPU work per token was measured at ~0.045 ms.

## Rejected steps and dead ends

### Batch size and runtime flags

| Idea | Result | Reason |
|---|---|---|
| `-ub 1024` on mainline (20 W) | pp16K 98.2 vs 118.5 / 117.7 (−17 %) | slower |
| `-ub 2048` on mainline | pp16K 109.3 vs 117.7 / 87.7 | did not beat both controls |
| `-ub 1024` on g5b | pp16K 146.0 vs 147.9 / 148.5 | neutral; +125 MiB compute buffer |
| `-ub 2048` on g5b | pp16K 135.7 vs ~148 (−8.5 %) | slower; compute buffer 8.4 vs ~3.6 GiB |
| `-ub 1024` on g7 | pp16K +4.2 %, but 40K base prefill 149.9 vs 190.1 / 189.6 | deterministic stall at 35–37K; 35.3 vs 30.5 GiB at 48K |
| `-ub 1024` on g15 | pp16K 299.6 vs 285.6 (+4.9 %), pp48K 165.7 vs 239.4 (−31 %) | +7 GiB peak (35.77 vs 28.72); RAM reached 87 °C |
| `--poll 0` | dec 13.02 vs 13.02 / 12.79 | neutral |
| `-t 4` | dec 12.96 vs 12.79 / 12.00 | neutral |
| Pin to the fast cores (`taskset`, `-t 4`) | dec 11.55 vs 13.14 / 12.18 | neutral; "slow core" hypothesis dropped |
| `GGML_VK_MAX_NODES_PER_SUBMIT` 25 / 400 | tg64 within noise of controls | default 100 kept |
| Fence wait knobs (block / tail spin) | tg64 17.316 / 17.247 vs 17.507 / 17.495 | blocking adds 0.6–0.8 ms/token of wake-up latency |
| Compute-only barrier (`GGML_VK_BARRIER=1`) | tg64 17.304 / 17.348 vs 17.323 / 17.349 | no effect |
| Context 64K vs 4K (diagnostic) | dec_short 17.01 / 16.98 vs 16.96 / 17.01 | KV size does not explain any gap |
| `MUL_MAT_ID` tile size | 12.0–12.7 ms auto, medium and large equal; small slower | weight reads dominate, not tile padding |

### Clocks and power

| Idea | Result | Reason |
|---|---|---|
| Fixed FCLK 1960 / MCLK 2800 | 24K decode 13.11 vs 13.09 / 13.06 | neutral; +2 W |
| GPU clock cap at 2200 MHz | helped at 20–28 W; at ~38 W, no cap was faster (dec +7 %, pp +13 %) | clocks left on auto |
| GPU DPM forced `high` | server 18.02 / 17.98 vs 17.81 / 18.20 | does not beat both controls |
| CPU boost off (as a test setting, 28 W) | dec16K 7.08–11.86 and pp16K 92.3–113.2 across three runs | erratic; rejected |
| CPU boost off (as a RAM cooling lever) | same RAM heating (~1:40 to 75 °C), saves 3–5 W of CPU | rejected |
| Raise the SoC limit to 28 W (`ryzenadj`) | control +2 % decode, +3 % prefill | hardware change, not software; the EC turbo mode overrides it anyway |
| Lower the RAM clock | `pp_dpm_mclk` returns EINVAL on this APU | not possible |

### Speculative decoding

| Idea | Result | Reason |
|---|---|---|
| DSpark draft model, n-max 3 | dec 10.04 vs 15.77 (−36 %); pp16K 102.0 vs 145.6 / 149.7 (−30 %) | MoE verify cost; draft pass ~16 ms per token |
| DSpark n-max 1 (profile) | 66.5–79.1 ms/token vs 64.6–64.9 | loses with a real draft |
| Any draft (cost model) | T(2)/T(1) = 1.64 with g32 + bf16x | a free 1-token draft needs > 64 % acceptance just to break even; DSpark gave 48–76 % |

The published DSpark draft did not load in mainline at first (padded vocabulary, 201,024 vs
200,058). It needed a cherry-picked loader from the Unsloth fork.

#### Update 2026-12-01: n-gram speculation works for copy-heavy output

Two new facts changed the picture for drafts that cost nothing (n-gram lookup in the context):

1. **T(k) is not linear past 8 rows.** Measured on g34 + bf16x at depth 2048 (`llama-bench -p k -d 2048`):

   | k | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | T(k), ms | 69 | 102 | 156 | 262 | 236 | 311 | 356 | 409 |
   | ms per token | 69 | 51 | 39 | 33 | 15 | 9.7 | 7.4 | 6.4 |

   Up to 8 rows Vulkan uses the vector kernel, whose cost grows with k. Above 8 it switches to the
   matmul path, which shares the expert reads. Verifying 16 tokens costs less than verifying 8.
2. **Agent output copies a lot.** Rewriting a file or quoting `oldText` repeats text that is
   already in the context, and the model accepts almost every copied token.

A/B (`ngram_bench.py`, clean run 2026-12-02 with no browser open): four agent-like prompts with thinking off,
temperature 1.0, 2 repetitions, order ctl-bs, ctl-nobs, ngs16, ngmod, then reversed; RAM ≤ 55 °C before each prompt.
Speculation then crashed with `--backend-sampling` (fixed on 2026-12-04 by patch 0026, see KV turbo below), so the n-gram runs use CPU sampling
and are compared with both controls. Decode tok/s, mean of 4 requests (draft acceptance in brackets):

| Config | rewrite (copy the file) | edit (tool call) | explain (prose about code) | story (prose) |
|---|---:|---:|---:|---:|
| ctl-bs (production, GPU sampling) | 16.99 | 16.44 | 17.00 | 17.92 |
| ctl-nobs (CPU sampling) | 16.50 | 16.48 | 16.50 | 17.44 |
| ngs16: `ngram-simple`, n=8, draft 16 | 41.94 (100 %) | 14.98 (40 %) | 16.50 | 17.42 |
| ngmod: `ngram-mod` defaults | **46.28** (70 %) | **25.95** (52 %) | 16.37 | 17.07 |

A first, noisier run (browser open) also tested ngs8 (`ngram-simple`, draft 8): rewrite 29.41, edit 15.31,
explain 15.87, story 16.72, against ctl-nobs 15.87 / 15.87 / 15.86 / 16.78. Short drafts gain less on copies.

- Copy-heavy output speeds up 2.5–2.7× (rewrite) and +58 % (edit, ngmod) against production. Prose costs
  nothing measurable against ctl-nobs with ngs16; ngmod loses ~1–2 %. Against production both also lose the
  ~3 % of GPU sampling.
- Short drafts lose on `edit`: a failed draft still pays a multi-row verification.
- Greedy check (rewrite, temperature 0, both runs): ngs8, ngs16 and ctl-bs give identical text to ctl-nobs. ngmod
  gives the same code but inserts one extra empty message header at character 52, which points to
  a near-tie flipped by the large-batch verification numerics. Not yet resolved.
- Status: promising, not yet in `serve.sh`. Next steps: make speculation work together with GPU
  sampling, and explain the ngmod greedy difference.

### Kernel ideas

| Idea | Result | Reason |
|---|---|---|
| g5c: SHORTCONV in decode only | same decode as g5b | no gain; the prefill fusion does no harm |
| g13: smallk up to 4 columns | 7 unit-test failures with n > 1 and batch > 1 | reference path (`mul_mm`) uses f16 coopmat. smallk is more precise (4.6e-7 vs 4.2e-3 error vs f64) but not bit-identical |
| CONCAT of the `control()` gate in Vulkan | — | nodes not contiguous in the graph; memory risk |
| D2 variants of the NVFP4 GEMV (dword loads, ALU e2m1, scale outside the product, 1/2/8 rows per workgroup) | no gain; workgroup of 256: −20 % | — |
| NVFP4 GEMV, rows split with no K tail | 306–369 µs gate_up, 165–194 µs down vs 297 / 160 | always slower; changes bits |
| NVFP4 GEMV, loads hoisted ahead | 306 / 170 µs vs 297 / 160 | bit-exact but slower: more registers, fewer waves |
| g19: RMS_NORM_CPY alone (27 Nov) | dec 16.59 vs 16.62 / 16.69 | no gain then; it was kept later as part of g23 (+0.45 % tg64) |
| g20: CONTROL_GATE (gain + forget + control tail), v1 and v2 | dec 16.62 vs 16.67 / 16.66 | kernel 15.9 µs in the model; the ops it replaced already overlapped |
| RMS prologue inside each mat-vec workgroup | +47 µs per mat-vec | slower |
| g24: `rms_norm_mul` loads weights before the reduction | 5.97 → 6.61 µs per dispatch | slower |
| g26: ADD_RMS_NORM_CPY | tg64 17.546 / 17.472 vs 17.519 / 17.520 | noise; the moved ADD lengthened another segment |
| g27: MOE_WSUM_CONV | tg64 17.500 / 17.493 vs 17.491 / 17.498 | noise |
| g35: MOE_SHORTCONV | server 17.89 / 17.97 vs 17.98 / 18.09 (−0.6 %) | the fused kernel is slower end to end, though faster in the logger (5.0 vs 7.3 µs) |
| g36: SHORTCONV_ADD | server 18.02 / 18.03 vs 18.16 / 18.16 (−0.8 %) | small fusion of ops that already overlapped |
| q8_0 mat-vec with 2 or 4 rows per workgroup | +2–4 % and +5–6 % time | 1 row is best |
| Megakernel with a persistent global barrier (spike) | saves 0.3–1 µs per barrier only with ≤ 96 workgroups; more costly above | G = 768 deadlocked and reset the GPU; optimistic ceiling ~1.5 % for weeks of work |

### External routes and lossy options

| Idea | Result | Reason |
|---|---|---|
| HIP / ROCm (TensorFold route) | HIP pure-read ceiling 80–81 GB/s; best HIP `down` GEMV 163.1 µs vs Vulkan 160 | no bandwidth advantage; the Inkling 2 HIP engine was not merged yet |
| KV cache q8_0 (lossy) | on g16: decode +5.7 % at 24K, +7.2 % at 40K; prefill −5 %; −1.8 GiB at 48K | greedy output diverges in 5/5 prompts; out of scope for the lossless build. Re-measured on the final build and shipped as opt-in `KV_TURBO`: see [KV turbo](#update-2026-12-0304-kv-turbo-opt-in-lossy) |
| F32 rank-64 weights to f16 (lossy) | estimated +3–4 % decode | not tested; out of scope |
| Attention Q8_0 → Q6_K (lossy) | estimated +13–25 % decode | requantization; out of scope |

## Lessons

**Cost of a Vulkan dispatch.** Turning all fusions off on the same binary (3,991 → 7,650
dispatches per token) cost 6.8 ms per token: **~1.9 µs per dispatch** on average. A repeat gave
1.95 µs. The perf logger reports ~3.3 µs and inflates it. The average hides a wide spread:

| Fusion turned off | Extra dispatches/token | Cost per dispatch |
|---|---:|---:|
| CONTROL_GATE | +192 | ≈ 0 |
| RMS_NORM_CPY | +105 | ~1.2 µs |
| MIX | +272 | 2.7 µs |
| all | +4,123 | 1.9 µs |

Small independent ops already overlap. A fusion pays when it removes a slow op or real memory
traffic, not just a dispatch. Late in the climb, one removed segment was worth ~1.6–1.7 µs
(g22, g33).

**A faster kernel in the logger is not a faster token.** g35 cut its ops from 7.3 to 5.0 µs in the
logger and still lost 0.6 % end to end. Decide with tg64 and the server bench, with controls on both
sides.

**Verification cost in an MoE.** Measured T(k) ≈ T(1)·(0.59 + 0.41·k). Each extra row costs
~25 ms, about the expert bytes of one token, because 8 of 128 experts rarely overlap between rows.
Batching `MUL_MAT_ID` does not help. This is why speculative decoding with a real draft model loses
here. It holds only up to 8 rows: above 8, the matmul path makes long free drafts cheap (see the
n-gram update above).

**RAM thermal throttle.** The DIMM sensor reaches 78–82 °C under load within minutes. Near
78.5–81 °C the DRAM read rate can drop to a flat ~38 GB/s (from ~58–61), with GPU, memory and fabric
clocks unchanged. Decode then falls to ~9 tok/s. The threshold moves between runs, shows
hysteresis, and depends on the EC mode; one run reached 87.8 °C without throttling. Hence the
≤ 55 °C wait before each run. In a real agent session the RAM reached 88 °C.

**Sustained power limit.** Under long loads the SoC holds ~52 W for 1–2 minutes, then drops to
40–41 W. Short benchmarks with cool-down pauses rarely hit it; continuous use does.

**GPU clock under a power cap.** At 20–28 W, clocks above ~2300 MHz were slower: DRAM read fell
from 57 to 45 GB/s while the clock rose from 2000 to 2250 MHz, at the same power. A 2200 MHz cap
removed the drop. With ~38 W available (EC turbo) the cap only slowed things down.

**Graph order is part of the output.** Reordering the graph can switch upstream fusions on or off
(`RMS_NORM_VIEW_SET_ROWS`, `RMS_NORM_CPY`), and those fused results differ in the last bits from the
unfused ones. Before each A/B, compare per-fusion counts against the previous build.

**Unit tests must take the real path.** A minimal test graph does not go through
`graph_optimize`, so a fusion can pass its test and never fire in the model (g5, g15). Tests must
fail when the fusion does not fire, and the fusion must be confirmed in a dump of the model graph.
Short prompts can also take a fallback path (g16).

**Bit-exact shaders need care with the compiler.** It contracts multiply and add into fma, and
folds f16 round trips. What worked: the same reduction tree and lane order as the unfused shader, a
barrier built from XOR with a zero push constant, an "opaque zero" as start value, and integer
round-to-nearest-even for f16. `precise` alone was not enough.

**GEMV bandwidth follows the number of waves,** not loads in flight per thread. The existing split
(64 contiguous threads per row) beat every alternative tried.

**Prefill gains came from removing f32 intermediates.** The relative-position bias built
`[n_kv, T, 24]` f32 tensors: ~9 GB of traffic per global layer and ubatch at 26K. Fusing the bias
(g7, g9, g16) and the MoE glue (g8, g10) gave most of the 2.2× prefill gain.

**Measurement hygiene.** Things that contaminated runs: compiling during a run, a weekly antivirus
scan reading the whole disk, a browser, a headless Chrome from another tool, the power-profile
service switching to `low-power` on screen lock, and the EC mode changing. A single `dec16K` sample
is noise; use several samples when in doubt. Filter telemetry by date before averaging by time of
day.

## Where the plateau ended

Final profile (g33/g34, good tokens): large kernels (matmul, MoE, FA) take ~53 ms per token at
74–84 GB/s, close to their microbenchmarks. About 1,000 small segments take ~3.8 ms. The GPU is
busy 99.1–99.3 % of decode time.

What is left, and why it stops here:

| Gap | Size | Why not pursued |
|---|---|---|
| NVFP4 MoE GEMV at 80 / 74 GB/s | ~1.3 ms/token | a new GEMV design: days, ≤ +1.5–2 % |
| Barriers and small ops | ~2–3 ms/token | only a kernel per loop block recovers it; the spike says ≤ ~1.5 %, weeks, GPU-hang risk |
| Per-dispatch start after a barrier | ~6 µs per dense mat-vec vs microbench | not addressable from the graph |
| Fewer bytes | — | requires requantization, out of scope |

Three steps in a row inside the noise (g36, rows per workgroup, DPM high) were taken as the
plateau.

## Final numbers

Clean A/B on 2026-12-01/02, same session: upstream at `8d60873` (original GGUF, CPU sampling) against the build
produced by `install.sh` (patches + bf16x + `--backend-sampling`). Order upstream, best, upstream, best; the second
pair adds 48K. No browser running, RAM ≤ 55 °C before each run, environment checked before each run.

| Metric | Upstream (runs 1 / 2) | Best (runs 1 / 2) | Change (means) | Ceiling |
|---|---:|---:|---:|---:|
| Decode, short context | 14.25 / 14.24 | **18.09 / 18.13** | +27 % | 19.4 (~19.5–20 after bf16x) |
| Prefill 16K | 139.6 / 139.8 | **302.0 / 302.6** | ×2.16 | 448 (hard) |
| Decode at 16K | 12.24 / 12.20 | **15.53 / 15.52** | +27 % | 17.0 |
| Prefill 48K | 94.9 | **263.8** | ×2.78 | — |
| Decode at 48K | 8.2 | **12.78** | +56 % ¹ | ~13.5 |
| Needles 16K / 48K | 3/3 / 3/3 | 3/3 / 3/3 | — | — |
| Resident memory (48K run) | 29.81 GiB | 30.24 GiB | +0.4 GiB | — |

¹ The upstream 48K run ended with the RAM at 79.0 °C, the best run at 77.75 °C: part of the 48K decode gap may be
the memory throttle.

The earlier comparison (mainline `au-ctl-a` on 22 Nov against `g34x-48k` on 30 Nov) gave 14.61 → 18.12 short decode,
12.44 → 15.45 at 16K and 139.1 → 302.9 prefill 16K, consistent with the clean run.

`llama-bench` tg64 on the best build gives ~18.25 tok/s (54.8 ms/token), about 91–93 % of the
practical ceiling.

**Best build:** fork at patch 0025 (g34), the bf16x GGUF (17.56 GB), `--backend-sampling`, and
`GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296`. Server flags as in Setup, `-ub 512`.

**Conditions for both columns:** llama-server, 64K context, one slot; AC power, platform profile
`performance`, EC turbo, GPU clocks on auto, lid open.

**Caveat for real use.** These are benchmark numbers from a cool start. In long agent sessions
the RAM heats up and the SoC drops to its sustained power limit; decode then runs at 7–11 tok/s,
and ~18 tok/s only from cold.

## Update 2026-12-03/04: KV turbo (opt-in, lossy)

Long-context decode reads the KV cache on every token. With f16 KV it ran at 15.5 tok/s at 16K and 12.7 at 48K.
A quantized KV cache reads fewer bytes, **but it changes the output**, so it is not part of the lossless build. It
is an opt-in switch: `KV_TURBO=1` (q8_0) or `KV_TURBO=q4` (q4_0) in `serve.sh`. The default is unchanged.

Build: the `install.sh` build (25 patches + bf16x + `--backend-sampling`), `-fa on`. Environment as in Final numbers
(profile `performance`, EC turbo, no browser, RAM ≤ 55 °C before each run). The f16 control is greedy-identical to
g18, as before.

### Correctness of the quantized path

- **Upstream unit tests:** `test-backend-ops -o FLASH_ATTN_EXT -b Vulkan0` on the patched build: 5693/5693 pass,
  696 of them with q8_0 or q4_0 K/V.
- **`fa_rel` does not apply with quantized KV.** With quantized K the relative bias goes through the materialized
  per-head mask (g9 path) instead of the bias inside flash attention (g16). Forcing the fallback
  (`GGML_VK_FA_REL_FALLBACK=1`) gives the same greedy output and logprobs as the default q8_0 run (Δ = 0). Part of the
  prefill loss below comes from this; extending `fa_rel` to quantized K is possible but not done.
  *(Corrected 2026-12-04: the cause was not the quantized K. The model code found the flash attention only through
  `src[0]`, and with a quantized cache the V rotation sits in between. Patch 0027 fixes the search; see below.)*
- **GPU sampling:** q8_0 and q4_0 with `--backend-sampling` give the same greedy tokens and logprobs as CPU sampling
  (Δ = 0).

### Quality

KL divergence against f16 KV, `llama-perplexity --kl-divergence`, 2 chunks of 16,384 tokens (llama.cpp `docs/*.md`
at `8d60873`, ~16K scored tokens):

| KV cache | Mean KLD | Max KLD | Same top token | RMS Δp | PPL (f16: 2.3592) |
|---|---:|---:|---:|---:|---:|
| q8_0 / q8_0 | 0.0030 | 0.59 | 98.5 % | 1.6 % | 2.3591 |
| q8_0 K / q4_0 V | 0.0062 | 1.36 | 98.0 % | 2.5 % | 2.3589 |
| q4_0 / q4_0 | 0.0079 | 1.70 | 97.4 % | 2.9 % | 2.3595 |

Greedy (5 prompts × 192 tokens, `equiv.py`, against f16 KV on the same build):

| KV cache | First different token per prompt | Max \|Δlogprob\| before it |
|---|---|---:|
| q8_0 | 48, 6, 66, 11, 25 | 0.158 |
| q4_0 | 26, 6, 90, 11, 24 | 0.215 |

All runs answered the hidden-code retrieval 3/3 at 16K and 48K. The q8_0 divergence points are the same as in the
first test on 23 Nov (g7), so the patches did not change how q8_0 behaves.

### Speed

Order f16, q8, q4, f16, q8, q4 (then one extra f16, q4 pair). Mean of runs 1 and 2 unless noted.

| Metric | f16 KV | q8_0 KV | q4_0 KV |
|---|---:|---:|---:|
| Decode, short | 18.10 | 17.90 (−1.1 %) | 17.90 (−1.1 %) |
| Prefill 16K | 298.1 | 287.0 (−3.7 %) | 285.1 (−4.4 %) |
| Decode at 16K | 15.47 | **15.87 (+2.6 %)** | **16.08 (+3.9 %)** |
| Prefill 48K | 260.3 | 247.6 (−4.9 %) | 231.3 (−11 %) ¹ |
| Decode at 48K | 12.73 | **13.63 (+7.1 %)** | **13.96 (+9.7 %)** ¹ |
| Memory after the 48K run | 30.25 GiB | 27.96 GiB (−2.3) | 26.55 GiB (−3.7) |

Raw values: f16 dec48K 12.74 / 12.72 (extra run 12.60); q8 13.62 / 13.63; q4 13.98 / **11.33** / 13.94, prefill 48K
226.7 / 220.5 / 235.9.

¹ The second q4 run ended with the RAM at 79 °C and decode at 48K fell to 11.33, which looks like the memory slow
mode (`SYSTEM.md` §4). An extra pair (f16, q4) was run; the q4 48K values above are runs 1 and 3. Both q8 runs ended
at 82 °C without a visible drop, the f16 runs at 78 °C. The faster decode heats the DIMMs a little more.

Short-context decode loses ~1 %: the KV is small there, and the quantized flash-attention path costs a little more.

### Interactions

- **n-gram speculation with quantized KV** (CPU sampling, `ngram-mod`): works, no crash. The greedy rewrite is
  identical with and without speculation for q8_0 and q4_0. (With f16 KV the known extra empty header at character
  52 appears again.) At temperature 1 the speed depends on the text each seed produces, so two seeds per prompt
  cannot separate an effect of the KV type: rewrite 18.31 tok/s (q8, 45 % accepted) against 46.24 (f16, 70 %), but
  edit 26.05 (q8) against 25.88 (f16). Not conclusive.
- **Speculation + `--backend-sampling`:** crashed with f16 and q4_0 KV alike (q8_0 survived one short request by
  chance), so quantized KV did not make it worse. The crash was **ours**: upstream `8d60873` ran the same test (f16,
  `--backend-sampling --spec-type ngram-mod`) twice without a crash. Fixed in patch 0026, see below.

### Fix: speculative decoding with GPU sampling (patch 0026)

Two bugs, both from the g30/g31 sampling changes in patch 0025:

1. `common_sampler_clone` (and `_copy`) built the lazy candidates of the last backend-sampled token. In the
   speculative path they run after the draft batch has replaced the context outputs, so `set_logits()` found no
   logits: `GGML_ASSERT(logits != nullptr)`. Clone and copy now drop the lazy candidates.
2. With tools, a lazy grammar can trigger on an accepted draft token. The backend had already sampled the later
   positions of the batch without the grammar: assert in `common_sampler_sample`. Acceptance now stops at that
   token, as after a rejected draft, and the server moves the slot to CPU sampling after a speculative accept too.

Checks on the fixed build:

- greedy without speculation identical to g18 (sampling path unchanged);
- no crash after both fixes: 2 short tests and 3 full bench runs with GPU sampling + `ngram-mod` (f16 ×2, q8_0 ×1).
  With only the first fix, the `edit` prompt still crashed (bug 2);
- tool call at temperature 0 (the `edit` prompt) identical with CPU/GPU sampling, with and without `ngram-mod`;
  temperature-1 tool calls parse in all configs;
- greedy rewrite identical with GPU and CPU sampling under `ngram-mod` (f16 and q8_0). With f16 both still show the
  known extra empty header against no speculation; with q8_0 there is no difference.
- 26 patches applied to `8d60873` give the same source tree as the tested build.

`ngram_bench.py`, f16 KV, temperature 1, alternated GPU/CPU twice, mean of 4 requests (accepted/drafted):

| Config | rewrite | edit | explain | story |
|---|---:|---:|---:|---:|
| GPU sampling + `ngram-mod` (0026) | **49.13** (2246/3196) | 20.83 (650/1536) | 16.71 | 17.69 |
| CPU sampling + `ngram-mod` | 46.15 (2246/3196) | **25.91** (794/1514) | 16.33 | 17.22 |
| GPU sampling, no speculation (one run) | 16.98 | 16.41 | 16.96 | 17.93 |

On `rewrite` both sample the same text and GPU sampling is 6 % faster. On `edit` the second seed samples a different
text with GPU sampling (288/576 drafts accepted against 348/565), so the edit gap comes from the text and cannot be
read as a verification cost. With q8_0 KV (one run each): rewrite 18.78 vs 18.38, edit 24.48 vs 26.07.

Status: speculation and GPU sampling now run together. `ngram-mod` stays experimental (not in `serve.sh`): it still
loses 1–4 % on prose and its greedy output differs from no speculation with f16 KV.

### Decision

- **Accepted as opt-in:** `KV_TURBO=1` → q8_0 K and V. Best trade-off: +7 % decode at 48K, +2.6 % at 16K, −2.3 GiB,
  mean KLD 0.003; costs ~1 % short decode and 4–5 % prefill.
- **Also offered:** `KV_TURBO=q4` → q4_0. More decode at long context and −3.7 GiB, but 2.7× the KLD of q8_0 and
  −11 % prefill at 48K.
- **Not offered:** q8_0 K / q4_0 V (KLD only, between the two, no speed run); FP8 KV (`f8_e4m3`) aborts at load on
  Vulkan, llama.cpp #32315.
- **Not tried:** TurboQuant KV (`turbo2/3/4`, [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)).
  The fork has no `inkling2_loop` model (checked 2026-12-03, last push 2026-11-23), so a test means porting Inkling 2
  and the 25 patches into it, or its KV types into this tree. Days of work for a prototype-stage format.

### bf16x on upstream llama.cpp

The bf16x GGUF has the same weights as the original (checked bit for bit, see `hf/`). On upstream `8d60873` it does
**not** give the same output: greedy diverges in 4 of 5 prompts, max |Δlogprob| 0.21, because upstream's BF16
prompt matmul rounds the activations to BF16 (the cast of g32 is only in the patches). The patched build gives
identical output for both files.

## Update 2026-12-04: the relative bias leaves the graph (patch 0027)

Measuring upstream `master` (`a274a39`, unpatched) against this build showed upstream using 6.5 GiB less memory with
the same model and KV sizes. The difference was all in the Vulkan compute buffer: **7117 MiB here, 353 MiB upstream.**

Cause: the Inkling 2 graph built the relative-position bias as a tensor of n_kv × n_tokens × n_head (gather, permute,
add to the mask, cast to F16), with F32 intermediates. The scheduler reserves it for the worst case, a 512-token
ubatch at 64K context. Patch 0022 (`fa_rel`) already computed the bias inside flash attention, but the tensor stayed in
the graph, so its memory was reserved anyway. Upstream passes a compact bias to flash attention
(#32740, #33178, #32898) and never builds it.

Patch 0027:

- With flash attention on a Vulkan device and one stream, the graph gives flash attention only the base mask and the
  bias sources (`src[6..9]`, with `src[3] == src[8]`). No per-head mask in the graph.
- The flipped coopmat1 shader computes the bias (`fa_rel`, unchanged). Any other path (decode, other tiles) writes the
  per-head mask into a backend scratch buffer right before that flash attention. The scratch grows only when needed.
- The flash attention node is now found through every source. With a quantized KV cache the V rotation
  (`llama_mul_mat_hadamard`) hid it, so `fa_rel` never applied there. Now q8_0/q4_0 prefill uses it too.
- `LLAMA_INKLING2_REL_MASK=1` keeps the old materialized mask. The CPU flash attention aborts on the compact form
  instead of ignoring the bias.

Checks (same session, alternated runs):

| | before 0027 | with 0027 |
|---|---:|---:|
| Vulkan compute buffer, 64K context | 7117 MiB | 439 MiB |
| Server memory, f16 KV | 30.26 GiB | **23.58 GiB** |
| Server memory, q8_0 KV | — | 21.29 GiB |
| Decode, short context | 17.80 / 17.84 | 17.77 / 17.75 |
| Prefill 16K | 291.4 / 290.9 | 290.4 / 291.8 |
| Prefill 48K | 247.9 / 244.0 | 244.4 / 242.0 |
| Decode at 48K ¹ | 9.79 / 12.26 | 10.77 / 12.43 |
| Needles 16K / 48K | 3/3, 3/3 | 3/3, 3/3 |

¹ Every 48K run ended with the RAM at 79 °C, so this row is thermal noise.

- Greedy output identical (Δlogprob = 0) to the build before 0027: f16 and q8_0 KV, the 3K-token equivalence prompt
  and a 16K-token document, forced fallback (`GGML_VK_FA_REL_FALLBACK=1`) and the old path
  (`LLAMA_INKLING2_REL_MASK=1`). With q8_0 the bias now comes from the shader and the output is still identical.
- Op counts in decode (perf logger): only the `REL_BIAS_SINK` fusion disappears; every other fusion is unchanged.
- One q8_0 run: prefill 16K 289.9, 48K 242.4 tok/s, so the q8_0 prefill gap to f16 is now within noise
  (it was −4/−5 %). Not repeated.
- 27 patches applied to `8d60873` give the same source tree as the tested build.

Upstream `a274a39` in the same session, for reference: decode short 14.94, prefill 16K 200, decode 16K 13.07,
prefill 48K 136, decode 48K 6.25 tok/s, 23.7 GiB. Its 48K decode is half of ours; cause not investigated.

## Update 2026-12-05: prompt batch of 2048 tokens

`-ub 1024` was rejected twice in November: +5 % prefill at 16K, but −31 % at 48K and +7 GiB. The cause was the
per-head bias mask, which grows with the batch. Patches 0022 and 0027 removed it, so the option was measured again on
the 0027 build. Alternated runs at 48K, RAM ≤ 55 °C before each run:

| | `-ub 512` (3 runs) | `-ub 1024` | `-ub 2048` (4 runs) | `-ub 4096` ¹ |
|---|---:|---:|---:|---:|
| Prefill 16K | 289.9–292.7 | 307.8 | **318.6–322.6** | 325.1 |
| Prefill 48K | 246.2–254.1 | 268.0 | **275.1–277.8** | 281.7 |
| Decode, short context | 17.70–17.86 | 17.74 | 17.76–17.88 | 17.79 |
| Needles 16K / 48K | 3/3, 3/3 | 3/3, 3/3 | 3/3, 3/3 | 3/3, 3/3 |
| Server memory | 23.58 GiB | 24.17 GiB | 25.41 GiB | 27.81 GiB |

¹ With `-b 4096`; one run, against a `-ub 2048` neighbour at 325.7 / 280.3: no gain for +2.4 GiB.

- `-ub 2048` beats all three `-ub 512` controls by +8.7 % at 16K and 48K. The expert matmul reads all expert weights
  once per batch, so a larger batch reads them fewer times per token.
- Quality (`llama-perplexity`, two 16K chunks, against `-ub 512`): `-ub 256` mean KLD 0.00276, same top token 98.58 %;
  `-ub 1024` 0.00275 / 98.57 %; `-ub 2048` 0.00277 / 98.54 %. PPL 2.3592 (512) and 2.3584 (2048). A larger batch is
  as far from `-ub 512` as a smaller one: the difference is the order of sums across batches, not an approximation.
- Greedy: the four short equivalence prompts (one batch) are identical. The 3K-token document diverges at token 165 of
  192; the 16K document gives the same tokens.
- `serve.sh` now passes `-b 2048 -ub 2048` (`UBATCH=512` restores the old default).

Also tried in this round:

- **vec4 stores in the int8 coopmat1 matmul epilogue** (port of the store part of halo-box/strix-llama.cpp#162):
  bit-exact (unit tests, `test-backend-ops` MUL_MAT 2636/2636 and MUL_MAT_ID 1197/1197, identical greedy output), but
  +0.5–1.1 % prefill with `-ub 512` and `-ub 2048`, inside the noise. Rejected; not in `patches/`.
- **A row-list prepass for `MUL_MAT_ID`** (strix-halo-llamacpp `vulkan-mmid-rowlists`): already in the base commit
  (the tile list in the `RowMap` binding).
- **Dequantize the quantized KV once before flash attention** (#25494): no gap left after 0027; q8_0 prefill already
  matches f16.

## Commit map

The fork's 27 commits on top of `8d60873` are in `patches/`, in order.

| Patch | Step | Subject |
|---|---|---|
| 0001 | g1 | share the normalized block stack across mixes, skip the query repeat at one token |
| 0002–0003 | g2 | `CLIP_ROWS` fusion; lower sqrt and division like the unfused shaders |
| 0004 | g3 | `CONTROL_TAIL` fusion |
| 0005 | g4 | keep the control tail together in `graph_optimize`; graph dump for debugging |
| 0006–0008 | g5b | `SHORTCONV` fusion, node order, contiguous scheduling |
| 0009–0010 | g6 | `MUL_MAT_SMALLK`, limited to bit-exact shapes |
| 0011 | g7 | `REL_BIAS_MASK` |
| 0012 | g8 | `SITU` |
| 0013 | g9 | `REL_BIAS_SINK` |
| 0014 | g10 | `MOE_WSUM` |
| 0015 | g11 | smallk for K = 2 and 6 |
| 0016 | g12 | `CONT_SMALLK` |
| 0017–0018 | g13 | smallk up to four columns, then reverted (not bit-exact) |
| 0019 | g14 | depth stack read through a view |
| 0020–0021 | g15 | `mmid_scale`; keep `MUL_MAT_ID` + `MUL` consecutive |
| 0022 | g16 | `fa_rel` |
| 0023 | g17 | NVFP4 decode GEMV without tables or branches |
| 0024 | g18 | `MIX` |
| 0025 | g21–g34 | topk_moe, no-cont views, RMS_NORM_CPY, MIX_NORM, CONTROL_TAIL_NORM, DYN_SHORTCONV, backend sampling with lazy grammar, two-level dist, BF16-exact weight cast |
| 0026 | fix | speculative decoding with backend sampling: no stale lazy candidates in clone/copy; stop draft acceptance when a lazy grammar triggers (2026-12-04) |
| 0027 | memory | relative bias only in the flash attention sources, no per-head mask in the graph: −6.7 GiB (2026-12-04) |

The bf16x GGUF is not a patch. It is made by a converter that stores the 168 exact F32 weights
(`ffn_gate_inp`, `loop_*_ctrl_{down,gain,forget}`) as BF16 and aborts if any value would change.
