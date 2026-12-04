# Upstream plan

Which of the 26 patches can go to llama.cpp, in what form, and what upstream already did in the meantime.
Patch 0027 (2026-12-04) came later and is in the table too.
Nothing here has been sent. No PR is open.

Checked on 2026-12-03 against upstream `master` at `8c9895f` (2026-12-03), **336 commits** after our base `8d60873`.

## Summary

- **The series does not rebase mechanically.** `git am --3way` of the series on `8c9895f` stops at patch 0001
  (`src/models/inkling2.cpp`). Applied one by one, patches 0001–0025 conflict except 0021 (checked before 0026 existed).
- **Upstream changed the Inkling 2 graph seven times** since our base (table below). Our Vulkan fusions match the
  old node sequences, so most Inkling fusions must be rewritten against the new graph, not rebased.
- **Upstream already accepted Inkling 2 fusions for CUDA** (#33060: short conv, depth mix, loop controller, L2 clip,
  situ). That PR also added `test-backend-ops` cases for each chain (`test_short_conv`, `test_depth_mix`,
  `test_loop_ctrl`, `test_l2_clip`, `test_situ`). A Vulkan port can target those exact tests. So "Inkling-specific"
  does not mean "not upstreamable"; it means "follow the CUDA precedent".
- **Three of our features are superseded upstream:** relative bias inside flash attention (#32740, #32898),
  per-expert NVFP4 scale inside the matmul op (#28898, #29791), and the sigmoid+bias `topk_moe` router (#32957).
  Our versions must be compared against upstream's, not proposed.
- **Four areas are general (not tied to Inkling 2):** graph_optimize grouping (MUL_MAT_ID + MUL), the NVFP4 decode
  GEMV, the MoE expert reduction, and the GPU sampling chain. The small-K f32 matmul was general at our base, but
  upstream #32855 changed the only shape that used it; it needs a new measurement first. Draft PRs are below.

## What upstream considers general

- **ggml-org on the HF Kernel Hub** publishes four torch-extracted packages: `ggml-attn` (`flash_attn`),
  `ggml-quantization` (`dequantize`, `get_rows`, `mul_mat_vec`, `mul_mat_id`, `GEMV_TYPES`), `ggml-norm`
  (`rms_norm`, `RMSNormZeroCentered`) and `ggml-gated-delta-net` (`gated_delta_net`, `l2_norm`). The cards list Metal
  only and do not say which fusions are inside. We read this as: flash attention, quantized GEMV / `mul_mat_id`,
  norms and gated delta net are the ops upstream treats as reusable building blocks. Model-specific chains are not
  there. The Hub has no Vulkan loader, so none of our GLSL kernels can be published there; we did not port anything
  to torch.
- **Inside llama.cpp**, model-specific fusions are accepted per backend when they come with `test-backend-ops`
  cases (CUDA #33060, #33504, #33507 for Inkling 2; Metal and SYCL do the same for other models).

## Upstream changes since `8d60873` that touch our patches

| Upstream PR | Change | Our patches affected |
|---|---|---|
| #32855 `396ed2c` | `mix()` weighted sum with the scores as src0 (prefill +14–37 % on MI300X/B200) | 0009, 0010, 0015, 0016, 0024 (new matmul shape) |
| #32940 `e683365` | clip with `ggml_l2_norm` | 0002, 0003 (CLIP_ROWS matches the old 8-op chain) |
| #32948 `abca692` | fewer ops in `mix()` and `control()` | 0001, 0004, 0005, 0019, 0025 (CONTROL_TAIL_NORM, MIX_NORM) |
| #33053 `2d5b3dd` | indexed bias in the Inkling 2 graph | 0011, 0013, 0022 |
| #33060 `0e4e925` | CUDA fusions + conv op order "so backends can fuse them" + tests | 0006–0008, 0025 (DYN_SHORTCONV) |
| #33186 `2881150` | tau expanded after embeddings | 0001 context |
| #32740 `2392423`, #33178 `aa631e0` | compact/indexed bias on `FLASH_ATTN_EXT` (ggml op + CPU reference) | 0011, 0013, 0022 |
| #32898 `f89a243` | **Vulkan** FA compact bias for Inkling 2 Mini (scalar, cm1, cm1_flip, cm2, decode) | supersedes 0022 |
| #28898 `a386950`, #29791 `779b413` | quant scales on `mul_mat`/`mul_mat_id` (per-expert), Vulkan scaled matmul | supersedes 0020 |
| #32957 `7d58ebd` | Vulkan `topk_moe` handles a bias | supersedes the topk_moe part of 0025 |
| #31022 `ae81d7f` | hoist K-quant dequant in `mul_mat_vecq` | small conflict with 0023 |
| #30190, #33172 | FA row tile for verify tokens, KV rows in FA | conflicts in FA code (0022) |
| #31898 `ea72294` | scratch memory in `graph_optimize` | context for 0005/0008/0021 |

## Classification of the 26 patches

Classes: **G** general (any model/backend user benefits), **I** Inkling 2 specific, with the CUDA precedent of #33060,
**S** superseded by an upstream change, **X** not for upstream (debug, revert pair, local workaround).

| Patch | Content | Class | Upstream route |
|---|---|---|---|
| 0001 | graph: share the normalized block stack, skip the query repeat | I / S | compare with #32948; drop what it already covers |
| 0002–0003 | CLIP_ROWS fusion (8 ops) | I | rewrite as an `l2_norm` + scale fusion against `test_l2_clip` |
| 0004 | CONTROL_TAIL fusion | I | port against `test_loop_ctrl` |
| 0005 | keep the control tail together in graph_optimize; `GGML_VK_DUMP_GRAPH` | I + X | grouping goes with the fusion PR; the dump stays local |
| 0006–0008 | SHORTCONV fusion, node order, contiguous scheduling | I | port against `test_short_conv`; upstream now orders the conv ops itself |
| 0009–0010, 0015 | small-K f32 matmul with the `mul_mat_vec` sum order | G (needs re-check) | see PR C |
| 0011, 0013 | REL_BIAS_MASK, REL_BIAS_SINK | S | upstream builds no per-head mask now (#33053, #32898) |
| 0012 | SITU fusion | I | port against `test_situ` |
| 0014 | MOE_WSUM: expert scale × router weight + ADD chain in one kernel | G (partly S) | see PR D; the per-expert scale part is now in the op (#28898) |
| 0016 | skip the CONT of a strided view that feeds smallk | G (needs re-check) | part of PR C |
| 0017–0018 | smallk for four columns, then reverted | X | none |
| 0019 | depth stack read through a view | I | compare with #32948 / #32855 first |
| 0020 | NVFP4 per-expert scale fused into MUL_MAT_ID | S | upstream scale-in-op (#28898, #29791) |
| 0021 | keep MUL_MAT_ID + MUL consecutive in graph_optimize | G | PR A; applies cleanly on `8c9895f` |
| 0022 | relative bias inside the flipped coopmat1 FA (`fa_rel`) | S | A/B against upstream #32898 on RDNA 3.5; report numbers if ours is faster |
| 0023 | NVFP4 decode GEMV without shared tables or branches | G | PR B |
| 0024 | MIX: one-token `mix()` in one dispatch | I | port against `test_depth_mix` |
| 0025 | topk_moe router | S | #32957 |
| 0025 | no `ggml_cont` on contiguous views; RMS_NORM_CPY into the depth slot | I | compare with #32948 |
| 0025 | MIX_NORM, CONTROL_TAIL_NORM, DYN_SHORTCONV | I | with the `test_depth_mix` / `test_loop_ctrl` / `test_short_conv` ports |
| 0025 | backend sampling with a lazy grammar, lazy candidates | G | PR E |
| 0025 | two-level `dist` count | G | PR F |
| 0026 | speculative decoding with backend sampling: no stale lazy candidates, stop at a lazy-grammar trigger | G | part of PR E (fixes bugs that only exist with 0025's sampling changes) |
| 0027 | relative bias only in the FA sources, scratch mask for the other paths (−6.7 GiB) | S | upstream's compact/indexed bias (#32740, #33178, #32898) does the same; only the FA-search fix (V rotation) may matter upstream |
| 0025 | BF16-exact weights cast back to F32 for batches | X (for now) | local workaround for the bf16x GGUF; the general fix would be an F32-accurate BF16 `mul_mm` path, which needs a discussion first |

## Draft PRs (general ones)

Each draft needs, before sending: a rebase on current `master`, `test-backend-ops` cases (bit-exact against the
unfused ops where the claim is "same result"), and new numbers on current `master`. The numbers below are from our
base `8d60873` and are only an indication.

### PR A: `vulkan: keep MUL_MAT_ID + MUL consecutive in graph_optimize`

From 0021 (14 lines). Applies cleanly on `8c9895f`.

> `graph_optimize` can schedule an independent node between a `MUL_MAT_ID` and the `MUL` that consumes it, so the
> existing `MUL_MAT_ID_MUL` fusion never fired in the real graphs we looked at (only in the unit tests). Keep the pair
> together, the same way the other fusion patterns are kept.
>
> Before sending: check which current models still emit `MUL_MAT_ID` followed by `MUL` after #28898 (scales moved
> into the op). If none do, drop this PR.

### PR B: `vulkan: decode NVFP4 in mul_mat_vec without shared tables or branches`

From 0023. `master` still builds the 256-entry `ue4m3_fp32_lut` and the `kvalues_mxfp4` table in shared memory per
workgroup.

> In decode a `MUL_MAT_ID` workgroup covers only a few rows of one expert, so the shared-table setup and its barrier
> are paid thousands of times per call, and every row waits for its global load before the dependent shared lookup.
> The `K_PER_ITER == 8` NVFP4 path now reads the 8 `qs` bytes as two dwords and decodes values and the e4m3 scale
> with branchless ALU code. Values, products and sum order are those of `dequantize4()`, so results are
> bit-identical. Radeon 880M, Inkling 2 Mini decode shapes (8 of 128 experts): gate_up 311 → 298 µs, down
> 178 → 161 µs (+4 % / +10 % bandwidth). Adds perf cases for these shapes.
>
> Before sending: rebase over #31022, re-measure on `master`, and ask for numbers on one NVIDIA and one Intel device
> (the LUT may be cheaper there).

### PR C: `vulkan: small-K f32 mul_mat with one invocation per output`

From 0009, 0010, 0015, 0016.

> f32 `MUL_MAT` with K ≤ 8 (for example a weighted sum over a few stacked states) currently goes through
> `mul_mat_vec` with one workgroup per row, which is mostly idle. One invocation per output with the same fma chain
> and the same handling of the two-wide tail is bit-identical to `mul_mat_vec`. A strided `CONT` that feeds it can be
> skipped because the shader reads src0 through its strides.
>
> Status: **not ready.** #32855 swapped the operands of the only user we know (Inkling 2 `mix()`): the scores are now
> src0 and n_embd is the long dimension, so the case now goes through `mul_mm`. Measure first whether the swapped
> form still has a small-K problem on Vulkan; if not, drop this PR.

### PR D: `vulkan: fuse the MoE expert weighting into multi_add`

From 0014, generalized.

> Every MoE graph built by `build_moe_ffn` without `weight_before_ffn` computes `MUL(experts, weights)`, takes one
> view per expert and sums them with a chain of `ADD`s. Vulkan already fuses the `ADD` chain (`multi_add`). This
> folds the `MUL` by the router weights into the same dispatch, with a fence after each product so the result is
> bit-identical to the unfused graph. It removes one `n_embd × n_expert_used × n_tokens` f32 round trip per MoE
> layer. On Inkling 2 Mini (with the per-expert scale also folded) prefill 16K went from 248.7 to 260.3 tok/s.
>
> Before sending: drop the per-expert scale part (now in the op, #28898); measure on two common MoE models (for
> example a Qwen3 MoE and gpt-oss) in prefill and decode.

### PR E: `common, server: keep backend sampling while a lazy grammar waits for its trigger`

From the sampling part of 0025 (g30 + lazy candidates).

> `common_sampler_init` turns backend sampling off for the whole request when any grammar is present. With tool
> calls the grammar is usually lazy: it does not change the logits until its trigger appears. This keeps the
> backend sampler while `llama_sampler_grammar_awaiting_trigger()` is true (new API) and moves the slot to CPU
> sampling from the token after the trigger (`llama_set_sampler(ctx, seq, nullptr)`). The same rule covers a
> reasoning budget that is not forcing. Candidates (`cur_p`) of a backend-sampled token are now built only when
> asked, which saves a full-vocabulary pass on the CPU per token. Inkling 2 Mini with tools: 16.79 → 16.97 tok/s;
> greedy output and tool calls identical.
>
> With speculative decoding, the lazy candidates must not be built after the draft batch has replaced the context
> outputs (clone/copy drop them), and draft acceptance stops at the token where a lazy grammar triggers, because the
> backend sampled the later positions without it (patch 0026). Without these two fixes the combination asserts;
> upstream does not have the problem because it never keeps backend sampling with a grammar.
>
> Before sending: split the lazy-candidates change into its own commit; add server tests with a lazy grammar (tool
> call) and `--backend-sampling`, with and without `--spec-type ngram-mod`.

### PR F: `sampling: count the dist backend sampler in two levels`

From the `llama-sampler.cpp` part of 0025 (g31).

> `llama_sampler_dist_backend_apply` counts `cumsum < u` with one `ggml_sum` over the whole vocabulary. Some
> backends run that sum in one workgroup (0.8 ms for a 201K vocabulary on Vulkan). Padding to a multiple of 1024
> and summing rows first gives the same count (0/1 values are exact in any order), in parallel. Inkling 2 Mini
> (201K vocab): decode 17.00 → 17.29 tok/s with `--backend-sampling`; same tokens as CPU sampling at temperature 1.
>
> Before sending: check whether the Vulkan `SUM` itself has been parallelized since (#33197 changed `sum_rows` on
> short rows only); if `ggml_sum` is fast on all backends now, drop this PR.

## Inkling-specific Vulkan series (not drafted)

The natural form is one PR per chain, mirroring CUDA #33060: `vulkan: fuse the Inkling 2 <chain>`, each made to pass
the upstream `test-backend-ops` case with the Vulkan backend, and checked bit-exact against `GGML_VK_DISABLE_*`
(our rule) where upstream's tolerance is looser. Order by measured gain on our base: MIX (+1.8 % decode), SITU
(prefill +9 %), SHORTCONV/DYN_SHORTCONV, CONTROL_TAIL(_NORM), L2 clip. Each must be re-measured on the new graph:
upstream's graph changes may already have removed part of the gain.

## Known open issues worth a separate upstream report

- **Speculative decoding + `--backend-sampling`:** not an upstream issue. The crash we saw was ours (patch 0025) and
  is fixed in 0026; upstream `8d60873` ran the same test without a crash. Details in [`HISTORY.md`](HISTORY.md).
- **FP8 KV cache on Vulkan** aborts at load (#32315, open, no PR): `SET_ROWS` into an `f8_e4m3` cache view is not
  supported. A first fix would make `supports_op` refuse it cleanly (as the reporter asks); a real fix adds an
  f8 `set_rows` shader. Not started.

## How the rebase check was done

```bash
git -C llama.cpp fetch origin master                      # 8c9895f
git worktree add --detach /tmp/rebase origin/master
cd /tmp/rebase && git am --3way /path/to/patches/*.patch   # stops at 0001 (src/models/inkling2.cpp)
git log --oneline 8d60873..origin/master -- ggml/src/ggml-vulkan src/models/inkling2.cpp src/llama-graph.cpp common/sampling.cpp
```
