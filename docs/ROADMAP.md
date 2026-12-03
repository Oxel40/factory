# Roadmap: a hypertuned LLM runtime for one machine

**Goal:** a Zig runtime, built by the factory, that runs Qwen3.8-Flash-Next (`qwen4exp`) on the
factory host at about 120k context, as fast as possible. **Strata** (on the same host) is the
reference for both correctness and speed. The end state is that the factory runs on the
runtime it built.

Scope stays small: text only (no vision), MTP speculation late, one model, one machine.

## The machine

| Part | What it is | Ceiling that matters |
|---|---|---|
| CPU | Ryzen 7 7700X, Zen 4, 8 cores / 16 threads, AVX-512 (F, BW, VL, VNNI, BF16, VBMI) | L2 1 MiB/core, L3 32 MiB |
| RAM | 64 GB DDR5 | ~60 GB/s (to be measured) |
| GPU | Radeon RX 7800 XT, RDNA3 (Navi 32, gfx1101), 16 GB | ~620 GB/s VRAM (to be measured) |
| Link | PCIe 4.0 x16 | ~25 GB/s (to be measured) |
| Disk | model on a SATA SSD (Samsung 870 EVO) | ~0.5 GB/s; NVMe later |

The model is 83.6 GB, more than RAM and VRAM together, so where each weight lives is the core
design problem: hot weights in VRAM, all experts in RAM, the n-gram table on disk.

## The model (from the GGUF metadata)

`/home/erik/Documents/gits/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf`

- **48 blocks**, hidden size 2560, vocabulary 248,320, trained context 262,144.
- **Mixers:** 36 Gated DeltaNet (linear attention) layers and 12 full-attention layers, every
  4th (`full_attention_interval = 4`).
  - DeltaNet: conv kernel 4, state 128, 16 groups, 48 heads (`time_step_rank`), inner size 6144.
  - Attention: 24 query heads and 2 KV heads of dim 256, q/k RMSNorm, an output gate, partial
    mRoPE (64 rotary dims, sections 11/11/10, base 1e7), and sparse attention (QSA): an
    **indexer** (4 heads of dim 128) scores blocks of 4 tokens (`compress_ratios`) and keeps the
    top 2048 tokens. The KV cache is not compressed. QSA keeps `min(n_kv, top_k + ratio - 1)`
    tokens (Strata's `qwen4exp.cpp:682`), so below about 2050 tokens it equals dense attention.
- **MoE in every block:** 512 experts, 10 used, expert size 640, a shared expert of 640, and a
  BF16 router.
- **Hyper-connections:** 4 residual streams, low rank 320, around both the mixer and the FFN.
- **PLE:** a hashed 3-gram per-layer embedding (8 heads per n-gram, 16 hash tables of ~20M
  rows, 160 dims) injected at layer 1. It is the 28.8 GB second shard; a token reads a few rows.
- **Weights:** 13 formats, mixed per tensor: F32, F16, BF16, Q8_0, Q2_0, Q4_K, Q5_K, Q6_K,
  IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S. See `docs/GGUF.md`.

**Strata today** (measured 2026-12-01, `fitness/holistic/agent-replay/`): the factory's old brain
(engine 0.1.61) decodes ~47-52 tok/s and prefills ~500-585 tok/s; Strata main (0.1.70), the brain
since 2026-12-01 (MTP drafting, no `--kv-grow`), decodes 57-66 tok/s and prefills 1,000-1,500 tok/s, from 4k to 99k context. It keeps an expert cache
filling VRAM (~4,000-4,500 experts, 72-78% hit rate), computes the other experts on the CPU in
parallel, reads the PLE shard with direct I/O, and drafts with the MTP head (~25% of its decode
speed). llama.cpp on this host reaches 17-20 tok/s decode and ~570 tok/s prefill when tuned, and
collapses to under 3 tok/s in agent use with its defaults: it memory-maps a model larger than RAM
and the page cache thrashes. Its source, with the
ggml it builds on (MIT), is at `/home/erik/Documents/gits/Strata`: a functional and
performance reference to read and port from, never a dependency.

## How we build it

1. **Correct first, then fast, always measured.** Every op gets a plain scalar reference
   implementation, tested against golden data from Strata's ggml. Optimized variants are tested
   against the reference implementation (a gate) and benchmarked (the score).
2. **Speed as a fraction of the hardware ceiling.** A kernel benchmark reports the fraction of
   the relevant roofline it reaches (for example, matvec bytes moved per second over the
   measured DDR5 bandwidth). That stays stable across runs, and it shows the headroom left.
3. **One task, one thing:** one op, one format or one kernel variant, with a template to copy.
4. **GPU kernels in Zig,** compiled for `amdgcn-amd-amdhsa` (gfx1101) and launched through the
   HIP runtime, behind a small backend interface. That interface leaves room for a Vulkan
   backend later, and the two can then compete on the same fitness functions.

## Milestones

Each milestone ends with a holistic fitness function that shows it is done.
"Ours" are prerequisites the humans build, because agents may not change `fitness/`.

| # | Milestone | Done when | Ours first |
|---|---|---|---|
| M0 | **GGUF loading**: cursor, header, metadata, tensor infos, file, shards and mmap, model config, `inspect` CLI | `app inspect` on the real model matches this page | - |
| M1 | **Quant formats**: dequantize each of the 13 formats to f32 | every format bit-exact against golden blocks | golden generator |
| M2 | **CPU reference ops**: RMSNorm, quantized matvec, SwiGLU, mRoPE, router top-k, causal conv1d, DeltaNet step, gated dense attention, hyper-connections, PLE row lookup | every op matches its golden output | per-op goldens |
| M3 | **First token**: each layer type assembled, a full forward pass for one token on the CPU | logits match Strata within tolerance | per-layer goldens, exclusive window |
| M4 | **Generation**: KV and DeltaNet state, greedy sampling, BPE tokenizer, chat template, CLI chat | the same greedy continuation as the M4 reference (T-144 to T-155) | M4 reference capture |
| M5 | **CPU speed**: AVX-512/VNNI matvec per format, static thread pool, parallel experts, batched prefill | CPU decode tok/s trend; kernels near the DDR5 roofline | bench harness, roofline measurement |
| M6 | **GPU**: HIP bring-up from Zig, kernels per format, attention and DeltaNet on the GPU, VRAM expert cache with CPU experts in parallel | decode tok/s versus Strata | Zig→amdgcn feasibility spike, VRAM budget |
| M7 | **Long context**: the QSA indexer and block selection (exact dense attention covers contexts below ~2050 tokens until then), int8 KV, chunked prefill, context reuse | decode and prefill at 120k | - |
| M8 | **Speculation**: MTP draft, verifying several tokens in one pass, prompt lookup | tokens per pass versus Strata | - |
| M9 | **Serve and dogfood**: OpenAI-compatible server, then the factory runs on it | the factory's own metrics hold on its own runtime | promotion and rollback |

## Testing under contention

The factory's brain (Strata) and the runtime under test share one machine. The orchestrator
runs one step at a time, so whenever fitness runs, Strata is not generating: CPU, memory
bandwidth and GPU compute are free. What competes is **capacity**: a loaded Strata holds its
experts in RAM and fills VRAM with its expert cache. So tests come in three tiers:

| Tier | What | When | Budget |
|---|---|---|---|
| 1. Unit and golden tests | `zig build test`: tiny synthetic tensors and checked-in golden blocks | every round (triggered) | trivial |
| 2. Micro-benchmarks | `zig build bench`: one kernel at a time on synthetic weights, median of N, reported as roofline fraction | every round (triggered) | RAM ≤ 4 GB, VRAM ≤ the reserve Strata leaves (`--vram-reserve-mib`), ≤ 60 s |
| 3. Holistic runs | the real model end to end: logits parity, tok/s at 4k/32k/120k, memory, side by side with Strata; once it serves chat, the agent replay (`fitness/holistic/agent-replay/`) | in an **exclusive window**: every N merges or when idle | the whole machine |

**The exclusive window** runs inside the outer loop, between iterations, so it never overlaps
a task. It asks Strata to unload (`POST /unload?wait=1`), runs the holistic suite, records the
results in `fitness/holistic.jsonl`, and lets Strata reload on the next agent request (about 2
minutes). Holistic results are **continual** fitness functions: they don't gate a single task,
but a regression beyond the noise becomes a task or a question automatically, naming the
commits in between.

## Dogfooding

Only one engine fits in RAM at a time, so dogfooding swaps the whole factory over, not one role.

- **Stable channel:** the factory's brain runs a *promoted* build, never `main`. A build is
  promoted in the exclusive window when it matches Strata's quality (top-1 agreement and KL on
  a fixed prompt set) and is at least as fast as the current brain. The previous build is kept
  for rollback.
- **The ultimate fitness function:** when the factory runs on its own runtime, its own metrics
  (approval rate, rounds to approval, stalls) must hold. If they degrade over the next tasks,
  it rolls back to the previous brain (Strata at first) and asks us.

## Human work queue

Prerequisites the factory may not build on its own today, because they are the measuring
instrument or the orchestrator, or because they are open-ended. In order of need:

| # | Item | Needed by | Notes |
|---|---|---|---|
| 1 | Golden data generator (ggml dumps of quant blocks, op outputs, per-layer activations) | M1 | Quant blocks done (T-027, factory-built in `tests/golden/`, every value from Strata's ggml). `tests/golden/gen/run.sh` reproduces them byte for byte with `-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off` and refuses a target that defines a wider SIMD macro than `__SSE2__`, so ggml takes its SSE2 paths on any x86-64 host (T-063). Op goldens (M2): RMSNorm, matvec, SwiGLU, mRoPE, router top-k and conv1d done; DeltaNet step, attention, hyper-connections and PLE rows queued (T-082 to T-089). Layer reference (M3) done 2026-11-26: `fitness/holistic/m3/` dumps llama.cpp's CPU `qwen4exp` graph (ggml pinned like the generator) for one token, layer by layer, outside the repository; `app forward --check` (T-099) compares the product with it. PLE injection and the glue ops of the layers are tested there |
| 2 | Zig → amdgcn (gfx1101) feasibility spike, loaded through HIP | M6 design | Done 2026-11-19: feasible with Zig alone (no C, no ROCm toolchain at build time). Code, findings and pitfalls in `docs/spikes/zig-amdgcn/` |
| 3 | Exclusive window in `factory/run.sh` (unload Strata, run the holistic suite) | M4 | Orchestrator code. Not M3: one token reads about 4 GB of weights and runs beside a loaded Strata in a capped scope (the M3 capture took 8 minutes that way). A whole prompt, and tok/s, need it |
| 4 | Bench harness: `bench_*` metrics in `fitness/run.sh`, roofline-fraction and noise-tolerant ops, ratchet rules for them | M5 | Measuring instrument |
| 5 | Measure the hardware ceilings (DDR5, VRAM, PCIe bandwidth) and fix them as constants | M5 | The factory may write the tool; humans confirm the numbers |
| 6 | Decide Strata's `--vram-reserve-mib` for tier-2 GPU benchmarks (suggested 1-2 GB, ~700 expert slots per GB) | M6 | |
| 7 | Mutation fitness function: `fitness/run.sh` applies a fixed set of operator and operand mutations to the lines a task changed, runs `zig build test` per mutant, and reports `mutants_planted`/`mutants_killed` | Done 2026-11-19 (advisory `mutation-score`), later a gate | Measuring instrument. Replaces the agents' self-reported mutation counts, which the T-008 planner fabricated. Done 2026-11-20: shift, shift-amount, mask, endian, `*`/`/` operators, private limits, a `guard-delete` that compiles, `tests/` harness code and golden byte flips; gated by `no-surviving-mutants`, with equivalents claimed in `tests/equivalent_mutants.jsonl` |
| 8 | Layering and cycle gate in the analyzer: imports flow `gguf → quant → ops → model → cli`, no cycles between areas, `src/` never imports `tests/` | before M2 adds `ops/` | Done 2026-11-20: `layering` and `no-import-cycles` gates, `listed-areas` advisory (`fitness/analyzer/src/layers.zig`) |
| 9 | `vacuous.zig` learns the fixed-length shape: `.len` of a `*const [N]T` compared with `N` (T-037 proposal 2) | now | Done 2026-11-20: the `fixed_length` shape |
| 10 | Allocation-failure and fuzz gates: every allocating function has a `std.testing.checkAllAllocationFailures` test, and the GGUF parser survives a fixed `zig build test --fuzz` budget with no panic | M2 | Done 2026-11-20 on our side: `allocation-failure-tests` (no_increase; tighten to <= 0 after T-053), `fuzz-tests-never-shrink`, and `fuzz` running `zig build fuzz --fuzz=50K`; the tests are T-053 and T-054 |
| 11 | `real-model-dequantize` holistic gate, on the pattern of `real-model-inspect`: `app dequantize` on the real model equals the golden values | when T-038 merges | Ours: `fitness/run.sh` and `fitness/holistic/` |
| 12 | Agent-replay holistic run: a recorded factory session replayed against the product's chat server, prefix cache on, normalized seconds versus Strata | M4 (chat), the dogfooding decision | Done 2026-12-01 for Strata and llama.cpp: `fitness/holistic/agent-replay/` (tool, reference session, baselines). The brain's time is 87% decode at 64k+ context with 97.5% of prompt tokens cached, so this, not synthetic tok/s, decides promotion |
| 13 | M4 reference: `fitness/holistic/m4/` captures llama.cpp's CPU graph (pinned as M3's) over a short prompt and its greedy continuation, one token per decode call so the DeltaNet runs its recurrent step as ours does, with every layer's residual, the routes and the logits per position; its README fixes the tolerance and states the KV cache precision | T-147, T-154 | Done 2026-12-03: 10 positions of "The capital of France is" and its greedy continuation (`fitness/holistic/m4/README.md`). The M3 reference was recaptured the same day with the same attention settings: the first one used flash attention and an F16 KV cache |

**Considered but deferred (2026-11-18):** two task fields that would let the factory build most
of the above itself. `scope:` would extend one task's allowed paths (never to `factory/*.sh`,
`fitness/` code or prompt contracts). `review: human` would make an approved task push its
branch and ask for review instead of merging, for changes to the protected parts.

## Open items

- Move the model to the NVMe drive (planned), then add a cold-start fitness function.
