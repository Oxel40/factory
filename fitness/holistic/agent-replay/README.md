# Agent replay: engine baselines on the factory host

How fast an engine serves **the factory's own agents**, and the measured baselines of Strata and
llama.cpp on this host (2026-12-01). It is a human measuring instrument, like `../m3/`: agents
read it and never run or change it.

## Why replay, not tok/s

Synthetic tok/s at 4k/32k/120k (`docs/ROADMAP.md`, tier 3) misses what the brain's time goes to.
`prodstats.py` fits the factory's agent turns of a week (15,014 turns, 92 hours, to 2026-12-01):

- 97.5% of input tokens are prompt-cache hits. A median turn is 408 new tokens on top of 74k
  cached ones, and writes 400.
- At 64k+ context (two thirds of turns) 87% of the time is decode (~48 tok/s), 9% prefill
  (~440 tok/s on the small appends).

So an engine is judged on decode at long context and on how cheaply it reuses and extends a long
cached prefix, including small appends of 400-1,000 tokens.

## The metric

`bench.py replay` replays a recorded factory session turn by turn: the real history
(teacher-forced: the recorded assistant turns, not the engine's own), the real 7 tool schemas,
prefix cache on, each turn's recorded output length (64 to 512 tokens), sampled like production
(temperature 1.0, top-p 0.95, top-k 20). It reports prefill seconds, decode tok/s, and the total.
Sampled outputs end at different lengths, so compare **normalized s** = prefill s + 5,000 tokens at
the run's decode rate.

**Reference session:** T-101's builder session up to its first compaction: 43 messages, 20
assistant turns, context 17k to 99k, 99k new and 1.23M cached prompt tokens. It is
`/home/erik/.local/share/factory/reference/agent-replay/session.json`, outside the repository
(it holds agent transcripts). Check it with `sha256sum -c SHA256SUMS` in that folder; the file's
sha256 is `f6a90fb2ca43ebf1b66600d877b4e19970936e447be03da9eb3fc1471afd4506`. `bench.py freeze
--session <pi session>.jsonl` makes a new one.

`bench.py speed` adds the synthetic cells: 100-token, 4k and 32k prompts with no cache, 256-400
tokens out, greedy and sampled.

## Running it

Pause the factory (`touch ~/.local/state/factory/stop`, wait for "factory loop stopped"), stop
the factory's Strata (two engines do not fit in memory), then:

```sh
fitness/holistic/agent-replay/run_all.sh S-new-mtp L-new-tuned     # configs.json names
fitness/holistic/agent-replay/bench.py summary                      # markdown tables
fitness/holistic/agent-replay/bench.py replay --config S-new-mtp-capture   # prompts for quality.py
fitness/holistic/agent-replay/quality.py run exact default          # teacher-forced log-probs
fitness/holistic/agent-replay/quality.py compare exact default      # KL, top-1, perplexity, repeatability
```

Output goes to `~/.cache/factory/agent-replay/`, never into the tree. The engine paths are at the
top of `bench.py` (`STRATA_ROOTS`, `LLAMA_SERVERS`). A replay stops after 40 minutes
(`REPLAY_BUDGET_S`) and is then marked truncated. One config takes 8-15 minutes on Strata.

## Baselines, 2026-12-01

Raw rows: `results-2026-12-01/`. Engines:

| Config | Engine | Settings |
|---|---|---|
| S-old | Strata CLI 0.2.15, engine 0.1.61 (the factory's brain until 2026-12-01) | production profile: `--spec 4 --spec-min-p 0.5 --mtp`, int8 KV, expert cache auto |
| S-new | Strata main 8db8753d5 (engine 0.1.70, gfx1101) | same profile; drafting `auto` picks DFlash2 |
| S-new-mtp / -dflash2 / -off | same | drafting MTP / DFlash2 / none (`--spec 2`, the minimum a native pack takes) |
| S-new-fp16kv | same | S-new-mtp with `--kv fp16` (setup writes `int8` into the profile; the engine's own default is fp16) |
| S-new-exact | same | S-new-mtp with Strata's reproducible setup (`DETAILS.md`, `tools/quant_quality.py`): `--kv fp16 --pcie-frac 0 --adapt-every 100000 --adapt-swaps 0 --expert-cache 2800`, `STRATA_PREFILL_CPU_SHARE=0 STRATA_ROUTE_TAIL_SKIP=0 STRATA_IQ_MT_MIN=1` |
| L-old, L-new | llama.cpp 19bc41dbb / c8476ae54 (HIP gfx1101) | defaults: `-c 131072 -np 1`, `--fit` places the experts |
| L-new-tuned | llama.cpp c8476ae54 | `--cache-ram 0 -ctk q8_0 -ctv q8_0 -fa on -ub 2048 -b 2048` |

Replay (normalized s: lower is better):

| Config | Turns | Prefill s | Prefill tok/s | Decode tok/s | Normalized s |
|---|---|---|---|---|---|
| S-new-mtp | 20 | 84 | 1,172 | 56.6 | **173** |
| S-new (DFlash2), 3 runs | 20 | 85-89 | 1,113-1,158 | 56.5-57.4 | 173-176 |
| S-new-off | 20 | 84 | 1,174 | 44.8 | 196 |
| S-new-fp16kv | 20 | 100 | 990 | 53.7 | 193 |
| S-new-exact | 20 | 110 | 900 | 40.9 | 232 |
| S-old | 20 | 199 | 498 | 47.3 | 305 |
| L-new-tuned | 20 | 236 | 419 | 17.4 | 524 |
| L-new | 12 of 20 | 1,759 | 44 | 2.6 | stopped after 49 min |
| L-old | 12 of 20 | 1,106 | 70 | 1.3 | stopped after 42 min |

Synthetic cells (decode tok/s greedy, prefill tok/s at 4k / 32k):

| Config | Decode short | Decode 4k | Decode 32k | Prefill 4k | Prefill 32k |
|---|---|---|---|---|---|
| S-new-mtp | 59.1 | 61.7 | 65.8 | 1,027 | 1,525 |
| S-new (DFlash2) | 60.8 | 56.5 | 60.6 | 1,048 | 1,487 |
| S-new-off | 48.1 | 44.5 | 46.1 | 1,057 | 1,519 |
| S-new-fp16kv | 57.4 | 60.4 | 59.6 | 921 | 1,244 |
| S-new-exact | 41.4 | 46.1 | 43.8 | 924 | 1,143 |
| S-old | 51.7 | 49.2 | 52.5 | 555 | 585 |
| L-new-tuned | 20.4 | 19.8 | 18.7 | 566 | 576 |
| L-new | 20.4 | 20.2 | 19.1 | 274 | 286 |

S-old's replay decode (47.3 tok/s) matches production's fitted ~48 tok/s, so the replay is
representative.

## Findings

1. **Strata is 3x llama.cpp here** on decode (57 vs 17-20 tok/s), and the replay takes a third of
   the time even against tuned llama.cpp.
2. **llama.cpp's defaults collapse in agent use.** It memory-maps both shards (83.6 GB) and
   relies on the page cache, with 61 GB of RAM. Its host prompt cache (`--cache-ram`, 8 GB by
   default) took the rest: by turn 9 the expert pages faulted in from the SATA SSD at ~50 MB/s
   random reads, decode fell to 0.3-3 tok/s and one turn took 19 minutes. The synthetic cells
   (one fresh prompt each) never show it.
3. **Tuning llama.cpp fixes the collapse, not the gap.** `--cache-ram 0` keeps the working set in
   RAM; `-ub 2048` doubles prefill (its op offload uploads the CPU experts once per micro-batch).
   `--spec-type ngram-mod` drafted poorly (17-41% accepted, no speed-up) and hung a 4k request
   at 750% CPU for 40 minutes.
4. **Upgrading the brain to Strata main would cut agent time 43%** (305 to 173 normalized s):
   prefill doubles (498 to 1,170 tok/s, also on small appends) and decode rises 47 to 57 tok/s.
5. **Speculation is worth ~25% of decode** (45 to 57 tok/s). MTP and DFlash2 tie on this host.
6. **Strata's tuner** (`strata tune auto --use coding`, quick) kept the defaults: its one try
   (more KV in VRAM) was +1.3% against 2.1% noise. The thorough mode (up to 2 hours) was not run.
7. **Noise:** three identical DFlash2 runs spread 173-176 normalized s (2%).

## Do Strata's defaults degrade the model? (2026-12-01)

A claim goes around that Strata's defaults "lobotomize" the model: faster, but worse and not
deterministic. What the defaults do on this host (Strata main, gfx1101), from its source and docs:

- **Route tail skip** (drop low-ranked experts that are not cached) was the one lossy speed-up:
  on by default for CUDA and gfx12 from engine 0.1.42/0.1.43 (+13-16% decode, KL 0.003-0.013),
  off by default since CLI 0.2.17. It was never on for this gfx1101 card, in production or main.
- **Speculation is lossless**: a draft token is kept only if it equals the target's own sample
  (greedy or the same seeded draw). Rejection sampling (`STRATA_SPEC_PROB=1`) is opt-in.
- **Weights are the GGUF's own** (the pack converts nothing); the thinking budget (12,288 of
  16,384) was hit by 9 of 21,716 production requests.
- **Lossy by default:** int8 K/V (setup writes it; fp16 is the engine's default).
  **Non-reproducible by default:** the CPU's share of prompt experts, the PCIe share, the
  adaptive expert tier, suffix drafting and the verify window's width change the rounding.

`quality.py` measures it on the replay's own text: the 20 prompts the server sent the engine
(captured with `S-new-mtp-capture`), read teacher-forced through the verify windows with each
arm's settings, logging every position's 64 most likely next tokens (21,946 positions, 17k-99k
context). Reference: `exact` (the reproducible setup). Rows: `results-2026-12-01/quality.txt`.

| Arm | Top-1 vs exact | Mean KL vs exact | Text perplexity vs exact (95% CI) | Same prompt 3x in one server | Fresh server, same requests |
|---|---|---|---|---|---|
| exact (repeat run) | 100% | 0 | 0 | 1 answer | identical, bit for bit |
| default (S-new) | 80.3% | 0.30 | +0.9% (-1.5% to +3.9%) | 3 different answers | identical, bit for bit |
| default, fp16 K/V | 81.0% | 0.28 | -0.5% (-2.8% to +2.4%) | 3 different answers | - |
| S-old (production 0.1.61) | 78.5% | 0.36 | +2.1% (-1.7% to +7.1%) | 3 different answers | - |

8. **No default degrades the model measurably.** Each arm assigns the real text the same
   likelihood within noise (paired bootstrap over the 20 requests; no interval excludes 0).
9. **But every change of arithmetic moves the answer a lot on this model.** Any two different
   setups are equally far apart (KL 0.28-0.36 pairwise, the exact one included), the large
   differences go both ways (where KL > 2, default was the better predictor 405 times, exact
   317), and they grow with uncertainty: KL 0.07 where the top token has p > 0.9, 0.65 where it
   has p < 0.1. The first ~40 positions of each request (the agent's own confident text) agree
   99%; tool output does not. This is chaos, not damage: at 17k-99k context, small rounding
   differences in the recurrent state and the expert routing compound. Strata's own IQ3_S-vs-Q8_0
   figure (KL 0.144, `QUANTS.md`) is from short contexts and is not comparable.
10. **Determinism:** with the defaults, a fresh server given the same requests repeats every
    answer bit for bit, but the same prompt sent again to a running server gets a different
    answer, greedy included. The exact setup repeats both ways.
11. **The exact setup costs 34%** (232 vs 173 normalized s: decode 57 to 41 tok/s, prefill 1,172
    to 900 tok/s) and leaves 190 MiB of VRAM (Strata warns: LOW). fp16 K/V alone costs 12% (193 s)
    for no measurable gain. **Keep the defaults** (with MTP); use the exact setup only where
    reproducible output is the point, such as golden files for the runtime's tests.

12. **The brain now runs S-new-mtp** (2026-12-01, 13:27 UTC): Strata main with setup's args,
    `"drafting": "mtp"`, lazy load and a 600 s idle unload. Strata's thorough tune
    (`strata tune auto --mode thorough --use coding --allow-small-differences`) found nothing above
    its +3% bar: more KV in VRAM (`--kv-resident 65536`) +1.7%, `--kv-grow` +2.4%, faster expert
    forgetting (`--adapt-decay 0.9`) +2.0%, a 3-token speculative window -2.0%.
13. **`--kv-grow` crashes the engine on this card.** It grows the KV through HIP virtual memory
    management; in 2 of its 3 tune runs the GPU hit "Memory access fault ... Page not present"
    (kernel: amdgpu gfxhub page fault) within 30 s and the engine aborted. Every such fault since
    2026-11-25 (Nov 28, Dec 1 06:21 and 06:46, which requeued T-102 twice) came from an engine with
    `--kv-grow`, which the old brain's profile had; main's setup leaves it out, and main ran for
    hours today without one. Never turn it on here.

## Lessons for the runtime

- **Never let the experts depend on the page cache.** The model is larger than RAM. Strata reads
  the PLE shard (28.8 GB, a few rows per token) with direct I/O and holds the experts it needs in
  its own memory; llama.cpp's mmap of everything is what thrashed.
- **RAM is the budget.** An 8 GB cache beside the weights was enough to tip llama.cpp over. Count
  every host buffer against the experts.
- **Small appends must be fast.** The median turn appends 408 tokens to a 74k prefix: chunked
  prefill and prefix reuse (M7) must not fall back to a slow path for small batches.
- **Speculation (M8) is worth ~25%** and the MTP head is enough; DFlash2 gains nothing here.
- **Remapping memory the GPU reads is fragile.** Strata's `--kv-grow` (HIP VMM) faulted the GPU on
  this card; size the KV once at load.
- **Golden logits need a fixed arithmetic order.** On this model at long context, any change of
  kernel, chunking or offload moves the next-token distribution by KL ~0.3 with no loss of
  quality. Compare against a reference by perplexity on real text, and only expect bit-exact
  agreement with the same setup.
