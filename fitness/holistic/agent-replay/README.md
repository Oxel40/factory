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
```

Output goes to `~/.cache/factory/agent-replay/`, never into the tree. The engine paths are at the
top of `bench.py` (`STRATA_ROOTS`, `LLAMA_SERVERS`). A replay stops after 40 minutes
(`REPLAY_BUDGET_S`) and is then marked truncated. One config takes 8-15 minutes on Strata.

## Baselines, 2026-12-01

Raw rows: `results-2026-12-01/`. Engines:

| Config | Engine | Settings |
|---|---|---|
| S-old | Strata CLI 0.2.15, engine 0.1.61 (the factory's brain) | production profile: `--spec 4 --spec-min-p 0.5 --mtp`, int8 KV, expert cache auto |
| S-new | Strata main 8db8753d5 (engine 0.1.70, gfx1101) | same profile; drafting `auto` picks DFlash2 |
| S-new-mtp / -dflash2 / -off | same | drafting MTP / DFlash2 / none (`--spec 2`, the minimum a native pack takes) |
| L-old, L-new | llama.cpp 19bc41dbb / c8476ae54 (HIP gfx1101) | defaults: `-c 131072 -np 1`, `--fit` places the experts |
| L-new-tuned | llama.cpp c8476ae54 | `--cache-ram 0 -ctk q8_0 -ctv q8_0 -fa on -ub 2048 -b 2048` |

Replay (normalized s: lower is better):

| Config | Turns | Prefill s | Prefill tok/s | Decode tok/s | Normalized s |
|---|---|---|---|---|---|
| S-new-mtp | 20 | 84 | 1,172 | 56.6 | **173** |
| S-new (DFlash2), 3 runs | 20 | 85-89 | 1,113-1,158 | 56.5-57.4 | 173-176 |
| S-new-off | 20 | 84 | 1,174 | 44.8 | 196 |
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

## Lessons for the runtime

- **Never let the experts depend on the page cache.** The model is larger than RAM. Strata reads
  the PLE shard (28.8 GB, a few rows per token) with direct I/O and holds the experts it needs in
  its own memory; llama.cpp's mmap of everything is what thrashed.
- **RAM is the budget.** An 8 GB cache beside the weights was enough to tip llama.cpp over. Count
  every host buffer against the experts.
- **Small appends must be fast.** The median turn appends 408 tokens to a 74k prefix: chunked
  prefill and prefix reuse (M7) must not fall back to a slow path for small batches.
- **Speculation (M8) is worth ~25%** and the MTP head is enough; DFlash2 gains nothing here.
