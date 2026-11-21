# Retro — T-054 Fuzz the GGUF parser (attempt 20261121T070830Z)

## Outcome

Approved in 2 rounds (1 REVISE): the `zig build fuzz` step, `src/gguf/fuzz.zig` and its five
`std.testing.fuzz` tests landed, acceptance item 2 holds (deleting `Cursor.view`'s bounds check
makes the fuzz step crash all five tests), and edge coverage went 162/13922 (1.16%) → 637/13929
(4.57%) cold. Round 1's diff passed **every** gate — `fuzz_ok` 1, `tests` 237, `mutation_ok` 1 with
0 mutants planted — while its corpus was unusable: `Smith` replays a `.corpus` entry as its own
encoding, so the raw seed file reached the parsers as `bytes[4..]`, its magic cut off, and 23 of the
file's 32 asserts could never fire. Round 1's implementer was also killed by the stall watchdog
before writing its report.

## What went well

- The round-1 evaluator found the real defect and *measured* it (a counter in every helper's success
  branch: 0 hits under `zig build test` and under 250,167 generated inputs; `file parse failed
  err=InvalidMagic len=640`), then prescribed the encoding fix, the per-unit corpus slices and the
  reach counters — all three were implemented and are pinned by their own plants.
- The evaluator hand-planted 9 mutants where the tool planted none (9/9 killed), including the
  corpus-encoding regression itself and the swapped corpus entries, and identified one genuinely
  equivalent mutant (`.little` → `.big` on the length prefix, clamped by `sliceWeightedWithHash`)
  instead of claiming it.
- Plan §2's other Zig claims were measured in a scratch copy and held: no `.fuzz = true` (it
  segfaults the probe in `fuzzer_new_input`), `.use_llvm = true` only, the container-scope slice
  restriction. Scope was exactly §3's three files, no product line touched.

## What went wrong

- **The plan's one load-bearing claim about the harness was never tested.** §2 asserted the seed file
  "is the corpus of **all five** tests" and §7's table claimed each test fails when a guard is
  removed. The planner read `Smith.zig` 560–700 (the corpus path is there) and ran `zig build fuzz
  --fuzz=50K` in its scratch tree, then quoted only `Runs: 250,978` and exit 0 — the same log
  printed `Coverage: 0/13919 -> 166/13919 (1.19%)`. *Why no signal stopped it:* for a fuzz round the
  plan (and every gate) treats "no crash" as the property, and `Coverage:` is in the log, not in
  `summary.json`, so no metric and no prediction key carries it. The implementer copied §4.6's
  `.corpus = &.{seed.bytes[0..seed.len]}` verbatim, as it should have.
- **The plan cited appendices it never wrote.** 8 mentions of "Appendix A"/"Appendix B" (§3's line
  counts, §6 steps 1 and 3, §7's line column) and the file ends at §9: the planner built the whole
  validated `fuzz.zig` in `$TMPDIR` (13,846 bytes) and dropped it when writing §1–§9 in one heredoc,
  finishing normally rather than being stopped. So §6.1 was unexecutable and the implementer wrote
  411 lines from §4's signatures instead of pasting a measured file. The existing self-check only
  covers `§N` citations, not named appendices.
- **Round 1's implementer lost its report to the stall watchdog.** Its diff was complete at 08:11; it
  then ran `zig build fuzz` (LLVM rebuild), `fitness/run.sh` and a mutation run — worktree unchanged
  for ~15 min → status 3 at STALL_S=900 at 08:27. The evaluator still judged the diff, but the round
  lost the implementer's measurements and plants, and round 2 had to reconstruct what round 1 did.
  Same class as T-040 and T-022; `DONE_GRACE_S` forbids the other fix (writing the report early).
- `no-surviving-mutants` passed with 0 planted by construction (every changed `src/` line is in a test
  block, a `comptime` block or a `/// Test helper` body), and `factory/lessons.md` told the evaluator
  the tool "plants only in the `src/` lines the task changed" — stale since `fitness/mutate.sh`
  covered `tests/` outside test blocks and `golden-byte`.

## Changes made

| File | Change | Failure it prevents |
| --- | --- | --- |
| `factory/lessons.md` | The T-030 harness lesson became "no harness proves anything until an input is shown *reaching* what it guards", and now covers generative/fuzz inputs: `Smith` replays a `.corpus` entry as its own encoding (first 4 bytes a little-endian payload length), so a raw file entry arrives as `bytes[4..]`; `fuzz_ok`/`tests`/`mutation_ok` all pass at 1.19% edge coverage with 23 of 32 asserts unreachable; §8 must paste the `Coverage:` line, §Tests pins each unit with a counter asserted `> 0`, one corpus entry shaped per unit | T-054 round 1: a green fuzz round whose every input was rejected at byte 0 |
| `factory/lessons.md` | Evaluator's mutation lesson corrected to what `fitness/mutate.sh` does now (changed `src/` **and** `tests/` lines outside test blocks, `comptime` blocks and `/// Test helper` bodies, plus `golden-byte`), and names what only hand plants reach | A stale plumbing lesson (the guidance's own failure mode); an evaluator trusting a vacuous `no-surviving-mutants` pass on a test-only diff |
| `factory/lessons.md` | Pruned/merged illustrative detail (T-004's `row_bytes(.q4_k, …)`, T-037's three wrong Checks numbers, T-036's phantom paths, the `tensor_type_id_max` and `info.offset` specifics) and re-wrapped paragraphs | Line budget: the file is 147 lines, inside the 150-line cap |
| `factory/agents/planner.md` (Guidance) | The "read the disk before you stop" check now includes named appendices: `grep -c 'Appendix' plan.md` vs `grep -cE '^#+ .*Appendix' plan.md`, with T-054's 8 dangling cites and the 411-lines-instead-of-265 cost | §6 steps that order the implementer to paste a file that is not in the plan |
| `factory/agents/retro.md` (Guidance) | New bullet: on a round that adds a harness, read the log for what the inputs *reached* before treating a green gate table as a pass; propose a gate only once the analyzer measures the number | A future retro signing off another all-green, reaches-nothing harness round |
| `fitness/manifest.json` (ratchet) | `allocation-failure-tests`: `no_increase` → `<= 0` (measured 0 in both rounds and in `fitness/history.jsonl`; the manifest invited this once the count hit 0, and `ratchet.sh` allows this exact op change) | Nothing this run — the ratchet's routine work; removes the temporal dependency, so a fresh baseline can never re-admit an untested allocating file |

## Proposals

1. **Analyzer feature: fuzz coverage as a metric, then a gate.** `fitness/run.sh` already reads the
   `zig build fuzz` log for `Runs:`/crashes; have it also parse `Coverage: <covered>/<total>` into
   `fuzz_edges` (null until the step exists), and gate it `no_decrease` once it has a merged baseline
   (162 at T-054 round 1, 637 after the fix, both cold). This is the only mechanical signal that a
   fuzz corpus reaches its unit; `fuzz_tests` counts declarations and `fuzz_ok` only "no crash". Ask:
   accept that `Runs:` in a log is cumulative over the cached corpus, so the edges are the stable
   number — the implementer's 695 vs the evaluator's cold 637 is that difference.
2. **Orchestrator: stop measuring an implementer's stall by the worktree diff.** `factory/lib.sh`
   stalls a session whose *diff* is unchanged for `STALL_S` (900 s), so an implementer that finishes
   its code early and then verifies — `zig build fuzz` with `.use_llvm = true` rebuilds the test
   artifact with LLVM, and a mutation run is ~500 s — is killed without its `round-N/implementer.md`
   (T-054 round 1: diff done at 08:11, killed 08:27, 3858 s; T-040's four status-2 runs; T-022).
   Key the stall off the session's last tool call, or don't stall while the agent has a running child
   process; `DONE_GRACE_S` rules out the alternative of writing the report early.
3. **Backlog (small):** a fuzz target for the *writer* — `src/gguf/builder.zig` round-tripped through
   `gguf_file.parse` under `std.testing.fuzz` — now that the parser has five fuzz tests and a corpus
   the writer can seed. It is a separate task from T-054 and touches a hotspot file's users, not the
   hotspot itself (`factory/hotspots.sh` shows no coupling behind this task's trouble: it added
   `src/gguf/fuzz.zig` and touched `build.zig`/`src/gguf.zig` only).
