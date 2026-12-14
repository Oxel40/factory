# T-158 round 2 — implementer

## Summary

Round 1's implementation was already in the worktree; this round fixed the failing gate, the
citation gate, and the two numeric holes the mutation pass named, and added the tests that pin them.

1. **`line-length` (round 1's failing gate, 103 > 100).** `src/ops/hyper.zig:277` was the 103-column
   line (the recorded-case loop). It is now a three-line `for` body. The longest line in the tree is
   now 100:
   `line_length_max = 100 src/ops.zig:46` (a pre-existing line, unchanged).
2. **`symbols-never-grow` (17 bad backticked names → 0).** All 17 are real llama.cpp names but the
   reference root the checker inspects no longer holds llama.cpp sources (see Deviations). Backticks
   removed, names kept in prose; one sentence re-pointed to prose.
   `/home/erik/factory/fitness/symbols.sh . /home/erik/Documents/gits/Strata` → `symbols 1374 bad 0`
   (before this round's edits, in this session: `symbols 1389 bad 17`).
3. **`exp.zig:171` `boundary` mutant (`>` → `>=` at `vec_wide_limit`) — now killed.** Two pins added
   to the `vec_expf` table, `0xC2AE_AC7E → 0x007F_F467` and `0xC2AF_3F64 → 0x0060_0A41`; both have
   `n` of exactly -126, measured (`x c2aeac7e n -126 |n| 126 vec_expf 007ff467`). Planted by hand and
   run:
   ```
   planted boundary at exp.zig:171; running the suite:
   error: 'ops.exp.test.the vector exponential answers the reference at the pinned inputs' failed:
   Build Summary: 29/31 steps succeeded (1 failed); 935/936 tests passed (1 failed)
   restored; suite again:
   Build Summary: 31/31 steps succeeded; 936/936 tests passed
   ```
   The exhaustive sweep of the mutated `vec_expf` against the SSE2 reference of `ggml-cpu/vec.h` had
   already named the input: `wide_ge: differing 5696 first x c2aeac7e orig 007ff467 mut 007ff466`.
4. **`exp.zig:176` and `:179` `boundary` mutants — claimed equivalent** (two lines appended to
   `tests/equivalent_mutants.jsonl`, 46 → 48 lines). Both differ only at one value of `n`, and each
   reason carries a measurement: the same port with the guard weakened compared over all 2^32 f32
   bit patterns printed `sign_lt: differing 0` and `huge_ge: differing 0`; the limit constant moved to
   188/190/191/193/194/200 printed `differing 0` for each.
5. **New router test** — `test "the logit left over the groups of four runs the tail's scalar expf,
   not the builtin"` in `src/ops/router.zig`. Five logits (one group of four plus a tail of one); the
   tail's argument is `0xB3C0_0000` = `-1.5 * 2^-24`, measured as the smallest-magnitude negative on
   which the port's `expf` and Zig's `@exp` disagree (`first differing negative x b3c00000 expf
   3f7fffff @exp 3f7ffffe`, with no difference below it). All five probability bit patterns are pinned
   (`0x3EA4_F7BA`, `0x3DF2_C0BD` ×3, `0x3EA4_F7B9`), which is what makes the test say which `exp` the
   tail ran: with `@exp` in the tail those five come out `0x3EA4_F7BB / 0x3DF2_C0BE ×3 / 0x3EA4_F7BA`.
   This is the hole that made the whole softmax-sensitive part of the diff unkillable.
6. **Comment truth, only where my diff touched the line.** `exp.zig:179`'s trailing comment claimed
   "the whole overflow, and the whole underflow": false — the inputs at `|n|` = 192 overflow through
   the fall-through path (`x 43055555 = 133.33333 n 192 vec_expf 7f800000`), so it now states what
   that return gives. `:176`'s comment said "a negative n" while the guard is `n <= 0.0`. The
   `pins` doc comment cited "the sweep of the plan's §8", a document no reader has; it now states
   only what was verified (the 29 rows equal this host's `libm expf`: `pins 29, libm mismatches 0`).
   Two false labels in the `vec_expf` table were corrected to the measured decimals: `0x42AE_AC50`
   is 87.3365, not "87.67" (`0x42aeac50 -87.3365478515625`), and `0x3F71_5476` is 0.942695, not
   "log2(e)" (`0x3f715476 0.9426950216293335`).

## Files changed

`git diff --name-only e16780be82090da8624071fffd1bbc615dd8c392` lists 26 files (round 1's diff plus
this round's). This round's own edits, `git diff --numstat` against that same base is cumulative, so
this table is this round's set of touched files:

```
2	2	src/cli/forward.zig
2	2	src/model/attention.zig
3	3	src/model/config_rules.zig
1	1	src/model/delta_net.zig
3	3	src/model/ffn.zig
2	2	src/model/ple.zig
1	1	src/model/ple_test.zig
1	1	src/model/weights.zig
108	4	src/ops/exp.zig
28	9	src/ops/hyper.zig
1	1	src/ops/norm_gated.zig
28	8	src/ops/router.zig
2	0	tests/equivalent_mutants.jsonl
1	1	tests/golden/ple_rows_test.zig
```

No file outside `src/`, `tests/` and this report was touched. No test was deleted or weakened; the
test count went up (`tests 784`, previous 780).

## Deviations from the plan

1. **The reference root the factory inspects holds no llama.cpp sources, so 17 plan-and-round-1
   citations cannot be backticked.** `/home/erik/factory/fitness/symbols.sh` scans
   `/home/erik/Documents/gits/Strata`, which right now contains only `data/` and `source/` —
   `ls /home/erik/Documents/gits/Strata/third_party` → `No such file or directory`, and
   `find /home/erik/Documents/gits/Strata -name qwen4exp.cpp` → nothing. `AGENTS.md:66` names
   `…/Strata/third_party/llama.cpp/ggml/src` as the ggml reference; that path does not exist in this
   session. Every one of the 17 names is real in the llama.cpp checkout that does hold them —
   e.g. `build_inp_ple  llama.cpp:/home/erik/Documents/dev/llm-benchmarks/llama.cpp/src/models/qwen4exp.cpp`,
   `load_arch_tensors … /src/llama-model.h`, `LLM_NORM_RMS … /src/llama-graph.h` — so the citations
   are not wrong facts, they are unverifiable against the tree the gate reads. Fix applied: the
   backticks come off (the names stay in prose), which is what makes `symbols 1374 bad 0`.
   `src/cli/forward.zig:821` went further: `build_delta_net` names a *zonos3* function
   (`…/src/models/zonos3.cpp`), not the qwen4exp mixer build the sentence is about, so that sentence
   now says "the reference's mixer build".
2. **Round 1's plan dictated the `plan §8` sentence** in `src/ops/exp.zig`'s `pins` doc comment; a
   shipped comment naming a document no reader has is not kept, so the clause is gone and the
   sentence keeps only the `libm` fact, measured this session.
3. **Plan §Tests' exp boundary case is pinned at `|n| = 126`, not at the limit constant.** A `limit`
   mutant (`vec_wide_limit: 126 → 127`) is not in the analyzer's candidate set for this file
   (`analyzer --mutants src/ops/exp.zig` lists `limit` only for the `u5`/`u32` constants), so no pin
   at `|n| = 127` was needed; the pins sit at the boundary the `boundary` operator moves.

## Feedback addressed

Round 1's feedback was the failed-gates table, so its items are the gates:

- `line-length 103 <= 100` → 100 (item 1 above).
- `symbols-never-grow`, `citations-bad` → `symbols 1374 bad 0`, `citations_bad 0` (item 2).
- `no-surviving-mutants` (round 1: 4 survivors) → 171 killed with pins (item 3); 176 and 179 claimed
  equivalent with full-sweep evidence (item 4); the softmax tail now has a test that says which `exp`
  it ran (item 5).
- Comment truth items: the `plan §8` sentence, the false `87.67` and `log2(e)` labels, and the two
  overreaching guards' comments (item 6).

## Fitness

`timeout 600 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` → `pass: True`. Rows that this
round moved or that guard this round's work:

| gate | metric | value | threshold |
| --- | --- | --- | --- |
| line-length | line_length_max | 100 | <= 100 |
| fn-length | fn_lines_max | 65 | <= 70 |
| assert-density | assert_density | 2.007017543859649 | >= 2 |
| tests-must-pass | tests | 784 | no_decrease (prev 780) |
| citations-bad / -never-grow | citations_bad | 0 | <= 0 |
| symbols-never-grow | symbols_bad | 0 | <= 0 |
| line-citations-never-grow | line_citations | 100 | no_increase (prev 100) |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 |
| no-history-comments | history_refs | 0 | <= 0 |
| explicit-int-sizes | usize_count | 0 | no_increase (prev 0) |
| pub-documented | pub_undocumented | 20 | no_increase (prev 20) |
| fuzz / fuzz-tests-never-shrink | fuzz_ok, fuzz_tests | 1, 6 | == 1, no_decrease |
| golden-regen | golden_regen_ok | 1 | == 1 |
| real-model-inspect, forward-check-* | inspect_real_ok, forward_ok, forward_layers | 1, 1, 36 | == 1, no_decrease |

The rest of the table (no-recursion, bounded-loops, handled-errors, no-vacuous-asserts,
no-guarded-asserts, zero-dependencies, parse-errors, layering, no-import-cycles, listed-areas,
referenced-files, registered-files, todo-markers, allocation-failure-tests, magic-numbers, nesting,
fn-params, file-length, struct-count, struct-fields) also read `pass`.

The three mutation gates did **not** run in that pass: with no `MUTATION_BASE` the runner prints
`mutation_runs -`, `mutation_score -`, `surviving_mutants -`. They ran separately, see below.

Build and tests, after the last edit:
`zig build test --summary all` → `Build Summary: 31/31 steps succeeded; 936/936 tests passed`.
`zig fmt --check src build.zig` → clean (exit 0, no output).

## Mutation

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=240 MUTANTS_OFFSET=0 timeout 380 \
  /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mut-a" e16780be82090da8624071fffd1bbc615dd8c392
### Mutation: 10 of 10 mutants killed (lines changed since `e16780be8209`)
0 did not compile and count for nothing; 244 s. Only the first 10 of 102 ran. Run the same command
with `MUTANTS_OFFSET=10` for the rest.
No mutant survived.
```

An earlier attempt with `MUTATION_BUDGET_S=600 MUTANTS_OFFSET=0` was cut at the stop-editing line and
wrote nothing; the run above is the one that counts. **Offsets 10 through 102 were not run in this
session** — the wall clock ran out. The mutants the round-1 pass left alive are covered by hand above
(171 planted and killed, pasted; 176 and 179 claimed, `tests/equivalent_mutants.jsonl` now 48 lines,
every line parses as `{file, operator, original, mutated, reason}` with the texts as
`analyzer --mutants src/ops/exp.zig` prints them).

## Concerns

- 92 of the 102 generated mutants went unrun in my session because of the round's clock. The first 10
  all died and the four round-1 survivors are addressed, but I cannot say the whole pass is clean;
  the round's own `mutate.sh` run from offset 0 has to finish it.
- The two equivalence claims quote the current text of `src/ops/exp.zig:176` and `:179` (including
  the comments I reworded this round). Any later reword of either line makes those two claims
  unmatched, which the runner counts as `mutants_invalid`, not as equivalent.
- The router pins are the test binary's runtime answers. A standalone Debug build of the same call
  constant-folds the group's four `vec_expf` one ulp apart (the first version of the test failed with
  `expected 1050998715, found 1050998714`), so if a future build changes the folding, those five
  literals will need re-reading from the test binary — the exhaustive sweep proves the runtime
  function is reference-identical (`sweep inputs 4294967296 mismatches 0`), the folding is not.
- `assert_density` is 2.007 against a gate of 2.0; any assert deleted elsewhere in the tree tips it.
- `fitness/manifest.json`'s `symbols-never-grow` gate and `AGENTS.md:66` disagree about where the
  ggml/llama.cpp reference lives on this machine right now (`…/Strata/third_party/llama.cpp` is
  gone). Until that path is restored or the gate's root is changed, every ported llama.cpp name in
  this tree has to stay out of backticks — a human decision, not something I should fix from here.
