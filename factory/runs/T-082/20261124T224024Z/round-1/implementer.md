# T-082 round 1 — implementer

## Summary

The fourth case kind of the second golden-op framing is in the tree: a generator
(`tests/golden/gen/gdn_step.c`) that builds the plain ggml graph of
`llm_build_delta_net_base::build_delta_net_autoregressive` and computes it on one thread, the
golden file `tests/golden/ops/gdn_step.bin` it wrote (1 589 376 bytes, two cases of
`op_id = 3`, `element_count = 99584`, `aux_count = 12`, `output_count = 99072`), a generated
README section, the framing's two raised count limits in `tests/golden/sample.zig`
(`op_element_count_max = 99_584`, `op_aux_count_max` unchanged at 512,
`op_output_count_max = 99_072`; `sample.zig:287`, `:292`, `:303`), and `tests/golden/gdn_step_test.zig` (593 lines, 12 test blocks,
71 `assert` and 41 `try expect`), which walks the two cases, pins every section range and
checksum, shows case 0's starting state all zeros and case 1's drawn, shows the recorded `q` and
`k` heads unit length and `v` not, re-derives the whole step in f32, and checks that value head
`h` reads recorded key head `h mod 2` and that the other key head is a different step.

The re-derivation measurements come out exactly as the plan's Appendix B constants record:

```
gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202
gdn_step case 1: 20918 of 99072 elements differ, worst 4096 ulps at 80049
```

The regenerated README's total line and the new byte budget agree: `the seven files of this
directory cost 2 084 336 bytes in all`, and `tests/golden/ops_test.zig` now
`assert(gdn_step_bin.len == 1_589_376)` with `op_file_bytes_max: u64 = 4_194_304` and
`fits_budget(4_194_303)` / `!fits_budget(4_194_304)`.

The mutation pass did not run this round — see `## Fitness` and `## Concerns`.

## Files changed

`git diff --numstat` (tracked) plus the two new files and the new golden:

```
1	0	build.zig
4	4	tests/golden/conv1d_test.zig
5	5	tests/golden/gen/router.c
12	11	tests/golden/gen/run.sh
15	14	tests/golden/mrope_test.zig
100	6	tests/golden/ops/README.md
34	16	tests/golden/ops_test.zig
6	6	tests/golden/router_test.zig
21	17	tests/golden/sample.zig
```

new: `tests/golden/gen/gdn_step.c` (502 lines), `tests/golden/gdn_step_test.zig` (593 lines),
`tests/golden/ops/gdn_step.bin` (1 589 376 bytes, md5 `c64aa0ece666cc0c045b883cf3f5c5e9` — the
same bytes across the two generator runs this round). `build.zig` adds one test module,
`.{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = false },`. No file under `src/`
changed; `zig fmt src build.zig` is a no-op on `src/`.

## Deviations from the plan

1. **Appendix B's `walk_all` asserted `counter == 1` for every refused walk.** With a two-case
   file, `gdn_step_bin[0 .. case_bytes*2 - 1]` reads one whole case and then refuses, while the
   input-section cut and the aux-section cut read none. `walk_all` now takes the expected count
   and the calls pass 1, 0 and 0.
2. **Appendix B's `[_]error{ ... }` array does not compile.** `zig ast-check` printed
   `error: expected 'an identifier', found 'error'` for `const walk_refused = [_]error{`. The
   three over-limit headers are now each walked in its own block, each
   `expectError(<same error as read_op_case>, walk.next())`.
3. **The "empty and over-large at once" header used `input_elements + 1`.** §7 requires an
   over-limit count written as a literal so a moved limit cannot move its input with it; that
   header is now `header_bytes(gdn_op_id, 99_585, 0, 99_072)`.
4. **§7's swapped-key-head test compares `o` only in Appendix B's fence.** The test now also
   re-derives the state block under both key-head selectors and asserts the recorded mapping
   reproduces it within `gdn_ulp_max` and that the swapped selector moves it beyond the bound.
5. **Appendix A's generator draws one stream per case; Appendix G's paragraph said the two cases
   "differ only in the starting state".** Those two contradict each other: with
   `rng_seed_stream(rng_seed + step_stream_base + index)` inside the case loop, the two cases
   differ in every operand. I first "fixed" the generator to share one draw between the cases,
   then reverted it: the plan's per-case streams are `ops_common.h`'s documented convention and
   the plan's measured Appendix B checksums (`file 1611768748236928866`, case 0
   `4347292151835290458 / 17477501570045302309 / 17454572458904762286`, case 1
   `1023390746090915823 / 15315034086238217227 / 17256858895895098954`) are the bytes that
   generator makes — the file in this tree reproduces all six. The printed paragraph was
   rewritten to the truth instead: "Each case draws its operands from a rng stream of its own --
   19 plus the seed for case 0 and 20 plus the seed for case 1, both after the earlier
   generators' streams -- so the two cases differ in every operand and not only in the starting
   state: case 0 starts from a state of all zeros and case 1 from a drawn one."
6. **The plan never mentions that raising `op_file_bytes_max` makes `tests/golden/gen/router.c`'s
   budget prose false.** Its file comment and its generated README sentence said the router's
   weight tensor "is 512 rows x 2560 bf16 elements = 2 621 440 bytes, more than twice the
   1 048 576-byte budget"; 2 621 440 is *less* than the new 4 194 304. Both were rewritten and
   the README regenerated. The printed sentence now reads:
   `bytes, more than half of the 4 194 304-byte budget the op golden files share (`op_file_bytes_max` of tests/golden/ops_test.zig), so the file records the`
   — true: 2 621 440 > 4 194 304 / 2 = 2 097 152, and wider than the widest golden file here,
   `gdn_step.bin` at 1 589 376.
7. **Appendix D left two comments beside the new 4 MiB literals that the change makes false, and
   one that was already stale.** The boundary comment "1 MiB is 1024 x 1024 = 1 048 576 bytes and
   the budget is exclusive, so 1 048 575 bytes of goldens fit and 1 048 576 do not" now reads
   "4 MiB is 4096 x 1024 = 4 194 304 bytes and the budget is exclusive, so 4 194 303 bytes of
   goldens fit and 4 194 304 do not"; the budget's doc comment said the quant budget in
   `framing_test.zig` (still 1 048 576) is "of the same width", now "a budget of their own …
   both are exclusive"; and the per-file list gained "and the recurrent-step file 1 589 376", with
   the total comment reading "2 084 336 in all" instead of "494 960 in all".
8. **Four of Appendix B's assertions are refused by the `no-vacuous-asserts` gate**, so they are
   gone: three in the comptime byte-map block compare a constant to its own definition
   (`assert(state_at == 2 * key_elements + v_elements);`,
   `assert(state_out_at == v_elements);`,
   `assert(case_bytes == 16 + (input_elements + aux_elements + output_elements) * 4);`) and one
   in the walk test repeats a comptime assertion at runtime
   (`assert(cases.len == sample.op_case_count);`). The gate's report named them:
   `tests/golden/gdn_step_test.zig:108/112/115 assert can never fire (own_definition)`,
   `:266 assert can never fire (comptime_twin)`; it reports 0 now.
9. **One Appendix B comment is refused by the `no-history-comments` gate**: "a limit mutant that
   moves with its input proves nothing about where the limit sits." The gate's phrase list
   (`fitness/analyzer/src/main.zig:751`) includes the token `mutant`, and it reported
   `tests/golden/gdn_step_test.zig:492 narrates history`. Reworded to "a bound that moves along
   with its input proves nothing about where the limit sits."
10. **The plan's §6 check `grep -c gdn_step tests/golden/gen/run.sh` expects 4; it prints 3** in
    the tree this round (`ops_gen` array, the README framing-table row, and the
    `for op in mrope router conv1d gdn_step; do` loop; the "seven generators" comment names no
    op). `bash -n tests/golden/gen/run.sh` is clean.
11. **Gates the fence did not clear, fixed by assertions rather than by editing the fence.**
    Removing item 8's four assertions dropped the tree-wide `assertion-density` from 2.0189 to
    1.9726, under the gate's `>= 2`. The new file gained assertions that each pin something of
    their own rather than restatements: the sections hold whole f32 values and the index lies in
    the section the reader names (`at`, `input_at`, `aux_at`, `output_at`); both operands of
    `ulp_difference` are finite and the two orders cannot overflow `i64`; the output slice lies
    inside the file; `rederive_case`'s selector names a recorded head and `key_head_recorded`'s
    argument is a recorded value head; the key-head table has one entry per recorded value head;
    `q_base`/`k_base` stay inside `q` and inside `k`; the three sections of a walked case do not
    overlap; `worst_ulp_difference`'s `worst_index` names an element of the section and its
    `differing_elements` is not empty; `exp(gate)` never falls below `exp(-4)`, the gate's own
    floor, and a factor of 1 means `g = 0`; a forged header carries the id written into it, and a
    header at the bound carries the count it claims. Density measured 2 at the last run.

## Fitness

```
zig build test
gdn_step case 1: 20918 of 99072 elements differ, worst 4096 ulps at 80049
failed command: …/test --cache-dir=… --seed=0x… --listen=-
test_exit=0
```

(The `failed command` line is the test binary writing to stderr from the re-derivation test's
`std.debug.print`; the exit code is 0.)

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness7"`:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| assertion-density | assert_density | 2 | >= 2 | 2.018867924528302 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
```

Every fixed and relative gate passes, including `fn_lines_max 65 <= 70`,
`line_length_max 100 <= 100`, `layer_violations 0`, `unreferenced_files 0` and
`unregistered_files 0`. `zig fmt src build.zig` and `zig fmt --check tests/` are clean. The
generator run `bash tests/golden/gen/run.sh` printed nothing to its log (no warning, no error),
and `md5sum tests/golden/ops/gdn_step.bin` is unchanged between runs.

**The `mutation-runs` / `mutation-score` / `no-surviving-mutants` rows show `-` because the
pass was not run**: `run.sh` without `FITNESS_MUTATION_BASE` does not run them. This round hit
its wall-clock cap before that pass: the session started at 00:27:57Z, the last fitness run
finished at 01:42:31Z (4 474 s of the 4 800 s `TIMEOUT_IMPLEMENTER_S`), and the pass's own
budget is `MUTATION_BUDGET_S=600` on top of setup, so running it would have spent the time that
the report and the verified tree needed. The command to run is

```
MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" \
    cab39b6f2832984857260f2a57ecd0da94ee669c
```

I claim nothing in `tests/equivalent_mutants.jsonl` (that file is unchanged this round), so any
survivor is a missing test, not an equivalence claim.

## Concerns

- **Unmutated round.** No mutant was planted or killed by me. The changed `src/`-side lines are
  the `sample.zig` guards and limits (`sample.zig:287`, `:292`, `:303` and the guard chain from
  `:347`) plus the new test file's container-scope constants; a pass over them is the round's
  main open item. The limit tests are written to separate the weakenings (§7's order:
  `99_585`/`99_073`/`513` against the bound at `99_584`/`99_072`/`512`, and three headers that
  each trip two guards and answer the earlier error), but that is a prediction, not a result.
- **The ulp bound has no slack in case 1.** The worst re-derived element is exactly at
  `gdn_ulp_max = 4_096` (element 80 049, in the drawn state, where `s * decay + k * d` cancels).
  A change in ggml's `expf` path or in the pinned generator flags would move it past the bound,
  and the test pins the measured worst by `expectEqual`, so it will fail loudly rather than
  drift — which is intended, but the next golden that touches this file should expect to
  re-measure.
- **`tests/golden/ops/` is now 2 084 336 bytes** and `gdn_step.bin` is 1.5 MB of it, the widest
  file in the tree. It is under the new 4 194 304 budget by 2.6 MB, so the budget has room, but
  the repo's binary growth is worth a look if the chunked (chunk-wise) DeltaNet golden comes
  later at a wider case.
- **`assertion-density` now measures exactly 2** with my file's 71 asserts in it. That is the
  tree-wide average, not a property of this file alone: any later task that deletes an assert
  anywhere, or adds an assertion-less function, drops the gate. It is a pre-existing tightness
  of the metric (`src/cli/run.zig:61`, `src/gguf/builder.zig:292`, `src/gguf/fuzz.zig:62` and
  the other offenders the run lists are all functions with 0 or 1 assert that predate this task)
  and not something this round can widen without writing restatements, which the style contract
  forbids.
- **A pre-existing false comment I did not touch**: `tests/golden/gen/conv1d.c:25` says the conv
  file's full-width sections are "368 640 bytes per case, and two cases do not fit the
  1 048 576 bytes the op golden files share" — 2 x 368 640 = 737 280, which fits 1 048 576 and
  fits the new 4 194 304 too. It is wrong at the task base and my change does not make it wrong,
  so it was left for a nits task rather than rewritten into a claim I would then own.
- The re-derivation test writes to stderr, so `zig build test` prints
  `failed command: … --listen=-` while exiting 0 (pasted above). Harmless today; if a future
  gate reads that log rather than the exit code it will misread it.
