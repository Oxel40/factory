# T-082 round 2 — implementer

## Summary

Round 1's work was already in the tree and every gate but one passed; this round fixes the one
fitness failure, `no-surviving-mutants`, and the two pieces of prose that raising
`op_file_bytes_max` left stale. Three files changed, 18 added lines and 9 removed.

The survivor was the `limit` mutant of the ulp bound,
`tests/golden/gdn_step_test.zig:59`: `const gdn_ulp_max: u32 = 4_096;` → `4097`. It survived
because nothing compared the bound with what the run measures: every use of it is
`difference <= gdn_ulp_max` or `apart > gdn_ulp_max`, and one ulp of slack leaves both true. The
value test now carries the max of the two cases' measured worst differences in `measured_worst`
and asserts `gdn_ulp_max == measured_worst` after the loop, so the bound is pinned to the worst
the re-derivation actually reaches (case 1, 4 096 ulps at element 80 049) and not to a round
number padded above it. The planted mutant now fails:

```
error: 'gdn_step_test.test.the step re-derived in f32 matches the recorded o and state within gdn_ulp_max' terminated with signal ABRT with stderr:
       gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202
       gdn_step case 1: 20918 of 99072 elements differ, worst 4096 ulps at 80049
       thread 116020 panic: reached unreachable code
       /usr/lib/zig/std/debug.zig:442:14: 0x1046e99 in assert (std.zig)
           if (!ok) unreachable; // assertion failure
           assert(gdn_ulp_max == measured_worst);
planted_test_exit=1
```

That plant was made in the worktree from a `$TMPDIR` copy of the file and restored with `cp`;
`cmp` reports the restored file byte-identical to the copy.

The whole pass, with every line changed since the task base
(`cab39b6f2832984857260f2a57ecd0da94ee669c`):

```
### Mutation: 7 of 7 mutants killed (lines changed since `cab39b6f2832`)

5 did not compile and count for nothing; 8 s.

No mutant survived.
mutate_exit=0
{'base': 'cab39b6f2832984857260f2a57ecd0da94ee669c', 'files': None, 'zig_files_changed': 7,
 'mutants_generated': 12, 'mutants_truncated': False, 'mutants_planted': 7, 'mutants_killed': 7,
 'mutants_survived': 0, 'mutants_equivalent': 0, 'mutants_invalid': 5, 'seconds': 8,
 'survivors': [], 'equivalents': [], 'mutation_score': 1}
```

Nothing is claimed in `tests/equivalent_mutants.jsonl`; it is unchanged this round.

The 12 generated mutants are the 9 `limit` mutants the analyzer lists on the changed container
scope of the two test modules and `sample.zig`, plus one `golden-byte` flip at the start, middle
and end of `tests/golden/ops/gdn_step.bin`:

```
== tests/golden/gdn_step_test.zig (600 changed lines)
{"line":25,"operator":"limit","original":null,"mutated":"const gdn_op_id: u32 = 4;"}
{"line":27,"operator":"limit","original":null,"mutated":"const head_size: usize = 129;"}
{"line":29,"operator":"limit","original":null,"mutated":"const key_heads: usize = 3;"}
{"line":31,"operator":"limit","original":null,"mutated":"const value_heads: usize = 7;"}
{"line":61,"operator":"limit","original":null,"mutated":"const gdn_ulp_max: u32 = 4097;"}
{"line":63,"operator":"limit","original":null,"mutated":"const file_checksum: u64 = 1611768748236928867;"}
== tests/golden/ops_test.zig (34 changed lines)
{"line":55,"operator":"limit","original":null,"mutated":"const op_file_bytes_max: u64 = 4194305; // four mebibytes, an exclusive bound"}
== tests/golden/sample.zig (21 changed lines)
{"line":287,"operator":"limit","original":null,"mutated":"pub const op_element_count_max: u32 = 99585;"}
{"line":303,"operator":"limit","original":null,"mutated":"pub const op_output_count_max: u32 = 99073;"}
```

Two of the five that do not compile were planted by hand here to see why the tool counts them for
nothing; both are refused at compile time by facts the test file already prices in its
`comptime` block, not by a runtime test, and both were restored with `cp`:

```
--- plant: s/^const head_size: usize = 128;$/const head_size: usize = 129;/
/usr/lib/zig/std/debug.zig:442:14: error: reached unreachable code
tests/golden/gdn_step_test.zig:300:86: error: end index 1614175 out of bounds for slice of length 1589376
--- plant: s/^pub const op_element_count_max: u32 = 99_584;$/pub const op_element_count_max: u32 = 99585;/
/usr/lib/zig/std/debug.zig:442:14: error: reached unreachable code
```

The three task acceptance clauses were re-checked on the current tree. `bash
tests/golden/gen/run.sh` exited 0 with an empty log, and the 21 files it writes (7 `ops/*.bin`,
`ops/README.md`, the 13 `quant/` samples and its tables) hash byte-identically to the bytes
already in the tree — `diff` of the before/after `md5sum` lists prints nothing and `git status
--porcelain` after the run lists only the three source files this round edited. The README cites
the source lines and the mapping, and the framing tests read the file in
`tests/golden/gdn_step_test.zig`.

## Files changed

This round, `git diff --numstat`:

```
2	2	tests/golden/framing_test.zig
11	4	tests/golden/gdn_step_test.zig
5	3	tests/golden/gen/conv1d.c
```

The task as a whole, `git diff cab39b6 --numstat -- src tests build.zig` (nothing under `src/`):

```
1	0	build.zig
4	4	tests/golden/conv1d_test.zig
2	2	tests/golden/framing_test.zig
600	0	tests/golden/gdn_step_test.zig
5	3	tests/golden/gen/conv1d.c
502	0	tests/golden/gen/gdn_step.c
5	5	tests/golden/gen/router.c
12	11	tests/golden/gen/run.sh
15	14	tests/golden/mrope_test.zig
100	6	tests/golden/ops/README.md
-	-	tests/golden/ops/gdn_step.bin
34	16	tests/golden/ops_test.zig
6	6	tests/golden/router_test.zig
21	17	tests/golden/sample.zig
```

- `tests/golden/gdn_step_test.zig` — `measured_worst` in the value test, the
  `assert(gdn_ulp_max == measured_worst)` after its loop, and the `gdn_ulp_max` doc comment
  rewritten: it named one number for both cases ("case 0 reaches it in `o`"), while case 0's own
  worst is 8 ulps at element 202 and only case 1 reaches 4 096, at element 80 049 of its state
  section.
- `tests/golden/framing_test.zig` — its budget comment said the op files are held to a budget "of
  the same width" as the quant files'. That was true while `op_file_bytes_max` was 1 048 576 and
  is false now that it is 4 194 304; it says "a width of their own" now. No constant changed, so
  `file_bytes_max` and the quant budget still measure 1 048 576 (plan §2 and §9 leave it).
- `tests/golden/gen/conv1d.c` — only its file comment. It cited "the 1 048 576 bytes the op
  golden files share (`op_file_bytes_max` of tests/golden/ops_test.zig)" as the reason a
  full-width conv case is not recorded; that constant no longer holds that value, and the fit
  claim was false in the first place (163 840 + 163 840 + 40 960 = 368 640 bytes per case, two
  cases 737 280, under either budget). It now names the guard that really refuses that width: the
  kernel is the case's second operand, a full-width one is 4 taps x 10 240 channels = 40 960
  values, and `op_aux_count_max` (tests/golden/sample.zig:292) allows 512 — the count the
  recorded case sits exactly at (tests/golden/conv1d_test.zig:151 asserts `aux_count == 512`).
  No `printf` of that file changed, and the regenerated `ops/README.md` hashes unchanged.

## Deviations from the plan

1. **§7 item 7 dictates `assert(worst >= gdn_ulp_max / 2)` as the pin that "says the bound is not
   padded"; that pin cannot do it, so the file pins the bound by equality instead.** With the
   measured worst at 4 096 and the planted mutant at 4 097, `4096 >= 4097 / 2` and
   `4096 >= 4096 / 2` are the same comparison — both sides halve to 2048 — which is why that item
   left the limit mutant alive. The assert written is
   `assert(gdn_ulp_max == measured_worst)`, `measured_worst` being the largest `worst_ulp` the
   two cases report: strictly stronger than §7's, and the shape §2/§6 step 9 of the plan
   describes ("the bound is the worst difference the scratch tree measures, copied into
   `gdn_ulp_max`"). §7 item 7's `assert(worst <= gdn_ulp_max)` survives as
   `assert(within_ulp_bound(report.worst_ulp))` per case.
2. **Two budget references outside the plan's §3 file table go false with the raise of
   `op_file_bytes_max`, and both are fixed here**: `framing_test.zig`'s "budget of the same width"
   and `conv1d.c`'s "1 048 576 bytes the op golden files share … two cases do not fit" (the
   `router.c` twin of that sentence was fixed in round 1). The plan never names either file, and
   §9's "do not touch" list holds `dequant.c` and the existing `ops/*.bin`, not these comments;
   both are comments only, and the regeneration confirms no printed byte moved.

## Feedback addressed

- `no-surviving-mutants` offender `tests/golden/gdn_step_test.zig:59 limit survives` — killed by
  the new `assert(gdn_ulp_max == measured_worst)`; the pass that planted that mutant now reports
  `7 of 7 mutants killed` and `No mutant survived`, and the same plant by hand aborts on that
  assert (both outputs above).
- "The evaluator did not run: fix these first" — the fitness table below is the round-2 run: every
  gate passes, including the three mutation rows, which round 1 left at `-`.
- Round 1's `## Concerns` named the `conv1d.c` budget comment as a false claim it deliberately
  left; this round takes it up (with `framing_test.zig`'s, which round 1 missed) because the
  sentence cites the value of a constant this task changes.

## Fitness

`zig build`, `zig build test`, `zig fmt --check src tests build.zig`: exit 0, 0, 0.
`zig build test` prints the two re-derivation lines to stderr, so it also prints
`failed command: … --listen=-`; the exit code is 0:

```
gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202
gdn_step case 1: 20918 of 99072 elements differ, worst 4096 ulps at 80049
test_exit=0
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-r2"` — **all gates pass** (exit 0). Every
row of the table, in full:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2 | >= 2 | 2.018867924528302 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 379 | no_decrease - | 367 | yes | pass |
| explicit-int-sizes | usize_count | 41 | no_increase - | 0 | no | warn |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 903 | track - | 821 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| size | loc | 19923 | track - | 19299 | no | pass |
```

The three mutation rows read `-` in that table because `run.sh` without
`FITNESS_MUTATION_BASE` does not run them; the separate `mutate.sh` run quoted in `## Summary`
is the pass, and it reports `mutants_survived: 0`, `mutation_score: 1`.

## Concerns

- **The ulp bound now has no slack at all.** `gdn_ulp_max` equals case 1's measured worst, so any
  change to ggml's `expf`/`sum_rows` path, to the pinned Strata commit, or to the compiler flags
  of `run.sh` moves that worst by one ulp and the test fails on the equality as well as on the
  bound. That is the intent of plan §2 (the bound is the measured worst), and the failure names
  the element, but the next golden that regenerates this file will have to re-measure both
  `measured_ulp` entries and this constant together.
- **Five of the twelve generated mutants do not compile, so the pass cannot kill them.** They are
  `limit` mutants of the constants the test file's own `comptime` byte-map block prices
  (`head_size`, `key_heads`, `value_heads`) and of the two raised `sample.zig` limits; the two I
  planted by hand show the compiler refusing them. The behaviour they would test is pinned for
  `sample.zig`'s limits by the literal at-bound and one-past headers of the two limit tests
  (round 1, §7 items 11 and 12), not by the mutation pass.
- `usize_count` is 41 against a previous 0 and shows as `warn`, not a gate: it counts the `usize`
  offsets and counters of the new test module. It cannot go down without typing every section
  offset of the byte map as a fixed-width integer; if the humans want that, it is a change to
  this file's helper signatures, not a fix inside one test.
- `assert_density` sits exactly at 2 (the gate is `>= 2`) with this file's 72 lines holding an `assert` and 41
  holding a `try expect` in it, and `line_length_max` at 100 (the gate is `<= 100`) from round 1's
  longest line. My added lines are at most 98 columns, so this round moved neither, but the tree
  has no headroom in either metric: an assertion deleted elsewhere, or one wider line anywhere,
  fails a gate that has nothing to do with this task.
- The re-derivation test writes to stderr, so `zig build test` prints
  `failed command: … --listen=-` while exiting 0 (pasted above). Harmless while the gates read the
  exit code.
- `tests/golden/ops/` now holds 2 084 336 bytes, `gdn_step.bin` 1 589 376 of it, under a 4 194 304
  budget. The chunked (chunk-wise) DeltaNet golden, if it comes, would not fit that budget with a
  full sequence of states.
