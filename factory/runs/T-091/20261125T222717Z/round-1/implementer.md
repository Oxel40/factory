# T-091 round 1 — implementer

## Summary

Appendices A–G of the plan were applied as given. One shared ULP harness now lives in
`tests/golden/compare.zig` (137 lines appended: `ulp_order`, `ulp_difference`, `Report`,
`worst_ulp_difference`, and three tests that pin them); the six golden op test files delete their
own `ulp_order` / `ulp_difference` / `within_ulp_bound` / `Report` and call the shared one through
file-level aliases. Nothing outside `tests/golden/` changed: `src/`, `bench/`, `build.zig`,
`build.zig.zon` are untouched.

Chosen order (one, not two) — the sign-folding key, Appendix A verbatim:

```zig
pub fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}
```

Exactly one pinned literal moves, as the plan's §2 predicts. `tests/golden/dense_attn_test.zig:105`
is now `const mirrored_worst_ulp: u32 = 2_179_754_183;` (was `2_179_754_182`), because case 1's
worst pair crosses zero (`made` `0xc0f69f9e`, a negative; `golden` `0x40f5c928`, a positive) and
this order counts `-0.0`/`+0.0` as one step. Recomputed both ways before the edit:

```
python3 (minInt order, xor order) -> 2179754182 2179754183
```

Every other pinned distance stays: the two `unwritten`-key measurements
(`compare.zig`'s harness test, `mrope_test`'s `ulp_difference(1.0, unwritten)`) already counted the
zero step, and `padded_worst_ulp` (both operands positive) and `shifted_gate_worst_ulp` (both
negative) are untouched. `zig build test` after the change: exit 0.

§6 step checks, run in the worktree at report time:

```
zig fmt --check tests/golden/*.zig src build.zig        -> no output, exit 0
awk 'length > 100 {print FILENAME":"FNR}' tests/golden/*.zig -> no output
grep -rn 'fn ulp_order\|fn ulp_difference\|fn worst_ulp_difference' tests/golden/
  tests/golden/compare.zig:197:pub fn ulp_order(bits: u32) i32 {
  tests/golden/compare.zig:207:pub fn ulp_difference(made: f32, golden: f32) u32 {
  tests/golden/compare.zig:229:pub fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
grep -rn 'within_ulp_bound' tests/golden/ | wc -l       -> 0
grep -c 'add_weight' tests/golden/router_test.zig      -> 3   (see Deviation 3)
wc -l tests/golden/compare.zig ..._test.zig            -> 325 96 734 867 679 996 808
```

The §6 step 2 acceptance check (`ulp_difference(1.0, 0x3F80_0001) == 1` and
`ulp_difference(-1.0, 1.0) == 2_130_706_433`) is pinned in `compare.zig`'s harness test, which runs
in all six op test binaries. The zero crossing is reached twice there: `ulp_difference(0.0, -0.0)
== 1` (the keys of `+0.0` and `-0.0` are 0 and −1) and the two `unwritten` distances.

Golden-flip check (task acceptance: every golden test that failed on a flipped bit before still
fails). Done in `$TMPDIR/sweep/{before,after}` — two clean copies of the tree (before = task base,
after = this diff), one byte of one golden `.bin` flipped per run, files restored after each:

| golden `.bin` flipped | before: failing test names | after: failing test names | same set |
|---|---|---|---|
| `swiglu.bin` | 2 fail, 3 error lines | 2 fail, 3 error lines | yes |
| `mrope.bin` | 2 fail, 1 crash, 3 error lines | 2 fail, 1 crash, 3 error lines | yes |
| `router.bin` | 4 fail, 1 crash, 5 error lines | 4 fail, 1 crash, 5 error lines | yes |
| `gdn_step.bin` | 2 fail, 2 crash, 4 error lines | 2 fail, 2 crash, 4 error lines | yes |
| `dense_attn.bin` | 3 fail, 3 error lines | 3 fail, 3 error lines | yes |
| `hc_mix.bin` | 3 fail, 3 error lines | 3 fail, 3 error lines | yes |

The failing-test-name lines are identical between the two trees in all six runs
(`diff <(grep "^error: '" before-$f.log) <(grep "^error: '" after-$f.log)` prints nothing for every
`$f`); only the test totals
move, +3 per binary, from `compare.zig`'s three new tests. And the report line the two nits tasks
asked for is measured, counting lines that name the flipped element (`16777216 ulps`):

```
file        BEFORE  AFTER  after's line
swiglu      1       1      golden output[638] 4939cdd4 is 16777216 ulps from 4839cdd4, 13 of 640 differ
mrope       0       1      golden output[2046] 3f560e75 is 16777216 ulps from 3e560e75, 7 of 2048 differ
router      0       1      golden output[8] 3d059552 is 16777216 ulps from 3c059552, 7 of 10 differ
gdn_step    1       2      golden output[99070] 3f4268ed is 16777216 ulps from 3e4268ed, 20919 of 99072 differ
dense_attn  2       5      golden output[6142] bf428979 is 16777216 ulps from be428979, 2030 of 6144 differ
hc_mix      0       1      golden output[2558] 4014e0a2 is 16777216 ulps from 4114e0a2, 15 of 2560 differ
```

`mrope`, `router` and `hc_mix` printed nothing about the flipped element at the base; each now
prints one line, before the assert that stops the run. `swiglu`, `gdn_step` and `dense_attn` keep
their own per-case prints and gain the harness's line.

## Files changed

`git diff --numstat 6dd79eede02fdb517de9e157a8c417b07e8c099c` (the three `factory/runs/` lines are
the orchestrator's, not mine):

```
137	0	tests/golden/compare.zig
35	76	tests/golden/dense_attn_test.zig
5	52	tests/golden/gdn_step_test.zig
8	55	tests/golden/hc_mix_test.zig
53	98	tests/golden/mrope_test.zig
19	33	tests/golden/router_test.zig
9	97	tests/golden/swiglu_test.zig
```

- `tests/golden/compare.zig` — Appendix A; byte-identical to it except the two comment lines under
  Deviation 1.
- `tests/golden/swiglu_test.zig`, `mrope_test.zig`, `router_test.zig`, `gdn_step_test.zig`,
  `dense_attn_test.zig`, `hc_mix_test.zig` — Appendices B–G, each applied by `git apply` with no
  hunk rejected, then read back against the plan's §4 prose.
- Nothing else. `src/`, `bench/`, `build.zig`, `build.zig.zon`: no change.

## Deviations from the plan

1. **Two plan-dictated comments carried a task id and failed a gate; they are rewritten.** The plan
   dictates the comment above the harness test's two-zeros assertion, and the one above
   `mirrored_worst_ulp`; both name `T-091`. The first fitness run failed one gate:

   ```
   | no-history-comments | history_refs | 2 | <= 0 | ... | yes | FAIL |
   ```

   Replaced with the same fact, no id (`tests/golden/compare.zig`):
   `// The two zeros are neighbours one step apart, because the key folds the sign bit instead of`
   / `// mirroring magnitudes around zero: -0.0 carries the key -1 and +0.0 the key 0.`; and
   `tests/golden/dense_attn_test.zig`: `// The measured worst is one step below that, because the`
   / `// order that mirrors magnitudes around zero counts -0.0 and +0.0 as the same value and this`
   / `// pair straddles it.` Re-run: `| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |`.

2. **§6 step 5's wording, not the appendix.** It says the change to `compare.zig` "touches the two
   `std.testing` aliases and the header sentence". Appendix A's file adds those two aliases (the
   base file had none — `const expect`/`const expectEqual` are new lines, 137 insertions and 0
   deletions) and changes no header line; the rest is the appended block. I applied Appendix A,
   which is the artifact. `diff` of Appendix A against the shipped file prints only the comment
   rewrite from Deviation 1.

3. **§6 step 3's `Check:` predicts `grep -c 'add_weight' tests/golden/router_test.zig` prints 2; it
   prints 3.** The third hit is prose in Appendix D's own doc comment; `grep -n add_weight` prints
   `665:fn add_weight(report: *Report, slot: u32, apart: u32, made: f32) void {`,
   `680:/// first, so its line names a drifting weight before the bound assert in `add_weight` below can`
   and `696:        add_weight(&report, @intCast(index), …, value);`. The check's expected count is wrong; the code is Appendix D as written.

4. **§4's/§7's claim that the three router tie asserts "fire when a section drifts, which is the
   flipped-bit case" does not hold, and I did not change the code it describes.** In
   `compare_weights` the shared scan (and its print) runs first, then the per-weight loop, and
   `add_weight`'s `assert(apart <= router_ulp_max)` panics before the tie asserts are reached — the
   flipped-bit log for `router.bin` ends in `panic: reached unreachable code` from `add_weight`. A
   drift that stays inside the bound moves both scans identically, so no data input separates them.
   Measured in a `$TMPDIR` copy: deleting `assert(shared.worst_ulp == report.worst_ulp)`,
   `assert(shared.differing_elements == report.differing_weights)`,
   `assert(shared.worst_index == report.worst_slot)` (individually and all three), or
   `assert(apart <= router_ulp_max)` leaves `zig build test` exit 0 — see Concerns. The comment the
   appendix ships in `compare_weights` states only what the three asserts *are* ("tie this file's
   count, worst and slot to the report that scan built"), which is true, so nothing in the tree
   repeats the false version. Keeping the asserts is the plan's shape; the alternative — a fixture
   that trips the bound assert — cannot be tested, because a Zig test cannot observe a panic.

5. **§8's predicted fitness numbers, against what the gate printed** (measured after the last edit):
   `tests 438` predicted and measured; `usize_count` predicted ~186, measured **183**;
   `assert_density` predicted ~2.06, measured **2.080971659919028**; `loc` predicted 23250,
   measured **23150**. §8's "must be at most 189" and "no decrease" both hold.

## Feedback addressed

Not applicable — round 1.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` — **all gates pass** (exit 0). Gate rows:

```
| build                  | build_ok            | 1              | == 1 | 1 | yes | pass |
| tests                  | test_ok             | 1              | == 1 | 1 | yes | pass |
| format                 | fmt_ok              | 1              | == 1 | 1 | yes | pass |
| function-length        | fn_lines_max        | 65             | <= 70 | 65 | yes | pass |
| line-length            | line_length_max     | 100            | <= 100 | 100 | yes | pass |
| assertion-density      | assert_density      | 2.080971659919 | >= 2 | 2.0386 | yes | pass |
| no-recursion           | recursive_fns       | 0              | <= 0 | 0 | yes | pass |
| bounded-loops          | unbounded_loops     | 0              | <= 0 | 0 | yes | pass |
| handled-errors         | swallowed_errors    | 0              | <= 0 | 0 | yes | pass |
| no-vacuous-asserts     | vacuous_asserts     | 0              | <= 0 | 0 | yes | pass |
| zero-dependencies      | dependencies        | 0              | <= 0 | 0 | yes | pass |
| parse-errors           | parse_errors        | 0              | <= 0 | 0 | yes | pass |
| tests-never-shrink     | tests               | 438            | no_decrease | 436 | yes | pass |
| explicit-int-sizes     | usize_count         | 183            | no_increase | 189 | yes | pass |
| layering               | layer_violations    | 0              | <= 0 | 0 | yes | pass |
| no-import-cycles       | import_cycles       | 0              | <= 0 | 0 | yes | pass |
| referenced-files       | unreferenced_files  | 0              | <= 0 | 0 | yes | pass |
| registered-files       | unregistered_files  | 0              | <= 0 | 0 | yes | pass |
| no-history-comments    | history_refs        | 0              | <= 0 | 0 | yes | pass |
| real-model-inspect     | inspect_real_ok     | 1              | == 1 | 1 | yes | pass |
| todo-markers           | todo_count          | 0              | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0           | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests         | 6              | no_decrease | 6 | yes | pass |
| fuzz                   | fuzz_ok             | 1              | == 1 | 1 | yes | pass |
| mutation-runs          | mutation_ok         | -              | == 1 | 1 | yes | pass |
| no-surviving-mutants   | mutants_survived    | -              | <= 0 | 0 | yes | pass |
```

(`fuzz-coverage` 865 vs 844, `size` 23150 vs 23295, `allocation_sites` 3, `mutation-score` and
`equivalent-mutants` are `track` rows, not gates.)

Mutation pass, run with the task base:

```
MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" 6dd79eede02fdb517de9e157a8c417b07e8c099c
### Mutation: 4 of 4 mutants killed (lines changed since `6dd79eede02f`)
0 did not compile and count for nothing; 2 s.
No mutant survived.
```

All four are `limit` mutants on the only four changed lines outside test blocks, in
`tests/golden/dense_attn_test.zig`: `105 mirrored_worst_ulp = 2_179_754_183`,
`108 mirrored_worst_index = 4_416`, `115 shifted_gate_worst_index = 1_921`,
`134 padded_worst_index = 6_010` — each killed by the per-case pin next to it. No survivors, so
nothing is claimed in `tests/equivalent_mutants.jsonl` (that file is unchanged; it does not exist
in this tree and no run reported a survivor).

Because the tool plants nothing inside a `/// Test helper` body, every harness line, I hand-planted
in a `$TMPDIR` copy of the finished tree and restored from a saved copy of the file:

```
ulp_order: bits ^ 0x7FFF_FFFF -> 0x8000_0000      exit=1 KILLED
ulp_difference: apart > 0 -> < 0 (sign of abs)    exit=1 KILLED
worst_ulp: apart > worst -> apart >= worst        exit=1 KILLED  (the tie test names worst_index 0)
worst_ulp: apart != 0 -> apart == 0 (count)       exit=1 KILLED
empty guard: made.len > 0 -> made.len > 1         exit=1 KILLED
dense_attn exact_values: values - differing       exit=1 KILLED
                                 -> values + differing
mrope moved_pair_mask: pair -> always half        exit=1 KILLED
mrope moved_pair_mask: delete the |= set          exit=1 KILLED
router add_weight: if (apart == 0) return         exit=1 KILLED
                                 -> if (apart != 0) return
```

## Concerns

- **The print itself is unpinnable by any test, and the tool cannot plant it.** Replacing the print
  guard `if (report.differing_elements != 0)` with `if (false)` leaves `zig build test` exit 0:
  `std.debug.print` writes to the process's real stderr through `std.Options.debug_io`
  (`/usr/lib/zig/std/debug.zig:323`), Zig 0.17's `std.testing` has no stderr redirect
  (`grep -rn redirectStandard /usr/lib/zig/std/{testing,debug}.zig` prints nothing), and no test in
  this tree asserts a test binary's stderr. What pins the print is the golden-flip sweep above
  (`mrope`, `router`, `hc_mix`: 0 naming lines at the base, 1 each now). If a later task wants a
  test to own it, the harness would have to take a writer, which no golden test in the tree does.
- **Four router asserts are unreachable by any fixture** (measured, Deviation 4): the three ties and
  `assert(apart <= router_ulp_max)`. They are cross-implementation consistency checks and the
  bound's refusal guard, kept because the plan dictates them and because the base tree had the same
  guard as `assert(within_ulp_bound(apart))`. `router_ulp_max` itself is pinned on both sides
  (2 inside, 3 outside) by `test.the shared distance measures the same gap the file's own bound tests`,
  and `gdn_ulp_max`/`hc_ulp_max` by the untouched `ulp_max == measured_worst` equalities.
- **A green `zig build test` now prints 54 harness lines** (one per section with any difference, to
  stderr, exit still 0 — `ZIG_LOCAL_CACHE_DIR=$TMPDIR/lc2 zig build test` → exit 0, 54 lines).
  That is the plan's stated trade ("a test binary that writes to stderr while exiting 0 is not new
  to this tree"); the pre-existing per-case prints account for another 56 lines.
- `dense_attn_test.zig` is 996 lines and `router_test.zig` 867 — both shrank in this diff, but they
  are the two largest test files in the tree; no gate reads file length.
