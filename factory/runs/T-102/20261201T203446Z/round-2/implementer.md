# T-102, round 2 — implementer

## Summary

All four feedback items are done. The round's diff is three lines of `src/cli/forward.zig`: the
opposite-length case that pins `keeps_same_experts`' length guard, the rewritten
`block_checkpoint` length assertion, and the `missing` doc comment's third case.

`git diff --numstat 0f68456 -- src tests build.zig build.zig.zon` (round 1's commit → now):

```
4	2	src/cli/forward.zig
```

`git diff 0f68456 -- src/cli/forward.zig`, the whole round:

```diff
@@ -85,7 +85,8 @@ fn print_checkpoint(
 
 /// Whether a block's route could be compared at all, and how the two sides came out when it could.
 const Route_verdict = enum(u2) {
-    /// This build ran no FFN for the block, or the capture recorded no routing for it.
+    /// This build ran no FFN for the block, the capture recorded no routing for it, or this
+    /// block's gate keeps no expert, so no routing of its own is read.
     missing,
     /// The two id lists are equal, element for element and in the same order.
     match,
@@ -546,7 +547,7 @@ fn block_checkpoint(
     else
         .differ;
     assert(verdict != .match or std.mem.eql(u32, ids, expected)); // `match` claims the order too
-    assert(verdict == .differ or ids.len == expected.len); // only `differ` splits on the count
+    assert(ids.len == expected.len); // two `used`-long windows of two `blocks * used` lists
     assert(used != 0 or verdict == .missing); // a gate keeping nothing compares nothing
     return .{
         .diff = diff,
@@ -1667,6 +1668,7 @@ test "the ids of the experts a gate kept, against the ids the capture recorded"
     try std.testing.expect(!keeps_same_experts(&.{ 0, 1 }, &.{ 0, 2 })); // one kept, one not
     try std.testing.expect(!keeps_same_experts(&.{ 0, 1 }, &.{0})); // another count of experts
     try std.testing.expect(!keeps_same_experts(&.{ 0, 1 }, &.{ 1, 1 })); // one id twice, one absent
+    try std.testing.expect(!keeps_same_experts(&.{0}, &.{ 0, 1 })); // fewer kept here than there
 }
 
 test "no mixer runs over an attention block, and the run is the shape's own total" {
```

`zig build test --summary all`: `Build Summary: 31/31 steps succeeded; 499/499 tests passed`, exit
0. `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`: `### Fitness: all gates pass`.
`/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 426d27f…`: `68 of 70 mutants killed`,
`No mutant survived.` Acceptance re-run below prints the same numbers round 1 measured.

## Files changed

Against the task base `426d27fbd03719f908376d1f243a7dc514bb45df`
(`git diff --numstat 426d27f… -- src tests build.zig build.zig.zon`; the first four rows are the
whole task, round 1's commit plus this round's three lines):

```
964	368	src/cli/forward.zig
1	0	src/model.zig
643	0	src/model/layer.zig
295	0	src/model/reference.zig
2	0	tests/equivalent_mutants.jsonl
```

This round touched only `src/cli/forward.zig`. No test was deleted or weakened, no assertion
disabled, no dependency added, no file outside `src/` written. `tests/equivalent_mutants.jsonl` is
untouched this round (35 lines, the two claims round 1 appended, both accepted by the evaluator).

## Deviations from the plan

1. **`block_checkpoint`'s second assertion is not the plan's wording.** plan.md:83-85 dictates,
   under "Assertions added with it, all three in `block_checkpoint`":

   ```
     `verdict != .match or std.mem.eql(u32, ids, expected)` (a `match` line claims the order too),
     `verdict == .differ or ids.len == expected.len` (only a `differ` may come from lists of different
     counts), and `used != 0 or verdict == .missing` (a gate that keeps nothing compares nothing).
   ```

   Shipped: `assert(ids.len == expected.len);`. Round-1 feedback item 2 ordered the rewrite and
   measured the plan's form dead: `ids` and `expected` are both `[0..used]` windows of the two
   `blocks * used` lists `layer_run` allocates, so the disjunction's second conjunct holds on every
   path, and the parenthetical is false of this function — `used == 0` is the only way the counts
   could differ and that path answers `.missing`, which the third assertion pins. The other two
   assertions are the plan's, verbatim. Measured with this round's rewrite: shortening the
   `expected` window one line above (`[0..used - 1]`) makes the assert fire — grep of the failing
   run:

   ```
        thread 1641885 panic: reached unreachable code
        /usr/lib/zig/std/debug.zig:442:14: 0x108de99 in assert (std.zig)
            if (!ok) unreachable; // assertion failure
        /home/erik/.local/state/factory/worktrees/T-102/src/cli/forward.zig:550:11: 0x15089d1 in block_checkpoint (main.zig)
            assert(ids.len == expected.len); // two `used`-long windows of two `blocks * used` lists
   ```

   (the same plant also breaks the `read_route` call at line 540 in other fixtures, so the walk
   failures are not the assert alone). The plant was made in the worktree and reverted from a
   `$TMPDIR` copy of the file; `git diff --numstat` after the restore is the `4 2` pasted above.

2. **The helper test holds seven cases, not the six plan §7 names.** plan.md:130-132:

   ```
   - `the ids of the experts a gate kept, against the ids the capture recorded` (new): the helper
     directly, six cases -- `{0,1}` against `{1,0}` and against `{0,1}` true; two empty lists true;
     `{0,1}` against `{0,2}`, against `{0}`, and against `{1,1}` all false. The empty pair is its own
     case, and `{1,1}` is the list that holds a count of two without holding two experts.
   ```

   The seventh, `try std.testing.expect(!keeps_same_experts(&.{0}, &.{ 0, 1 }));`, is feedback item
   1: of the plan's six, the only unequal-length pair is `ids` longer than `expected`, where the
   loop's own `findScalar` answers false with or without the length guard, so no plan case can make
   that guard matter. Measured (see Fitness below): deleting the guard fails the test.

   Everything else §4 and §7 dictates is shipped as written — `Route_verdict`'s four words, the
   `if (used != 0) recorded = try read_route(...)` guard, the `keeps_same_experts` signature and
   body, the text and JSON report shapes, and all six §7 test names (`grep -n '^test "'
   src/cli/forward.zig` prints them at lines 1662, 2331, 2361 and 2391, and the three §7 names
   whose JSON expectations now read `"verdict":…` at 790, 1480 and 1566). Every §3 file has a change (the numstat above).

## Feedback addressed

1. **The unpinned length guard (round 1's `forward.zig:468`; the line sits at 469 now, below the
   `fn keeps_same_experts` header that item 4's comment edit pushed down).** Case added to the
   helper test. Hand plant —
   the guard line deleted, tree otherwise as shipped — `zig build test`:

   ```
   error: 'cli.forward.test.the ids of the experts a gate kept, against the ids the capture recorded' failed:
          .../src/cli/forward.zig:1670:5: 0x154d744 in test.the ids of the experts a gate kept, against the ids the capture recorded (main.zig)
              try std.testing.expect(!keeps_same_experts(&.{0}, &.{ 0, 1 })); // fewer kept here than there
   failed command: .../test --cache-dir=... --seed=0x185f59f4 --listen=-
   Build Summary: 29/31 steps succeeded (1 failed); 498/499 tests passed (1 failed)
   ```

   exit 1; with the guard in place the same tree is `31/31 steps succeeded; 499/499 tests passed`.
   The tool cannot reach this line itself: this round's pass generated 89 mutants and planted 70,
   the same counts as round 1, because the new case sits inside a `test` block (not mutated) and the
   only mutant planted on the guard is the `!=` → `==` flip the plan's cases already killed. Hence
   the hand plant above as the pin.
2. **The never-firing assert (`forward.zig:549`).** Rewritten to `assert(ids.len == expected.len);`
   — one `assert(` line before and after, so `assert_density` is unchanged at
   `2.0022371364653244` (this round's `fitness.json`: `assert_density 2.0022371364653244`,
   `density_functions 447`, raw `asserts 922`). `no-vacuous-asserts` still measures 0. Recorded
   against plan §4 in Deviation 1. The round-1 report's Concerns corrections are stated in
   `## Concerns` below rather than restated in that file.
3. **The report's three quoted "deviations" that `plan.md` does not contain.** Replaced: this
   report's `## Deviations from the plan` quotes only text taken from `plan.md` lines 83-85 and
   130-132, printed by `sed -n '82,86p;128,134p' factory/runs/T-102/20261201T203446Z/plan.md`, and
   names nothing else as deviated.
4. **The `missing` doc comment (`forward.zig:88`).** Now names all three ways: no FFN for the
   block, no routing record in the capture, and a gate that keeps no expert — the third added by
   this task's `if (used != 0)` guard at line 540, where the capture may hold `ffn_moe_topk-N.bin`
   and the command never reads it. The two comment lines are 92 and 71 columns
   (`awk 'NR>=88 && NR<=89 {print NR": "length}' src/cli/forward.zig`); `awk 'length > 100'` over
   the file prints nothing and its longest line, 100 columns at line 14, is one this round did not
   touch (`line_length_max` 100).

## Fitness

`zig fmt src build.zig` printed nothing and changed nothing (`git diff --numstat` unchanged after
it). `zig build && zig build test`: exit 0, `Build Summary: 31/31 steps succeeded; 499/499 tests
passed`. `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — `### Fitness: all gates pass`,
every gate row (gates only):

| fitness function | metric | value | threshold | result |
|---|---|---|---|---|
| build | build_ok | 1 | == 1 | pass |
| tests | test_ok | 1 | == 1 | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | pass |
| format | fmt_ok | 1 | == 1 | pass |
| function-length | fn_lines_max | 65 | <= 70 | pass |
| line-length | line_length_max | 100 | <= 100 | pass |
| assertion-density | assert_density | 2.0022371364653244 | >= 2 | pass |
| no-recursion | recursive_fns | 0 | <= 0 | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | pass |
| zero-dependencies | dependencies | 0 | <= 0 | pass |
| parse-errors | parse_errors | 0 | <= 0 | pass |
| tests-never-shrink | tests | 667 | no_decrease | pass |
| explicit-int-sizes | usize_count | 0 | no_increase | pass |
| layering | layer_violations | 0 | <= 0 | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | pass |
| registered-files | unregistered_files | 0 | <= 0 | pass |
| no-history-comments | history_refs | 0 | <= 0 | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | pass |
| todo-markers | todo_count | 0 | <= 0 | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease | pass |
| fuzz | fuzz_ok | 1 | == 1 | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase | pass |
| line-citations-never-grow | line_citations | 100 | no_increase | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.315 | pass |

Track rows that moved from round 1: `loc` 34145 → 34147 (the two added lines), `fuzz_edges` 823 →
888, `allocation_sites` 14, `pub_undocumented` 20, `tests` 667 static.

Mutation pass, run on this tree before any further edit, and the tree is byte-identical to it
(`git diff --numstat 0f68456` prints the `4 2` above and nothing else):

```
### Mutation: 68 of 70 mutants killed (lines changed since `426d27fbd03719f908376d1f243a7dc514bb45df`)

19 did not compile and count for nothing; 120 s.

No mutant survived.
```

with the two round-1 claims listed as claimed equivalent (`errdefer gpa.free(expected);` at
`src/cli/forward.zig:326`, `errdefer layer.deinit(gpa);` at `src/cli/forward.zig:406`);
`mutation.json`: `mutants_generated 89, mutants_planted 70, mutants_killed 68, mutants_survived 0,
mutants_equivalent 2, mutants_invalid 19`. No new claim was appended this round.

Acceptance, re-run on this tree
(`zig build run --prefix "$TMPDIR/zig-out" -- forward --check /home/erik/.local/share/factory/reference/m3`,
exit 0, 98 lines, empty standard error):

```
input max_abs 0e0 rel_l2 0e0
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered
ffn 1 route 157x86x320x19x165x225x60x131x427x128 x 10 differ
ffn 2 route 75x12x209x380x286x87x257x255x338x272 x 10 differ
ffn 3 route  x 0 missing
...
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
layer 3 missing
logits missing
```

Layer 0 is inside the tolerance `guidance.md` sets (`rel_l2 <= 2.0e-2`, `max_abs <= 5.0e-3`). The
route line is 10 ids against the capture's `ffn_moe_topk-0.bin`, one adjacent pair (130, 309)
transposed, so `reordered`; over the 48 `ffn` route lines the tally is 32 `differ`, 4 `reordered`,
12 `missing` (the 12 are the attention blocks, which run no FFN here). The `--json` rendering, same
directory with `--json` after the path (exit 0, 98 lines), first lines:

```
{"checkpoint":"input","max_abs":0e0,"rel_l2":0e0}
{"checkpoint":"ffn","layer":0,"ids":[71,215,32,286,130,309,342,160,46,226],"count":10,"expected":[71,215,32,286,309,130,342,160,46,226],"verdict":"reordered"}
{"checkpoint":"ffn","layer":1,"ids":[157,86,320,19,165,225,60,131,427,128],"count":10,"expected":[157,19,320,225,86,60,165,131,171,128],"verdict":"differ"}
```

(the third line above is `sed -n '3p' "$TMPDIR/check.json"` verbatim; `grep -c ""` prints 98 for
that file and 98 for the text rendering).

## Concerns

- **Assert-density headroom is one assert, not three, and removing one does not fail the gate.**
  `assert_density` is `2.0022371364653244` = 895 density asserts over `density_functions` 447
  functions of five lines or more; `894/447 = 2.0` exactly, which meets the `>= 2` threshold. So
  round 1's Concerns sentence "Removing an assert from these files without a replacement fails that
  gate" is false. The analyzer's `asserts` metric is 922 over all 550 functions and is not the
  density numerator: plan §2's "919 asserts over 446 functions" and §8's "2.0022 (922 over 447)"
  carry the same slip (`922/447 = 2.0626`, `919/446 = 2.0605`).
- **The rewritten assert pins window arithmetic, not a run-time property.** `ids.len ==
  expected.len` holds of every input the shipped code can build — both windows are `used` long — so
  it fires only when the two window expressions at `forward.zig:518-519` stop agreeing. That is
  what feedback item 2 asked it to hold (and what `print_route`'s own assert at line 111 relies on
  downstream); the plant in Deviation 1 shows the edit that makes it fire.
- **`block_checkpoint` is the tree's longest function at 65 lines** against the `fn_lines_max`
  threshold 70 — five lines of headroom for T-103.
- **The call-site argument swap in `keeps_same_experts(ids, expected)` is unpinable and unclaimed.**
  No operator of `fitness/mutate.sh` swaps one call's arguments for another's, so no mutant prints
  it, and `tests/equivalent_mutants.jsonl` records only mutants the pass prints; the swap is
  argued equivalent in round 1's Notes.
- **Layers 1 and 2 are far outside tolerance** (`rel_l2` 4.4e-1 and 3.7e-1) because PLE is missing;
  they run and report, and are judged by T-103. The 32 `differ` route lines are the router order
  the ggml matvec tasks (T-136..T-138) own.
- **`fuzz_edges` is a track metric and moved 823 → 888 between rounds** on a diff that touches no
  fuzzed code; treated as noise, as round 1's Notes did.
