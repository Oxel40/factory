# T-115 round 1 — implementer

## Summary

The four files came in already swept: the orchestrator's commit `6102fd8` ("T-115: the plan's
code, applied by the orchestrator") holds Appendices A–D written over them at the task base
`4e659bf`. I re-derived every acceptance clause of §6 from the tree, and changed three comments in
the kept text that the fence's prose makes false. No line of code, no test, no other file and no
golden byte changed: with comments stripped the four files are still byte-identical to the base.

§6 step 3, the code-unchanged check, base hash beside the tree's (`sed -E 's#[[:space:]]*//.*##' |
grep . | md5sum`):

```
compare        base f972e91436da8168d97a895609192031 now f972e91436da8168d97a895609192031 match yes
sample         base ff5a52b6e6e91f1c0ef59d9350c0e6d6 now ff5a52b6e6e91f1c0ef59d9350c0e6d6 match yes
ops_table      base 069b9c44e08517af47160bc729ce1dc8 now 069b9c44e08517af47160bc729ce1dc8 match yes
framing_test   base 71de60cf63b033b71b85fa10931ea8ae now 71de60cf63b033b71b85fa10931ea8ae match yes
```

§6 step 5, clause 1, the citation grep with string literals blanked — `0` four times:

```
tests/golden/compare.zig 0
tests/golden/sample.zig 0
tests/golden/ops_table.zig 0
tests/golden/framing_test.zig 0
```

The one base citation, `aux_bytes_per_value`'s `ggml/src/ggml.c:4285`, is now `ggml/src/ggml.c`,
`ggml_rope_impl`, and no line. Re-checked against Strata at `c77572806`: `ggml_rope_impl` starts at
4266 and 4285 inside it is `GGML_ASSERT(b->type == GGML_TYPE_I32);`.

§6 step 6, comment-only lines per file, base → now (with the file's line count and the lines
carrying a comment):

| file | lines | comment-only | lines with a comment |
| --- | --- | --- | --- |
| `tests/golden/compare.zig` | 443 → 391 | 98 → 46 | 140 → 83 |
| `tests/golden/sample.zig` | 588 → 464 | 228 → 104 | 292 → 168 |
| `tests/golden/ops_table.zig` | 154 → 129 | 54 → 29 | 60 → 35 |
| `tests/golden/framing_test.zig` | 294 → 282 | 31 → 19 | 62 → 50 |
| **sum** | **1 479 → 1 266** | **411 → 198** | **554 → 336** |

The fall is 213 comment-only lines, over half; §3 says 214 and the one-line difference is my added
header line in `ops_table.zig` (Deviations 1c).

§6 step 7: `zig fmt --check` on the four prints nothing (`fmt exit 0`), and
`awk 'length > 100'` on the four prints nothing (`long lines above (none if empty)`); the longest
line of the four is 100 columns.

§6 step 8, fresh-cache run (`ZIG_GLOBAL_CACHE_DIR=… ZIG_LOCAL_CACHE_DIR=… zig build test`):
`exit 0`, and the log holds 54 of the ulp reports the comparison tests print on purpose, which
shows the golden harness ran:

```
golden output[20504] bbb10b80 is 128 ulps from bbb10c00, 64 of 24576 differ
golden output[1330] 3e6dcd3a is 2 ulps from 3e6dcd3c, 6 of 2048 differ
golden output[0] 3f800000 is 3 ulps from 3f800003, 2 of 3 differ
golden output[0] ffffffff is 3212836864 ulps from 3f800000, 1 of 1 differ
```

The 19 test declarations of the four files are carried byte for byte (§7's list): 6 + 7 + 1 + 5,
and the `tests` metric is 538.

§6 step 10, the two lines `tests/golden/hc_mix_test.zig:407`'s `(sample.zig:355)` now covers. The
citing sentence is about the `UnknownOp` compare, and in this tree that compare and the comment
above the empty-section guard — base lines 353 and 354–356 — sit at:

```
$ awk 'NR>=260 && NR<=265 {printf "%d: %s\n", NR, $0}' tests/golden/sample.zig
260:     // A file of this framing holds one case kind, so there is no table of known ids to look
261:     // the id up in: anything but the one the file is named for is a corrupt header.
262:     if (op_id != expected) return error.UnknownOp;
263:     // A case with an empty section is refused before its counts are measured against the limits:
264:     // a header with no positions and a huge element count is an empty case, not a big one.
265:     if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase;
```

So the compare is line 262 and that comment is lines 263–264, exactly the two numbers §2 states;
`(sample.zig:355)` names the compare and is now 93 lines off (355 − 262). `hc_mix_test.zig` is not
in this task's list (§9), and it is not edited.

§8's metrics, measured on this tree by `fitness/run.sh . "$TMPDIR/fitness"` (exit 0, every gate
pass), against the plan's predicted value:

| metric | base (plan) | with the fences (plan) | this tree | predicted |
| --- | --- | --- | --- | --- |
| `comment_ratio` | 0.341 | 0.336 | 0.336 | 0.336 |
| `line_citations` | 123 | 122 | 122 | 122 |
| `citations_bad` | 0 | 0 | 0 | 0 |
| `symbols_bad` | 1 | 1 | 1 | 1 |
| `tests` | 538 | 538 | 538 | 538 |
| `assert_density` | 2.0924 | 2.0924 | 2.0923566878980893 | 2.0924 |
| `fn_lines_max` | 65 | 65 | 65 | 65 |
| `line_length_max` | 100 | 100 | 100 | 100 |
| `history_refs` | 0 | 0 | 0 | 0 |
| `pub_undocumented` | 20 | 20 | 20 | — |
| `loc` | 27 822 | 27 608 | 27 609 | 27 608 |
| `usize_count` | — | — | 0 | 0 |
| `layer_violations`, `unreferenced_files`, `unregistered_files`, `todo_count`, `parse_errors`, `recursive_fns`, `unbounded_loops`, `swallowed_errors`, `vacuous_asserts` | 0 | 0 | 0 | 0 |

## Files changed

The sweep itself is in the orchestrator's commit `6102fd8`; my working-tree edits are three
comments in it (`git diff --stat` against `HEAD`):

```
 tests/golden/compare.zig   | 2 +-
 tests/golden/ops_table.zig | 3 ++-
 tests/golden/sample.zig    | 2 +-
 3 files changed, 4 insertions(+), 3 deletions(-)
```

Against the task base, `git diff --numstat 4e659bf -- <the four files>`:

```
42	94	tests/golden/compare.zig
5	17	tests/golden/framing_test.zig
18	43	tests/golden/ops_table.zig
75	199	tests/golden/sample.zig
```

`git status --short` after the last `zig fmt src build.zig` (which changed nothing):

```
 M tests/golden/compare.zig
 M tests/golden/ops_table.zig
 M tests/golden/sample.zig
```

No other file in the tree is modified: `src/`, `bench/`, `build.zig`, `build.zig.zon`, the
generators under `tests/golden/gen/`, every golden `.bin`, and the five golden test files of T-129
and T-130 are untouched.

## Deviations from the plan

§5 ends "Everything else the sweep keeps is the base sentence with whole clauses removed, never
reworded". Three kept sentences are false as written, so each is repaired with the fewest words
that make it true (acceptance: change a comment only where it is wrong). Each fix and the command
that shows the sentence false:

1. **`tests/golden/compare.zig`, file header.** The fence says "`ops_test.zig` concatenates them
   with `++`" — "them" being the three embedded goldens. Only `matvec_bin` is ever an operand of
   `++`; `rms_norm_bin` and `swiglu_bin` are not:

   ```
   $ grep -n 'rms_norm_bin\|matvec_bin\|swiglu_bin' tests/golden/ops_test.zig
   33:const rms_norm_bin = compare.rms_norm_bin; // the three golden files, embedded by `compare.zig`
   34:const matvec_bin = compare.matvec_bin;
   35:const swiglu_bin = compare.swiglu_bin;
   230:    @memcpy(&rms, rms_norm_bin);
   252:    @memcpy(&wide_a, matvec_bin[0..33_424]);
   300:        first_case(rms_norm_bin[0 .. sample.case_header_bytes - 1], .f32),
   419:    const six = matvec_bin ++ matvec_bin[0..33_424];
   424:    try std.testing.expectError(error.CasesCountTooLarge, drain(matvec_bin ++ matvec_bin, null));
   427:    var walk = try sample.Cases.init(matvec_bin, null);
   450:    var cut = try sample.Cases.init(matvec_bin[0..229_712], null);
   463:        first_case(rms_norm_bin[0 .. 30_736 - 1], .f32),
   511:    assert(sample.checksum(rms_norm_bin) != sample.checksum(swiglu_bin));
   512:    assert(sample.checksum(swiglu_bin) != sample.checksum(matvec_bin));
   ```

   → "because `ops_test.zig` concatenates `matvec_bin` with `++`, which needs `@embedFile`'s
   arrays."
2. **`tests/golden/sample.zig`, `op_case_count`.** The fence says "Cases one file of this framing
   holds". Six files of that framing hold cases (§9's table: `mrope.bin`, `router.bin`,
   `conv1d.bin`, `gdn_step.bin`, `dense_attn.bin`, `hc_mix.bin`, kinds 0–5), five of them two and
   `dense_attn.bin` three:

   ```
   $ grep -rn 'op_case_count' tests/golden/*.zig | grep -v 'sample.zig:'
   tests/golden/conv1d_test.zig:163:    try std.testing.expectEqual(@as(u32, 2), sample.op_case_count);
   tests/golden/dense_attn_test.zig:180:    assert(cases.len == sample.op_case_count_max); // the widest walk the framing allows
   tests/golden/gdn_step_test.zig:99:    assert(cases.len == sample.op_case_count);
   tests/golden/hc_mix_test.zig:140:    assert(cases.len == sample.op_case_count);
   tests/golden/mrope_test.zig:106:    assert(cases.len == sample.op_case_count);
   tests/golden/router_test.zig:789:    try std.testing.expectEqual(@as(u32, sample.op_case_count), walked); // both cases of the file
   ```

   → "Cases most files of this framing hold: the rope file's query and key. Units: cases."
   (5 of the 6; `op_case_count_max` of 3 is pinned by `dense_attn_test.zig:180`, and its own
   comment "one above what the rope file holds" is true.)
3. **`tests/golden/ops_table.zig`, file header.** The fence ends "the tests walk this table for
   everything". They do not: four of its ten rows are embedded a second time, and each per-op test
   keeps its own case table.

   ```
   $ grep -rn '@embedFile("ops/' tests/golden/*.zig | grep -v ops_table.zig
   tests/golden/compare.zig:15:pub const rms_norm_bin = @embedFile("ops/rms_norm.bin");
   tests/golden/compare.zig:16:pub const matvec_bin = @embedFile("ops/matvec.bin");
   tests/golden/compare.zig:17:pub const rms_norm_bin… (three of the ten rows)
   tests/golden/hc_mix_test.zig:28:const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin"); // `++` below needs the array type
   ```

   → "the tests read the names, the lengths, the byte total from it", which is what they do:
   `ops_test.zig:56` (each row's length against the per-file bound), `:159` (`file_bytes` against
   the embedded length), `:167` (`total_sentence` in the generated README), `:170` (`total_bytes`
   against the budget), `:552` (every row named by the README).

   Cost: one extra comment line, so `ops_table.zig` measures 129 lines and 29 comment-only where
   §3 and §6 step 6 say 128 and 28, the sum is 198 not 197, and `loc` measures 27 609 where §8 and
   the `fitness-prediction` block say 27 608. Everything else in those tables holds.

No string literal was edited: the four files hold none (§2 measured "in string literals 0", and the
citation grep of step 5 blanks them and still prints `0`). No test, helper, constant, alias or
`assert` was added, no file split or renamed, no `Ported from` line added, `tests/equivalent_mutants.jsonl`
untouched, and no whole-tree mutation pass run.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` — exit 0, `### Fitness: all gates pass`.
Every gated row: `build_ok 1`, `test_ok 1`, `fmt_ok 1`, `fn_lines_max 65`, `line_length_max 100`,
`assert_density 2.0923566878980893`, `recursive_fns 0`, `unbounded_loops 0`, `swallowed_errors 0`,
`vacuous_asserts 0`, `dependencies 0`, `parse_errors 0`, `tests 538`, `usize_count 0`,
`layer_violations 0`, `import_cycles 0`, `unreferenced_files 0`, `unregistered_files 0`,
`history_refs 0`, `inspect_real_ok 1`, `todo_count 0`, `alloc_untested_files 0`, `fuzz_tests 6`,
`fuzz_ok 1`, `golden_regen_ok 1`, `citations_bad 0`, `symbols_bad 1`, `line_citations 122`,
`comment_ratio 0.336`, `pub_undocumented 20`, and the four `mutation-*` rows pass. Full table pasted
in the run log; the only `symbols_bad` line it prints is the pre-existing
`src/cli/inspect.zig:134 dual_hidden_size`, outside the four files (§2, §8).

Mutation pass, the command the prompt shows, run on the final tree:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh \
      . "$TMPDIR/mutation" 4e659bf1c234fcf1aafa50b4057ac65cbd94a4d3
### Mutation: 0 of 0 mutants killed (lines changed since `4e659bf1c234`)

None of the 3 mutants compiled, so no test was checked; 6 s.

No mutant survived.
mutate exit 0
$ jq '{mutants_generated,mutants_planted,mutants_killed,mutants_survived,mutants_equivalent,mutants_invalid,mutation_score,seconds}' "$TMPDIR/mutation.json"
{
  "mutants_generated": 3,
  "mutants_planted": 0,
  "mutants_killed": 0,
  "mutants_survived": 0,
  "mutants_equivalent": 0,
  "mutants_invalid": 3,
  "mutation_score": null,
  "seconds": 6
}
```

No survivor, so nothing is claimed in `tests/equivalent_mutants.jsonl` — and §9 forbids claiming an
equivalent mutant for a comment-only diff, which this is: with comments stripped all four files are
byte-identical to the base (the md5 table above).

Gates: **all pass**.

## Concerns

- The mutation pass generated 3 mutants and none compiled (`mutants_invalid 3`, `mutants_planted 0`),
  so it measured nothing about this diff; that matches §8's row for a comment-only change. The pin
  on these four files is the 538 existing tests, which ran green on a fresh cache.
- `symbols_bad 1` is `src/cli/inspect.zig:134 dual_hidden_size`, outside this task. It has been
  there since before the base and no task in this split owns `src/cli/`.
- Two kept comments state less than the base sentence they come from, and I left them because they
  are true as written: `sample.zig`'s `aux_bytes_per_value` names the rope, router and conv kinds
  although `read_op_case` prices every kind of that framing at that one constant of 4 bytes a
  value, and its `read_op_case` comment still says "there is no table of known ids to look the id
  up in" while `ops_table.zig` holds the kinds a reader may ask for. Either could be a one-line fix
  in a later sweep of `sample.zig`; neither is wrong enough to warrant a rewrite here.
- `(sample.zig:355)` at `hc_mix_test.zig:407` stays stale (93 lines off) by §9; T-116 owns that
  file.
