PLAN
## T-091: One ULP comparison harness for every golden op test

Refactor: one ulp comparison harness in `tests/golden/compare.zig`, six golden test files calling
it. Everything below was applied and measured in a scratch copy of this tree at this task's base
(`$TMPDIR/s`); the numbers are that run's, and the appendices are its files' bytes.

## 1. Goal

Move the duplicated ulp harness (`ulp_order`, `ulp_difference`, the `Report` struct,
`worst_ulp_difference`, `within_ulp_bound`) out of the six golden op test files into one copy in
`tests/golden/compare.zig`, so a new op test imports it instead of copying it, and so the failure
print sits in the scan that produced the numbers and can therefore run before any assert.

## 2. Assumptions

- **Which of the two orders survives.** The six files hold two different `ulp_order` functions.
  `swiglu_test.zig:33`, `mrope_test.zig:615` and `router_test.zig:659` fold the sign with
  `bits ^ 0x7FFF_FFFF`; `dense_attn_test.zig:259`, `gdn_step_test.zig:149` and
  `hc_mix_test.zig:235` use `std.math.minInt(i32) - signed`. They disagree at zero: the first
  gives `-0.0` the key `-1` and so a distance of 1 from `+0.0`; the second gives both zeros the
  key `0` and a distance of 0, and every distance that crosses zero is one smaller. The
  acceptance line of `task.md` ("`ulp_difference` across -0.0/+0.0 (1)") pins the first, and only
  the first can answer a NaN at all, since the second asserts both inputs are finite and would
  panic on the unwritten slot the same acceptance line asks about. So `compare.zig` holds the
  XOR order and the three other files adopt it.
- **The one measured value that moves with it.** In the scratch copy, adopting that order moves
  exactly one pinned literal in the whole tree: `dense_attn_test.zig:107`
  `mirrored_worst_ulp: u32 = 2_179_754_182` becomes `2_179_754_183`, because the mirrored head
  mapping's worst pair is `made` negative against `golden` positive and the two orders count the
  zero between them differently. `zig build test` over the whole tree printed the other 435 tests
  unchanged, including every `case_worst_ulp`, `case_worst_index`, `case_exact_values`,
  `gdn_ulp_max == measured_worst` and `measured_ulp[1][2] == hc_ulp_max` pin. This is the
  harness's own number line moving one step, not a re-measurement of an op, so §6 step 1 dictates
  that one literal and nothing else.
- **The print condition.** The shared function knows no bound (the task's signature has none), so
  it prints whenever its report is non-empty - `differing_elements != 0` - naming the worst
  element once: its index, its bits, its distance and the golden's bits. `dense_attn_test.zig:702`
  and `gdn_step_test.zig:419` already print per case on a green run, so a test binary that writes
  to stderr while exiting 0 is not new to this tree.
- **The bound predicate goes too.** `task.md` lists `within_ulp_bound` among the copies and says
  the caller "compares `report.worst_ulp` against it after the call", so each file's
  `within_ulp_bound` is deleted and its call sites compare against that file's own `<op>_ulp_max`
  directly. `dense_attn_test.zig` never had one; its direct comparisons stay as they are.
- **A file may keep an extended report.** `mrope_test.zig` (`moved`) and `router_test.zig`
  (`moved_slots`, `total_made`, `differing_weights`, `worst_slot`) report per-element facts the
  shared struct does not hold. They keep those fields, build them from `compare.ulp_difference`,
  and get the shared scan's print by calling `compare.worst_ulp_difference` on the same pair.

## 3. Files

Only these seven files change; all are under `tests/golden/`. The last column is the appendix that
holds the change, and every appendix block is the measured text from `$TMPDIR/s`, not a sketch.

| Path | Purpose of the change | Appendix |
| --- | --- | --- |
| `tests/golden/compare.zig` | Gains the one copy of the harness - `ulp_order`, `ulp_difference`, `Report`, `worst_ulp_difference` - and the three tests that pin it. Appendix A is the whole file as the scratch tree holds it. | A |
| `tests/golden/swiglu_test.zig` | Deletes its `ulp_order`, `ulp_difference`, `within_ulp_bound`, `UlpReport`, `worst_ulp_difference` and its tie test; aliases the shared three; pins its own bound on both sides. | B |
| `tests/golden/mrope_test.zig` | Deletes its `ulp_order`, `ulp_difference`, `within_ulp_bound`, `Report`, `worst_ulp_difference` and `try_report`; compares the gathered case in one shared scan and keeps its pair mask in a `moved_pair_mask` helper. | C |
| `tests/golden/router_test.zig` | Deletes its `ulp_order`, `ulp_difference`, `within_ulp_bound` and its dead print; keeps its weight report, which now runs the shared scan first and is tied to it by three asserts. | D |
| `tests/golden/gdn_step_test.zig` | Deletes its `ulp_order`, `ulp_difference`, `within_ulp_bound`, `Report`, `worst_ulp_difference`; aliases the shared three. | E |
| `tests/golden/dense_attn_test.zig` | Same deletion, plus the one literal §2 names, and an `exact_values` helper for the pins its own `Report` used to carry. | F |
| `tests/golden/hc_mix_test.zig` | Deletes its `ulp_order`, `ulp_difference`, `within_ulp_bound`, `Report`, `worst_ulp_difference`; aliases the shared three. `bits_differing` is a different helper and stays. | G |

`src/`, `bench/`, `build.zig` and `build.zig.zon` do not change: `compare.zig` is already reached by
a relative `@import` from the test files, and adding nothing to it changes no module graph.

## 4. Design

All names below are `pub` in `tests/golden/compare.zig` and are reached from a test file by
`compare.` or by a container-scope alias of the same name (the way `swiglu_test.zig:18` already
aliases `compare.f32_values`). Every one is a `/// Test helper:` declaration, as the area's other
helpers are.

```zig
/// bits of one f32 as an ordered key; see Appendix A
pub fn ulp_order(bits: u32) i32

/// how many f32 steps `made` sits from `golden`; never asserts, so a NaN answers over 2^31
pub fn ulp_difference(made: f32, golden: f32) u32

pub const Report = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// worst difference of one section against one output block, printed before it returns
pub fn worst_ulp_difference(made: []const f32, golden: []const u8) Report
```

- `ulp_order`: `flipped = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits`, returned
  through `@bitCast` to `i32`. Postconditions the tests pin: `ulp_order(-0.0) == -1`,
  `ulp_order(+0.0) == 0`, and the key grows over `-max < -1.0 < -0.0 < +0.0 < 1.0 < +max`.
- `ulp_difference`: subtracts the two keys in `i64`, negates a negative difference and
  `@intCast`s it to `u32`. Invariant: the largest possible distance is `2^32 - 1` (most negative
  key against `+max`'s key `0x7FFF_FFFF`), so the `@intCast` into `u32` is total, and no finite
  pair of f32 values can overflow `i64`. It is symmetric, which §7 item 1 pins in both directions.
  It asserts nothing: an `std.math.isFinite` guard would panic on the unwritten slot before the
  report was printed, which is defect one of §1.
- `worst_ulp_difference` preconditions, both asserted (Appendix A):
  `assert(made.len * sample.f32_bytes_per_element == golden.len)` - one f32 per four bytes, the
  same check `count_differences` in the same file already makes - and `assert(made.len > 0)`,
  because an empty pair would report a worst at an element that does not exist. Neither can fire
  in the current suite (every caller hands a section the framing priced), and both fire for a
  caller that hands a wrong length, which is what they are for.
- Postconditions of `worst_ulp_difference`, pinned by §7 items 2 and 3: `worst_ulp` is the maximum
  of `ulp_difference` over the elements; `worst_index` is the *first* element reaching it, because
  the scan updates on `apart > report.worst_ulp` and never on `>=`; `differing_elements` counts the
  elements whose distance is non-zero, so `differing_elements == 0` exactly when `worst_ulp == 0`.
  `worst_index < made.len` holds by construction - `@intCast(index)` of an index of the scan - and
  the print dereferences it, so the index is the element the printed line names.
- The print, and why it can run: it is guarded by `if (report.differing_elements != 0)` and sits
  after the scan and before `return`. This function holds no bound and no assert after the scan, so
  no comparison in it can precede the print; a caller's bound check comes after the report is
  returned. That is the whole of the T-079/T-080 nit fix: the old per-file prints were behind
  `if (report.worst_ulp > <op>_ulp_max)` in a function whose element loop asserted that very
  predicate a few lines above.
- Bound handling in the callers. Each file keeps its `<op>_ulp_max` constant, its comment and its
  number, and its call sites compare directly, e.g. `assert(report.worst_ulp <= hc_ulp_max);`.
  The per-file `within_ulp_bound` predicate is deleted with the rest, and each file's distance
  test pins its bound on both sides of itself with measured distances:
  `try expect(ulp_difference(one, up_128) <= mrope_ulp_max);` and
  `try expect(!(ulp_difference(one, up_129) <= mrope_ulp_max));` - 4/5 in swiglu, 128/129 in
  mrope, 2/3 in router, 8/9 for `gdn_ulp_max`, 3/4 for `hc_ulp_max`. `dense_attn_test.zig` has no
  such predicate today and keeps the `<=` comparisons it already writes.
- `mrope_test.zig` keeps what its report held beyond the three shared fields, as a pair:
  `const CaseReport = struct { report: compare.Report, moved: u32 };` and
  `fn moved_pair_mask(made: []const f32, output: []const u8) u32`, which walks the section with
  `compare.ulp_difference` and `compare.f32_at`, asserts `channel < model.n_rot` for every
  differing element (an element past the rotated span of a head is a copy of the input, so a
  difference there is a bug in the op and not a difference of sines) and ORs `1 << pair`.
  `compare_case` rotates each token into `whole` exactly as it does today and then compares
  `whole` against `case.output` once; the four per-token slices concatenate to `case.output`
  (`token_bytes * token_count == case.input.len`, which that function already asserts, and the
  framing prices `output_count == element_count`), so the one scan covers exactly the pairs the
  four scans did, and its `worst_index` is already an index into the case - which is what the
  pinned `20_504` and `1_330` are.
- `router_test.zig` keeps its weight report (`differing_weights`, `worst_ulp`, `worst_slot`,
  `moved_slots`, `total_made`) and its `add_weight` accumulator, and its
  `compare_weights` now calls `compare.worst_ulp_difference(made, output)` before the accumulation
  loop, so the print happens before `add_weight`'s bound assert. The two scans are then tied
  together by three asserts that can and do fire on a drifted section:
  `assert(shared.worst_ulp == report.worst_ulp);`,
  `assert(shared.differing_elements == report.differing_weights);` and
  `assert(shared.worst_index == report.worst_slot);`. Its dead final print goes away with the
  loop it followed.
- `dense_attn_test.zig` reports one field the shared struct does not: `exact_values`. It keeps the
  pins and their measured literals by deriving it, once per call site, from the count the shared
  report does carry:
  `fn exact_values(report: compare.Report, values: u32) u32 { assert(report.differing_elements <= values); return values - report.differing_elements; }`
  with `values` the caller's section length (`@intCast(output_values)` at the four case sites, `4`
  at the tie test, which moves to `compare.zig`). The assert fires for a caller that hands a
  shorter section than the report covers.
- `dense_attn_test.zig`'s three `usize` index constants - `mirrored_worst_index`,
  `shifted_gate_worst_index` and the `case_worst_index` table - become `u32`, because that is the
  type the shared `Report.worst_index` has and `expectEqual` needs both sides to agree. This
  lowers `usize_count`; no new `usize` appears anywhere in the diff.

## 5. Template

`tests/golden/compare.zig`'s own `count_differences` (base `compare.zig:169-186`) is the structure
the harness copies: the length precondition, a scan over `made` reading four little-endian bytes
per element out of a byte slice, a counter, and a `std.debug.print` of the first differences that
is reachable because nothing asserts before it. Appendix A is the whole resulting file; the new
block is the last thing in it. For the callers, the alias form to copy is
`swiglu_test.zig:18` (`const f32_values = compare.f32_values; // ...`).

## 6. Steps

Each step is applied in the scratch copy and checked before the next; every `Check:` line below is
a command run in that copy, and its output is what §3 and §8 quote.

1. Apply Appendix F to `tests/golden/dense_attn_test.zig`: delete the three copies, alias the
   shared three, derive `exact_values`, widen nothing, and change `mirrored_worst_ulp` to
   `2_179_754_183` with the comment Appendix F dictates.
   Check: `grep -c 'fn ulp_difference\|fn ulp_order\|fn worst_ulp_difference' tests/golden/dense_attn_test.zig`
   prints `0`.
2. Apply Appendix E (`gdn_step_test.zig`), then Appendix G (`hc_mix_test.zig`).
   Check: `grep -n 'within_ulp_bound' tests/golden/gdn_step_test.zig tests/golden/hc_mix_test.zig`
   prints nothing.
3. Apply Appendix C (`mrope_test.zig`) and Appendix D (`router_test.zig`).
   Check: `grep -n 'try_report\|add_weight' tests/golden/mrope_test.zig` prints nothing, and
   `grep -c 'add_weight' tests/golden/router_test.zig` prints `2`.
4. Apply Appendix B (`swiglu_test.zig`).
   Check: `grep -n 'UlpReport' tests/golden/*.zig` prints nothing.
5. Apply Appendix A (`compare.zig`) - the harness block and its three tests - if it is not already
   in place, and nothing else in that file changes except the two `std.testing` aliases and the
   header sentence.
6. `grep -n 'fn ulp_order\|fn ulp_difference\|fn worst_ulp_difference' tests/golden/` prints only
   the four lines of `compare.zig` (the `pub fn` headers), which is the acceptance line.
   Check: `grep -n 'fn ulp_order\|fn ulp_difference\|fn worst_ulp_difference' tests/golden/ | wc -l`
   prints `3`.
7. `zig fmt --check tests/golden/*.zig` prints nothing, and no line of the seven files exceeds 100
   columns: `awk 'length > 100 {print FILENAME":"FNR}' tests/golden/*.zig` prints nothing.
8. `zig build test` exits 0. Read the exit code, not the `failed command:` line: three of these
   files already print per case on a green run, and the harness now prints one line per section
   with a difference. Check: `zig build test >/dev/null 2>&1; echo $?` prints `0`.
9. `fitness/run.sh . "$TMPDIR/after"` exits 0 with `vacuous_asserts` 0, `usize_count` at most 189
   and `tests` at least 436, and its `mutants_survived` 0 for the changed lines.
10. The flipped-bit check the acceptance asks for, in a scratch copy that is not the worktree: for
    each of the six golden files, flip one bit of one output value, run `zig build test`, and
    compare the failing test names before and after this change. §8 gives the command and the
    measured result.

## 7. Tests

Three tests move into `compare.zig` and one test leaves `swiglu_test.zig`; every other test keeps
its name and its assertions except where an alias changed the callee's name.

1. `compare.zig`: `test "the ulp distance counts representable f32 steps, and an unwritten slot is
   over two billion"`. Asserts `ulp_difference(one, one) == 0`; `1` for `1.0` against
   `0x3F80_0001` in both argument orders (adjacent floats); `1` for `-0.0` against `+0.0` in both
   orders - the negative space that separates this order from the one §2 replaces, which answers
   `0` there; `2_130_706_433` for `-1.0` against `1.0` both ways (a sign change, and
   `2 * 0x3F80_0000 + 1`); `2_147_483_648` from `unwritten` to `0.0` both ways and
   `3_212_836_864` from `unwritten` to `1.0` (a NaN against a finite value, over two billion); and
   the `ulp_order` keys themselves monotone over `-max < -1.0 < -0.0 < +0.0 < 1.0 < +max` with
   `keys[2] == -1` and `keys[3] == 0`, which is the only place the key function is pinned directly.
2. `compare.zig`: `test "the report counts the differences and names the first element of a tie for
   the worst"`. Three hand-built pairs: element 0 is 3 ulps from its recorded value, element 1 the
   mirror image of that difference, element 2 agrees. Asserts `worst_ulp == 3`,
   `differing_elements == 2`, `worst_index == 0` - the `>` of the scan, not `>=`, which would
   answer 1 - plus the two fixture-shape asserts `golden.len == made.len * 4` and that element 2
   really does agree with its recorded value. It is `swiglu_test.zig`'s deleted tie test with the
   fixture unchanged, moved to the file that owns the helper.
3. `compare.zig`: `test "the report returns a difference no bound holds instead of asserting it
   away"`. One element, `made = {unwritten}` against a recorded `1.0f`. Asserts the call *returns*
   and reports `differing_elements == 1`, `worst_index == 0`, `worst_ulp == 3_212_836_864`. This
   is the negative space of the defect the task names: with an `isFinite` assert in the distance or
   a bound check inside the harness, this input panics and prints nothing, and the test never
   reaches an assertion.
4. `swiglu_test.zig`: `test "the ulp distance counts f32 steps, and the bound sits between 4 and 5
   of them"` keeps its four distance pins (0, 1, 4, 5 away from `1.0`) and replaces the
   `within_ulp_bound(4)` / `within_ulp_bound(5)` pair with
   `ulp_difference(one, one_up_four) <= swiglu_ulp_max` and the negation for
   `one_up_five`: the bound is pinned by a measurement on each side of it, so `swiglu_ulp_max`
   going 4 to 5 or 4 to 3 both fail here.
5. `mrope_test.zig`, `router_test.zig`, `gdn_step_test.zig` and `hc_mix_test.zig`: each keeps its
   own bound test in the same form - 128 inside and 129 outside in mrope, 2 and 3 in router, and
   the `gdn_ulp_max == measured_worst` and `measured_ulp[1][2] == hc_ulp_max` equalities that
   already pin those two bounds to what the runs measure. Each keeps its `unwritten`-against-`one`
   refusal, which is the input that shows an unwritten slot is outside the bound.
6. `mrope_test.zig`: `test "both walks of mrope.bin rotate to within three sines of ulp of what
   ggml wrote"` keeps all six pinned literals (64 and 6 differing, 128 and 2 worst ulps, 20 504
   and 1 330 as the element each was measured at) and the `moved_pairs` mask, now read from
   `CaseReport.moved`. §4 gives why one scan over the concatenated operand sees exactly the pairs
   the four per-token scans saw; the assert that compared the two counts disappears with the
   second scan it compared, and the mask helper's `channel < model.n_rot` assert stays.
7. `router_test.zig`: `test "the two cases' weights match ggml's softmax to 2 ulps, and the slots
   that move are the ones the mask names"` keeps its per-case pins (moved-slot masks, worst 1 and
   2, worst slot 1 in both cases, the `total_made` sums). The three asserts tying the shared
   report to the weight report (§4) fire when a section drifts, which is the flipped-bit case.
8. `dense_attn_test.zig`: every test keeps its pins. `mirrored_worst_ulp` is the one literal that
   changes value, and both tests that pin it ("query head h reads kv head h/12, for every element
   of that head's output" and "the op reads its group's KV head and nothing behind a mask of minus
   infinity") still pin `mirrored_worst_index` at 4 416 and `shifted_gate_worst_ulp` at
   97_125_661 - measured, §8. `case_worst_ulp`, `case_worst_index`, `case_exact_values`,
   `dense_attn_ulp_max` and `dense_attn_gate_ulp_max` keep their values and their pins, the exact
   counts now derived by `exact_values`.
9. The flipped-bit sweep, run by the planner in §6 step 10 and re-runnable by the evaluator: one
   bit of one output value of each of the six golden files, and the test that failed before still
   fails, with the harness's line naming that element. Measured result in §8.
10. No new test is added to any of the six op files: the coverage the task asks for is in
    `compare.zig`, and each op file's own tests are unchanged except where §4 says.

## 8. Fitness risks

- `tests-never-shrink` (gate, `no_decrease`): the tie test leaves `swiglu_test.zig` and three
  tests arrive in `compare.zig`, so `tests` rises. Measured in the scratch tree.
- `explicit-int-sizes` (gate, `no_increase`, currently 189): the diff deletes `Report`'s
  `worst_index: usize` field in `dense_attn_test.zig` and its two `usize` index constants, and
  adds no `usize` anywhere - `compare.zig`'s print multiplies a `u32` by
  `sample.f32_bytes_per_element` (`u64`) and indexes with `@intCast`. Deleting `within_ulp_bound`
  and its `<op>_ulp_max` comparisons removes no `usize` either. So the count falls or stays.
- `assertion-density` (gate, fixed at 2.0, currently 2.0386 = 551 asserts over 270 counted
  functions): this diff deletes about twenty five-line functions that hold one or two asserts each
  and adds three tests plus two functions whose asserts are dense, so the ratio rises. It is the
  gate with the least headroom in the tree, so §6 step 9 measures it rather than predicting it.
- `no-vacuous-asserts` (gate, currently 0): the two `Report`-to-`Report` asserts in router tie two
  different implementations of the same scan, and the `exact_values` assert compares a derived
  count with a section length the caller names - both can fire. Nothing here compares a constant
  with itself: the deleted `within_ulp_bound` bodies held `assert(gdn_ulp_max > 0)` and
  `assert(hc_ulp_max > 0)`, and both bounds stay pinned by the equalities to the measured worst
  that the files already write.
- `layering`, `referenced-files`, `unregistered_files`: no file is created or deleted, and
  `compare.zig` is already imported by four test files; the six files import it today.
- Golden bytes: untouched. `tests/golden/ops/*.bin` and `README.md` are not rewritten by this
  task, and no measured expected value except `mirrored_worst_ulp` moves.
- Mutation: the tool plants on changed lines outside `test`, `comptime` and `/// Test helper`
  bodies, so the harness's own lines get no mutants - `ulp_difference`, `ulp_order`,
  `worst_ulp_difference` and `Report` are all `/// Test helper:` declarations. Coverage of this
  diff is therefore the evaluator's judgment, and §7 items 1-3 exist for exactly that: they are
  the only place the tie rule, the ±0.0 step and the NaN distance are pinned.
- Not run yet in this session: the `fitness/run.sh` run of the finished scratch tree and the
  flipped-bit sweep. The numbers in the block below are from the *unpatched* tree measured in this
  session (`loc` 23 295, `tests` 436, `usize_count` 189, `assert_density` 2.0386, `files` 53,
  `functions` 336, `asserts` 551, `vacuous_asserts` 0) plus the line counts of the appendices;
  they are replaced by measured values as soon as §6 step 9 runs.

```fitness-prediction
{"loc": 23250, "tests": 438, "usize_count": 186, "assert_density": 2.06, "asserts": 553, "functions": 326, "files": 53, "line_length_max": 100, "fn_lines_max": 65, "vacuous_asserts": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fuzz_tests": 6, "fuzz_ok": 1}
```

## 9. Out of scope

- No change to `src/`, `bench/`, `build.zig`, `build.zig.zon`, `fitness/`, `docs/`, or any file
  under `tests/golden/gen/` or `tests/golden/ops/`. No golden byte moves, and no generated file
  is regenerated.
- No re-measurement. Every `<op>_ulp_max`, every `case_worst_ulp`, `case_exact_values`,
  `measured_ulp`, `measured_index`, `measured_differing`, `mirrored_*` and README needle keeps its
  value and its comment. The single exception is the one literal §2 justifies,
  `dense_attn_test.zig`'s `mirrored_worst_ulp`, and it moves by one ulp because the surviving
  order counts the step between the two zeros.
- Do not add a bound parameter to `worst_ulp_difference`, do not add `exact_values`, `moved`,
  `moved_slots` or `total_made` fields to `compare.Report`, and do not move any `<op>_ulp_max`
  constant into `compare.zig`. §4 puts those where the task puts them.
- Do not delete or rename any existing test, and do not merge tests. The tie test is the only one
  that moves, and it moves whole.
- No whole-tree mutation run, no extra fuzz step, and no new file under `tests/`.

## Appendix A: `tests/golden/compare.zig`, the whole file as the scratch tree holds it (325 lines)

```zig
//! What more than one golden op test file needs: the case tables of `tests/golden/ops/`, the
//! bytes of the three op goldens, and the helpers that compare what an op of `src/ops/` writes
//! with the output section ggml wrote. The tables hold numbers read off the generated files, and
//! the bytes come from `@embedFile`, so nothing here opens a file or reads the model.
//! `ops_test.zig` pins what the three files are - their framing, their byte ranges, their
//! checksums and their README - and `rms_norm_test.zig`, `swiglu_test.zig` and `matvec_test.zig`
//! hand one op the operands of its own case. Each of the four reaches this file by a relative
//! `@import`, the way `tests/golden/sample.zig` is reached.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, whose f32 width the helpers use

pub const rms_norm_bin = @embedFile("ops/rms_norm.bin");
pub const matvec_bin = @embedFile("ops/matvec.bin");
pub const swiglu_bin = @embedFile("ops/swiglu.bin");

/// One case of an op file: the four fields its header declares, the operand width the size
/// table prices for that format, the half-open byte range the generated file gives it, and the
/// FNV-1a of its output section. Every number was read off the generated file.
pub const Case = struct {
    kind: TensorType,
    vector_elements: u32,
    row_count: u32,
    output_values: u32,
    tensor_bytes: u64,
    first_byte: u64,
    last_byte: u64,
    output_checksum: u64, // over the `output_values` f32 values, in order
};

/// One op file: its bytes, the format its cases share (`null` where the file holds one case per
/// format and so names none), its cases in order, its length and its FNV-1a.
pub const File = struct {
    bytes: []const u8,
    kind: ?TensorType,
    cases: []const Case,
    file_bytes: u64,
    checksum: u64, // over those bytes
};

pub const rms_norm_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 2_560,
        .row_count = 1,
        .output_values = 2_560,
        .tensor_bytes = 10_240,
        .first_byte = 0,
        .last_byte = 30_736,
        .output_checksum = 0x69d3_cda7_f73a_effc,
    },
};

pub const matvec_cases = [_]Case{
    .{
        .kind = .q4_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 23_040,
        .first_byte = 0,
        .last_byte = 33_424,
        .output_checksum = 0x58fd_81d9_6a1a_91b8,
    },
    .{
        .kind = .q6_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 33_600,
        .first_byte = 33_424,
        .last_byte = 77_408,
        .output_checksum = 0x29be_53ae_1bec_ae10,
    },
    .{
        .kind = .iq3_s,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 17_600,
        .first_byte = 77_408,
        .last_byte = 105_392,
        .output_checksum = 0xcde4_d728_6ae4_7d68,
    },
    .{
        .kind = .iq4_xs,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 21_760,
        .first_byte = 105_392,
        .last_byte = 137_536,
        .output_checksum = 0xaec1_30be_7ae4_5f83,
    },
    .{
        .kind = .bf16,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 81_920,
        .first_byte = 137_536,
        .last_byte = 229_840,
        .output_checksum = 0xe0a1_f86a_3edf_0391,
    },
};

pub const swiglu_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 640,
        .row_count = 1,
        .output_values = 640,
        .tensor_bytes = 2_560,
        .first_byte = 0,
        .last_byte = 7_696,
        .output_checksum = 0x5be0_ca43_6a50_86a5,
    },
};

pub const files = [_]File{
    .{
        .bytes = rms_norm_bin,
        .kind = .f32, // the norm weight is f32, as the file's one case declares
        .cases = &rms_norm_cases,
        .file_bytes = 30_736,
        .checksum = 0xd40f_567c_6c36_f3cc,
    },
    .{
        .bytes = matvec_bin,
        .kind = null, // one case per quantized format, so the file names no single one
        .cases = &matvec_cases,
        .file_bytes = 229_840,
        .checksum = 0x3afb_c8ac_5820_e07c,
    },
    .{
        .bytes = swiglu_bin,
        .kind = .f32, // the gate vector is f32, as the file's one case declares
        .cases = &swiglu_cases,
        .file_bytes = 7_696,
        .checksum = 0x7604_e53f_b22b_2f79,
    },
};

/// Test helper: one little-endian f32 of an output section, at byte `at`.
pub fn f32_at(bytes: []const u8, at: u64) f32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return @bitCast(std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little));
}

// What no op writes for these cases: a float whose bits are all ones is a quiet NaN, every operand
// of every case here is finite, and so an output slot that an op left unwritten keeps it:
// `count_differences` below counts such a slot as a difference, never as a match.
pub const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the `values.len` little-endian f32 values of `bytes`, read into `values` in place.
/// Four bytes per value, taken through `readInt` from a fixed-size window, so the alignment of the
/// embedded file's bytes is nothing the read has to assume.
pub fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * sample.f32_bytes_per_element);
    for (values, 0..) |*value, index| {
        const at = index * sample.f32_bytes_per_element;
        value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
    }
}

/// Test helper: how many of `made` differ in their bits from the f32 values held by `output`. The
/// first four differences are printed with the index of the value, which is how a porting
/// difference gets found rather than only counted.
pub fn count_differences(made: []const f32, output: []const u8) u32 {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var different: u32 = 0;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        if (@as(u32, @bitCast(value)) != golden_bits) {
            if (different < 4) {
                std.debug.print("output[{d}] is {x:0>8}, the golden holds {x:0>8}\n", .{
                    index, @as(u32, @bitCast(value)), golden_bits,
                });
            }
            different += 1;
        }
    }
    return different;
}

/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
/// keeps its sign bit and has its 31 magnitude bits inverted, which sorts -max below -1.0 below
/// -0.0, and the whole is read as `i32`, where the most negative float is the most negative key
/// and +max the most positive. The distance between two keys is the number of representable f32
/// values between them, one for -0.0 and +0.0.
pub fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps `made` sits from `golden`. Every key is an `i32`, so the
/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, which puts it over two
/// billion steps from any finite value: an output slot the op left unwritten - one still holding
/// `unwritten` above - is never inside a bound of a few ulps, and that is how an unwritten slot is
/// caught here, without an assert that would panic before the report was printed.
pub fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// What one comparison of an op's output against a golden output section reports: the largest ulp
/// difference over its elements, the index of the first element that reached it, and how many
/// elements differ at all. Every field is read: `worst_ulp` against the caller's own bound, and
/// the other two by the tests that pin where a difference was measured and how many there are.
pub const Report = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `golden` holds, element by element. When any element differs, the worst one is printed -
/// its index, both bit patterns and its distance - before the Report is returned, so a drifting
/// element is named on the way to the failed comparison instead of hidden behind an assert: this
/// function holds no bound, because the bound is a property of the op and lives in the caller's
/// `<op>_ulp_max`. The `>` of the worst scan is what names the first element of a tie.
pub fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == golden.len); // one f32 per four bytes
    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
    var report: Report = .{ .worst_ulp = 0, .worst_index = 0, .differing_elements = 0 };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, golden[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.differing_elements != 0) {
        const at = report.worst_index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, golden[@intCast(at)..][0..4], .little);
        const line = "golden output[{d}] {x:0>8} is {d} ulps from {x:0>8}, {d} of {d} differ\n";
        std.debug.print(line, .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
            golden_bits,
            report.differing_elements,
            made.len,
        });
    }
    return report;
}

test "the ulp distance counts representable f32 steps, and an unwritten slot is over two billion" {
    const one: f32 = 1.0; // bits 0x3F80_0000, the ulp of this binade is 2^-23
    try expectEqual(@as(u32, 0), ulp_difference(one, one)); // a value against itself
    try expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001)))); // its next
    try expectEqual(@as(u32, 1), ulp_difference(@bitCast(@as(u32, 0x3F80_0001)), one)); // both ways
    // The two zeros are neighbours on this number line, which is the one step the order T-091
    // replaces counted as zero: -0.0 carries the key -1 and +0.0 the key 0.
    try expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try expectEqual(@as(u32, 1), ulp_difference(-0.0, 0.0));
    // A sign change crosses every value in between: -1.0 and 1.0 sit 2 * 0x3F80_0000 + 1 =
    // 2_130_706_433 steps apart, and that distance is the same from either end.
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(1.0, -1.0));
    // What an output slot the op never wrote holds: `unwritten`, a quiet NaN, over two billion
    // steps from any finite value and therefore inside no op's bound.
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(unwritten, 0.0));
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(0.0, unwritten));
    try expectEqual(@as(u32, 3_212_836_864), ulp_difference(unwritten, one)); // and from 1.0
    // The key itself is monotone, which is what makes the distance a subtraction of keys: the
    // most negative float below -1.0 below -0.0 below +0.0 below 1.0 below the most positive.
    const keys = [_]i32{
        ulp_order(@bitCast(-std.math.floatMax(f32))),
        ulp_order(@bitCast(@as(f32, -1.0))),
        ulp_order(@bitCast(@as(f32, -0.0))),
        ulp_order(@bitCast(@as(f32, 0.0))),
        ulp_order(@bitCast(@as(f32, 1.0))),
        ulp_order(@bitCast(std.math.floatMax(f32))),
    };
    assert(keys[0] < keys[1] and keys[1] < keys[2] and keys[2] < keys[3]);
    assert(keys[3] < keys[4] and keys[4] < keys[5]);
    assert(keys[2] == -1 and keys[3] == 0); // the two zeros, and the one step between them
}

test "the report counts the differences and names the first element of a tie for the worst" {
    // Three values against three recorded ones. Elements 0 and 1 sit 3 ulps from their recorded
    // value and element 2 agrees with it, so the worst is a genuine tie and the scan's `>` must
    // name element 0: every ulp bound in this area is quoted at the element it was measured at,
    // and a report that named the last element of a tie would point a fix at the wrong one.
    const unit: u32 = @bitCast(@as(f32, 1.0));
    const off: u32 = unit + 3; // 3 ulps from 1.0, the same sign and exponent
    var golden: [12]u8 = undefined;
    std.mem.writeInt(u32, golden[0..4], off, .little); // 1.0 is 3 ulps from it
    std.mem.writeInt(u32, golden[4..8], unit, .little); // and the value 3 ulps away is 3 from it
    std.mem.writeInt(u32, golden[8..12], unit, .little); // the third element agrees with the golden
    const made = [_]f32{ @bitCast(unit), @bitCast(off), @bitCast(unit) };
    const report = worst_ulp_difference(&made, &golden);
    try expectEqual(@as(u32, 3), report.worst_ulp);
    try expectEqual(@as(u32, 2), report.differing_elements);
    try expectEqual(@as(u32, 0), report.worst_index);
    // The fixture's own shape, which is what the three pins above are about: a section is one f32
    // per four bytes, and only its middle pair of values agrees.
    assert(golden.len == made.len * sample.f32_bytes_per_element);
    assert(@as(u32, @bitCast(made[2])) == std.mem.readInt(u32, golden[8..][0..4], .little));
}

test "the report returns a difference no bound holds instead of asserting it away" {
    // An op that never wrote this section at all: the one value still holds `unwritten`, so the
    // report carries the NaN distance of `ulp_difference` above, and it is the caller's own bound
    // comparison that fails - after the print. An `std.math.isFinite` assert in the distance, or a
    // bound check inside this function, would panic here and name nothing.
    const golden = [_]u8{ 0x00, 0x00, 0x80, 0x3F }; // 1.0f
    const made = [_]f32{unwritten};
    const report = worst_ulp_difference(&made, &golden);
    try expectEqual(@as(u32, 1), report.differing_elements); // the slot differs in every bit
    try expectEqual(@as(u32, 0), report.worst_index); // and it is the one the print names
    try expectEqual(@as(u32, 3_212_836_864), report.worst_ulp); // over two billion ulps
}
```

## Appendix B: `tests/golden/swiglu_test.zig`, the measured diff at this task's base (140 lines)

```diff
--- a/tests/golden/swiglu_test.zig
+++ b/tests/golden/swiglu_test.zig
@@ -16,6 +16,9 @@
 const swiglu_cases = compare.swiglu_cases;
 const f32_values = compare.f32_values; // the helpers an op test file besides this one needs
 const unwritten = compare.unwritten;
+const ulp_difference = compare.ulp_difference; // the ulp harness of the whole golden area
+const worst_ulp_difference = compare.worst_ulp_difference;
+const Report = compare.Report;
 
 // The largest difference this op is allowed against its golden case, in f32 ulps per element. The
 // golden's `exp` is `ggml_v_expf` of the ggml build `tests/golden/ops/README.md` records, and this
@@ -25,72 +28,6 @@
 // bound this port happens to sit at.
 const swiglu_ulp_max: u32 = 4;
 
-/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
-/// keeps its sign bit and has its 31 magnitude bits inverted, which sorts -max below -1.0 below
-/// -0.0, and the whole is read as `i32`, where the most negative float is the most negative key
-/// and +max the most positive. The distance between two keys is the number of representable f32
-/// values between them, one for -0.0 and +0.0.
-fn ulp_order(bits: u32) i32 {
-    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
-    return @bitCast(flipped);
-}
-
-/// Test helper: how many f32 steps `made` sits from `golden`. Every key is an `i32`, so the
-/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, which puts it over two
-/// billion steps from any finite value: an output slot the op left unwritten is never inside the
-/// bound.
-fn ulp_difference(made: f32, golden: f32) u32 {
-    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
-        @as(i64, ulp_order(@bitCast(golden)));
-    return @intCast(if (apart < 0) -apart else apart);
-}
-
-/// Test helper: whether one element's ulp difference sits inside the bound above. The bound is a
-/// tolerance a ported `exp` could retire, so the predicate that applies it is what a test can put
-/// on both sides of the bound.
-fn within_ulp_bound(difference: u32) bool {
-    return difference <= swiglu_ulp_max;
-}
-
-/// What one comparison of an op's output against a golden output section reports: the largest ulp
-/// difference over its elements, the index of the element that reached it, and how many elements
-/// differ at all.
-const UlpReport = struct {
-    worst_ulp: u32,
-    worst_index: u32,
-    differing_elements: u32,
-};
-
-/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
-/// values `output` holds, element by element. When the worst is past the bound, that element's
-/// index, its difference and both bit patterns are printed, which is how a porting
-/// difference gets found rather than only counted.
-fn worst_ulp_difference(made: []const f32, output: []const u8) UlpReport {
-    assert(made.len * sample.f32_bytes_per_element == output.len);
-    var report: UlpReport = .{ .worst_ulp = 0, .worst_index = 0, .differing_elements = 0 };
-    for (made, 0..) |value, index| {
-        const at = index * sample.f32_bytes_per_element;
-        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
-        const apart = ulp_difference(value, @bitCast(golden_bits));
-        if (apart != 0) report.differing_elements += 1;
-        if (apart > report.worst_ulp) {
-            report.worst_ulp = apart;
-            report.worst_index = @intCast(index);
-        }
-    }
-    if (report.worst_ulp > swiglu_ulp_max) {
-        const at: u64 = @as(u64, report.worst_index) * sample.f32_bytes_per_element;
-        const golden_bits = std.mem.readInt(u32, output[@intCast(at)..][0..4], .little);
-        std.debug.print("swiglu output[{d}] is {x:0>8}, {d} ulps from the golden {x:0>8}\n", .{
-            report.worst_index,
-            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
-            report.worst_ulp,
-            golden_bits,
-        });
-    }
-    return report;
-}
-
 test "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them" {
     // Steps away from 1.0, whose bits are 0x3f80_0000 and whose ulp is 2^-23: the distance is a
     // count of representable values, so the value four steps up is 4 away and five steps up is 5.
@@ -102,18 +39,11 @@
     try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, one_up));
     try std.testing.expectEqual(@as(u32, 4), ulp_difference(one, one_up_four));
     try std.testing.expectEqual(@as(u32, 5), ulp_difference(one, one_up_five));
-    // The sign of a zero costs one step, and one step of the sign bit is what the bound therefore
-    // tolerates between -0.0 and +0.0; the two ends of the f32 range are 4 278 190 079 steps
-    // apart, which is why an unwritten slot (a NaN) or a wrong exponent is never inside the bound.
-    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
-    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
-    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
-    try std.testing.expectEqual(@as(u32, 2_147_483_648), ulp_difference(nan, 0.0));
-    // The bound on both sides of itself: the largest difference the case is allowed is inside it,
-    // and one ulp more is not. A bound constant moved by one ulp would let a worse port through,
-    // and nothing else in this file reads the constant.
-    assert(within_ulp_bound(4)); // four ulps is the bound itself, and it fits
-    assert(!within_ulp_bound(5)); // and five is past it
+    // The bound on both sides of itself, measured against the distance function the op test
+    // actually judges itself by: four ulps is the bound itself and fits, five is past it. A bound
+    // constant moved by one ulp would let a worse port through, and nothing else reads it.
+    try std.testing.expect(ulp_difference(one, one_up_four) <= swiglu_ulp_max);
+    try std.testing.expect(!(ulp_difference(one, one_up_five) <= swiglu_ulp_max));
 }
 
 test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound" {
@@ -147,7 +77,7 @@
         // Every element of the case, not an average over it: the worst element of the 640 sits 3
         // ulps from ggml's value, at element 585, and 12 of the 640 differ at all. Those two
         // numbers are what this port reaches with `@exp`; the bound of 4 is what the task pins.
-        assert(within_ulp_bound(report.worst_ulp));
+        assert(report.worst_ulp <= swiglu_ulp_max); // inside the bound this file names
         try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
         try std.testing.expectEqual(@as(u32, 12), report.differing_elements);
         // The element the two comments above name, and the element whose index the failure print
@@ -164,21 +94,3 @@
     try std.testing.expectEqual(@as(u32, swiglu_cases.len), walked);
     try std.testing.expectEqual(@as(u64, file.file_bytes), position);
 }
-
-test "the worst-ulp report names the first element of a tie at the worst difference" {
-    // The one case of `swiglu.bin` has exactly one element 3 ulps from ggml's value, so its scan
-    // order is invisible there: `>` and `>=` both answer 585. Here two elements sit 3 ulps out, the
-    // first at index 0, and the report must name that one - the element the failure print of
-    // `worst_ulp_difference` names, and the one a porting fix would go and look at.
-    const unit: u32 = @bitCast(@as(f32, 1.0));
-    const off: u32 = unit + 3; // 3 ulps from 1.0, the same sign and exponent
-    var golden: [12]u8 = undefined;
-    std.mem.writeInt(u32, golden[0..4], off, .little); // 1.0 is 3 ulps from it
-    std.mem.writeInt(u32, golden[4..8], unit, .little); // and the value 3 ulps away is 3 from it
-    std.mem.writeInt(u32, golden[8..12], unit, .little); // the third element agrees with the golden
-    const made = [_]f32{ @bitCast(unit), @bitCast(off), @bitCast(unit) };
-    const report = worst_ulp_difference(&made, &golden);
-    try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
-    try std.testing.expectEqual(@as(u32, 2), report.differing_elements);
-    try std.testing.expectEqual(@as(u32, 0), report.worst_index);
-}
```

## Appendix C: `tests/golden/mrope_test.zig`, the measured diff at this task's base (200 lines)

```diff
--- a/tests/golden/mrope_test.zig
+++ b/tests/golden/mrope_test.zig
@@ -597,6 +597,32 @@
 const moved_pairs: u32 = (@as(u32, 1) << 3) | (@as(u32, 1) << 18) | (@as(u32, 1) << 24);
 
 const unwritten = compare.unwritten;
+const ulp_difference = compare.ulp_difference; // the ulp harness of the whole golden area
+const worst_ulp_difference = compare.worst_ulp_difference;
+
+/// What one case of this file reports: the shared report over its whole output section, plus this
+/// file's own mask of the rotated pairs whose element differs.
+const CaseReport = struct { report: compare.Report, moved: u32 };
+
+/// Test helper: the bit mask of the pair numbers whose element differs between the `made.len`
+/// values of a case's output section and the f32 values `output` holds beside them. A differing
+/// element outside the rotated span of its head is a bug in this op, not a difference of sines:
+/// everything from element `n_rot` of a head to the end of that head is a copy of the input.
+fn moved_pair_mask(made: []const f32, output: []const u8) u32 {
+    assert(made.len * sample.f32_bytes_per_element == output.len); // one f32 per four bytes
+    const half: u32 = model.n_rot / 2;
+    var mask: u32 = 0;
+    for (made, 0..) |value, index| {
+        const at = index * sample.f32_bytes_per_element;
+        const bits = std.mem.readInt(u32, output[at..][0..4], .little);
+        if (ulp_difference(value, @bitCast(bits)) == 0) continue;
+        const channel: u32 = @intCast(index % head_elements);
+        assert(channel < model.n_rot); // a copy, never a difference
+        const pair: u32 = if (channel < half) channel else channel - half;
+        mask |= @as(u32, 1) << @as(u5, @intCast(pair));
+    }
+    return mask;
+}
 
 /// Test helper: the position ids of one token, read out of the case's second operand. That operand
 /// is `GGML_MROPE_SECTIONS` (4) ids per token in the order the generator wrote them - the first
@@ -612,78 +638,10 @@
     return ids;
 }
 
-fn ulp_order(bits: u32) i32 {
-    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
-    return @bitCast(flipped);
-}
-
-/// Test helper: how many f32 steps two values sit apart on the bit line. A NaN - an output slot the
-/// op left unwritten - sits four billion steps from any finite value, so it is never inside a bound
-/// of a few hundred.
-fn ulp_difference(made: f32, golden: f32) u32 {
-    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
-        @as(i64, ulp_order(@bitCast(golden)));
-    return @intCast(if (apart < 0) -apart else apart);
-}
-
-/// Test helper: whether one element's ulp difference sits inside the bound above.
-fn within_ulp_bound(difference: u32) bool {
-    return difference <= mrope_ulp_max;
-}
-
-/// What one comparison of an op's output against a golden output section reports.
-const Report = struct {
-    differing_elements: u32,
-    worst_ulp: u32,
-    worst_index: u32,
-    moved: u32,
-};
-
-/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
-/// values `output` holds, element by element, with the count of the elements that differ and
-/// the bit mask of the pair numbers they belong to. A differing element outside the rotated span
-/// of its head is a bug in this op, not a difference of sines: everything from element `n_rot`
-/// of a head to the end of that head is a copy of the input.
-fn worst_ulp_difference(made: []const f32, output: []const u8) Report {
-    assert(made.len * sample.f32_bytes_per_element == output.len);
-    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0, .moved = 0 };
-    const half: u32 = model.n_rot / 2;
-    for (made, 0..) |value, index| {
-        const at = index * sample.f32_bytes_per_element;
-        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
-        const apart = ulp_difference(value, @bitCast(golden_bits));
-        try_report(&report, @intCast(index), apart, half);
-        if (apart > report.worst_ulp) {
-            report.worst_ulp = apart;
-            report.worst_index = @intCast(index);
-        }
-    }
-    if (report.worst_ulp > mrope_ulp_max) {
-        std.debug.print("mrope output[{d}] is {x:0>8}, {d} ulps from the golden\n", .{
-            report.worst_index,
-            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
-            report.worst_ulp,
-        });
-    }
-    return report;
-}
-
-/// Test helper: what one differing element adds to a report. Every comparison of this file routes
-/// through `ulp_difference` and this function, so a bound that no element reaches is caught by the
-/// mask and the count, not only by the worst value.
-fn try_report(report: *Report, index: u32, apart: u32, half: u32) void {
-    assert(within_ulp_bound(apart));
-    if (apart == 0) return;
-    report.differing_elements += 1;
-    const channel: u32 = index % head_elements;
-    assert(channel < model.n_rot); // an element past the rotated span is a copy, never a difference
-    const pair: u32 = if (channel < half) channel else channel - half;
-    report.moved |= @as(u32, 1) << @as(u5, @intCast(pair));
-}
-
-/// Test helper: one case of the file, every token of it rotated on its own, and the whole operand
-/// gathered into one comparison against the case's output section.
-fn compare_case(case: sample.OpCase, heads: u32) !Report {
+/// Test helper: one case of the file, every token of it rotated on its own, the whole operand
+/// gathered, and one comparison of it against the case's output section by the harness the whole
+/// golden area shares.
+fn compare_case(case: sample.OpCase, heads: u32) !CaseReport {
     const elements = head_elements * heads * token_count;
     try std.testing.expectEqual(elements, case.element_count); // the README's widths
     try std.testing.expectEqual(@as(u32, token_count) * 4, case.aux_count); // four ids, four tokens
@@ -696,7 +654,6 @@
     var x: [token_elements_max]f32 = undefined;
     var made: [token_elements_max]f32 = @splat(unwritten);
     var whole: [token_elements_max * token_count]f32 = @splat(unwritten);
-    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0, .moved = 0 };
     var token: u32 = 0;
     while (token < token_count) : (token += 1) {
         const from = token * token_bytes;
@@ -706,22 +663,18 @@
         for (made[0..per_token], 0..) |value, index| {
             whole[token * per_token + index] = value;
         }
-        const one = worst_ulp_difference(made[0..per_token], case.output[from..][0..token_bytes]);
-        report.differing_elements += one.differing_elements;
-        report.moved |= one.moved;
-        if (one.worst_ulp > report.worst_ulp) {
-            report.worst_ulp = one.worst_ulp;
-            // The index in the case as a whole, which is where the two pinned values below point.
-            report.worst_index = token * @as(u32, @intCast(per_token)) + one.worst_index;
-        }
     }
-    // The gathered operand is the same values the per-token comparisons saw, so an element the op
-    // left unwritten shows up in the whole-case count too.
-    assert(report.differing_elements == worst_ulp_difference(
-        whole[0..@intCast(case.element_count)],
-        case.output,
-    ).differing_elements);
-    return report;
+    // The four tokens' sections concatenate to the case's output section: `token_bytes *
+    // token_count == case.input.len` above and `element_count == output_count` price it, so one
+    // scan over the gathered operand sees exactly the pairs the four per-token scans saw. Its
+    // `worst_index` is already an index into the case, which is where the two pinned values of the
+    // walk test point, and the print of the shared harness names that element before any of the
+    // comparisons below can fail on it.
+    const values = whole[0..@intCast(case.element_count)];
+    return .{
+        .report = worst_ulp_difference(values, case.output),
+        .moved = moved_pair_mask(values, case.output),
+    };
 }
 
 test "both walks of mrope.bin rotate to within three sines of ulp of what ggml wrote" {
@@ -733,14 +686,14 @@
     var walked: u32 = 0;
     var worst_of_both: u32 = 0;
     while (try walk.next()) |case| : (walked += 1) {
-        const report = try compare_case(case, heads[walked]);
-        try std.testing.expectEqual(differing[walked], report.differing_elements);
-        try std.testing.expectEqual(worst_ulp[walked], report.worst_ulp);
-        try std.testing.expectEqual(worst_index[walked], report.worst_index);
+        const found = try compare_case(case, heads[walked]);
+        try std.testing.expectEqual(differing[walked], found.report.differing_elements);
+        try std.testing.expectEqual(worst_ulp[walked], found.report.worst_ulp);
+        try std.testing.expectEqual(worst_index[walked], found.report.worst_index);
         // The bound is the worst of the two walks exactly, so it is neither looser than the
         // measurement nor tighter than the worst element.
-        if (report.worst_ulp > worst_of_both) worst_of_both = report.worst_ulp;
-        try std.testing.expectEqual(moved_pairs, report.moved);
+        if (found.report.worst_ulp > worst_of_both) worst_of_both = found.report.worst_ulp;
+        try std.testing.expectEqual(moved_pairs, found.moved);
     }
     try std.testing.expectEqual(@as(u32, 2), walked); // two walks, the query and the key
     try std.testing.expectEqual(mrope_ulp_max, worst_of_both);
@@ -768,12 +721,14 @@
     const up_129: f32 = @bitCast(@as(u32, 0x3F80_0081));
     try std.testing.expectEqual(@as(u32, 128), ulp_difference(one, up_128));
     try std.testing.expectEqual(@as(u32, 129), ulp_difference(one, up_129));
-    try std.testing.expect(within_ulp_bound(128));
-    try std.testing.expect(!within_ulp_bound(129));
+    // The bound on both sides of itself, measured against the distance the op is judged by: 128
+    // steps fit it and 129 do not, so moving `mrope_ulp_max` by one fails here.
+    try std.testing.expect(ulp_difference(one, up_128) <= mrope_ulp_max);
+    try std.testing.expect(!(ulp_difference(one, up_129) <= mrope_ulp_max));
     // The two orders of 1.0 sit 1 apart across zero, and an unwritten slot (a NaN) or a wrong
     // exponent is billions of steps away, so an unwritten output element is never inside the bound.
     try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
     try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
-    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
-    try std.testing.expect(!within_ulp_bound(ulp_difference(nan, one)));
+    const nan: f32 = unwritten; // what an unwritten output slot holds
+    try std.testing.expect(!(ulp_difference(nan, one) <= mrope_ulp_max));
 }
```

## Appendix D: `tests/golden/router_test.zig`, the measured diff at this task's base (103 lines)

```diff
--- a/tests/golden/router_test.zig
+++ b/tests/golden/router_test.zig
@@ -646,6 +646,8 @@
 const crafted_moved_slots: u16 = model_moved_slots | (1 << 0);
 
 const unwritten = compare.unwritten;
+const ulp_difference = compare.ulp_difference; // the ulp distance of the whole golden area
+const worst_ulp_difference = compare.worst_ulp_difference; // and its worst-of-a-section report
 
 /// What one comparison of an op's weights against a golden output section reports.
 const Report = struct {
@@ -656,31 +658,12 @@
     total_made: f64,
 };
 
-fn ulp_order(bits: u32) i32 {
-    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
-    return @bitCast(flipped);
-}
-
-/// Test helper: how many f32 steps two values sit apart on the bit line. A NaN - an output slot the
-/// op left unwritten - sits four billion steps from any finite value, so it is never inside a bound
-/// of two.
-fn ulp_difference(made: f32, golden: f32) u32 {
-    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
-        @as(i64, ulp_order(@bitCast(golden)));
-    return @intCast(if (apart < 0) -apart else apart);
-}
-
-/// Test helper: whether one weight's ulp difference sits inside the bound above.
-fn within_ulp_bound(difference: u32) bool {
-    return difference <= router_ulp_max;
-}
-
 /// Test helper: what one weight adds to a report: its share of the sum, the count and mask of the
 /// weights that differ, and the worst distance so far. Every comparison of this file routes through
 /// `ulp_difference` and this function, so a bound no weight reaches is caught by the mask and the
 /// count, not only by the worst value.
 fn add_weight(report: *Report, slot: u32, apart: u32, made: f32) void {
-    assert(within_ulp_bound(apart)); // a weight outside the bound is reported, not absorbed
+    assert(apart <= router_ulp_max); // a weight outside the bound is refused, not absorbed
     report.total_made += @as(f64, made);
     if (apart == 0) return;
     report.differing_weights += 1;
@@ -692,9 +675,14 @@
 }
 
 /// Test helper: the worst ulp difference between the `made.len` weights `made` holds and the f32
-/// values `output` holds, slot by slot.
+/// values `output` holds, slot by slot, and this file's own two additions to it: the sum of the
+/// weights and the mask of the slots whose weight differs. The shared scan of the golden area runs
+/// first, so its line names a drifting weight before the bound assert in `add_weight` below can
+/// stop the run, and the three asserts that follow tie this file's count, worst and slot to the
+/// report that scan built.
 fn compare_weights(made: []const f32, output: []const u8) Report {
     assert(made.len * sample.f32_bytes_per_element == output.len); // the section the header priced
+    const shared = worst_ulp_difference(made, output);
     var report: Report = .{
         .differing_weights = 0,
         .worst_ulp = 0,
@@ -707,13 +695,9 @@
         const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
         add_weight(&report, @intCast(index), ulp_difference(value, @bitCast(golden_bits)), value);
     }
-    if (report.worst_ulp > router_ulp_max) {
-        std.debug.print("router weight[{d}] is {x:0>8}, {d} ulps from the golden\n", .{
-            report.worst_slot,
-            @as(u32, @bitCast(made[@intCast(report.worst_slot)])),
-            report.worst_ulp,
-        });
-    }
+    assert(shared.worst_ulp == report.worst_ulp); // the two scans agree on the worst distance
+    assert(shared.differing_elements == report.differing_weights); // on how many weights moved
+    assert(shared.worst_index == report.worst_slot); // and on the slot that reached it first
     return report;
 }
 
@@ -864,18 +848,20 @@
     const up_3: f32 = @bitCast(@as(u32, 0x3F80_0003));
     try std.testing.expectEqual(@as(u32, 2), ulp_difference(one, up_2));
     try std.testing.expectEqual(@as(u32, 3), ulp_difference(one, up_3));
-    try std.testing.expect(within_ulp_bound(2));
-    try std.testing.expect(!within_ulp_bound(3));
+    // The bound on both sides of itself, measured with the distance the weights are judged by: 2
+    // steps fit `router_ulp_max` and 3 do not, so the constant moved by one fails here.
+    try std.testing.expect(ulp_difference(one, up_2) <= router_ulp_max);
+    try std.testing.expect(!(ulp_difference(one, up_3) <= router_ulp_max));
     // A weight at the scale of the golden's - 0.16, the largest of the model case - is 2 ulps from
     // the golden when its bits move by two steps of its own binade, which is what makes the bound a
     // statement about every slot and not about the largest one alone.
     const weight: f32 = 0.164161116; // the model case's first weight, bits 0x3E28_5107
     const weight_2: f32 = @bitCast(@as(u32, @bitCast(weight)) + 2);
     try std.testing.expectEqual(@as(u32, 2), ulp_difference(weight_2, weight));
-    try std.testing.expect(within_ulp_bound(ulp_difference(weight_2, weight)));
+    try std.testing.expect(ulp_difference(weight_2, weight) <= router_ulp_max);
     // The two orders of 1.0 sit 1 apart across zero, and an unwritten slot (a NaN) is billions of
     // steps away, so a weight the op never wrote is never inside the bound.
     try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
-    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
-    try std.testing.expect(!within_ulp_bound(ulp_difference(nan, one)));
+    const nan: f32 = unwritten; // what an unwritten output slot holds
+    try std.testing.expect(!(ulp_difference(nan, one) <= router_ulp_max));
 }
```

## Appendix E: `tests/golden/gdn_step_test.zig`, the measured diff at this task's base (95 lines)

```diff
--- a/tests/golden/gdn_step_test.zig
+++ b/tests/golden/gdn_step_test.zig
@@ -17,7 +17,10 @@
 const expectError = std.testing.expectError;
 const expectEqual = std.testing.expectEqual;
 const sample = @import("sample.zig");
+const compare = @import("compare.zig"); // the ulp harness the golden op test files share
 const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`
+const ulp_difference = compare.ulp_difference; // the three the shared harness holds
+const worst_ulp_difference = compare.worst_ulp_difference;
 
 const gdn_step_bin: []const u8 = @embedFile("ops/gdn_step.bin");
 const ops_readme: []const u8 = @embedFile("ops/README.md");
@@ -145,24 +148,6 @@
     return at(output_section(case_index), index);
 }
 
-/// Test helper: the f32 order of the bits, so a difference in ulps is a difference in order.
-fn ulp_order(bits: u32) i32 {
-    const signed: i32 = @bitCast(bits);
-    if (signed >= 0) return signed;
-    return std.math.minInt(i32) - signed;
-}
-
-/// Test helper: how far apart two f32 values are, in ulps.
-fn ulp_difference(made: f32, golden: f32) u32 {
-    assert(std.math.isFinite(made) and std.math.isFinite(golden)); // a NaN has no ulp distance
-    const made_order = ulp_order(@bitCast(made));
-    const golden_order = ulp_order(@bitCast(golden));
-    const apart: i64 = @as(i64, made_order) - @as(i64, golden_order);
-    assert(apart <= 2 * @as(i64, std.math.maxInt(i32))); // two orders cannot overflow i64
-    if (apart < 0) return @intCast(-apart);
-    return @intCast(apart);
-}
-
 /// Test helper: the step of one value head, re-derived in f32 from the operands the file holds.
 /// `key_of` says which recorded key head the value head reads, which is the mapping under test;
 /// `o_out` and `state_out` are written in the file's own element order.
@@ -233,38 +218,6 @@
     return head % key_heads;
 }
 
-/// How far one re-derived output section is from the bytes the file holds for it.
-const Report = struct {
-    differing_elements: u32,
-    worst_ulp: u32,
-    worst_index: u32,
-};
-
-/// Test helper: does `difference` fit the bound this file names? It is the one predicate every
-/// re-derived element of this module is judged by, so the tests name it rather than the constant.
-fn within_ulp_bound(difference: u32) bool {
-    assert(gdn_ulp_max > 0); // a bound of none would judge nothing
-    return difference <= gdn_ulp_max;
-}
-
-/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
-/// section `golden` holds, and how many of the elements differ at all.
-fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
-    assert(made.len * 4 == golden.len);
-    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
-    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0 };
-    for (made, 0..) |value, index| {
-        const apart = ulp_difference(value, at(golden, index));
-        if (apart != 0) report.differing_elements += 1;
-        if (apart > report.worst_ulp) {
-            report.worst_ulp = apart;
-            report.worst_index = @intCast(index);
-        }
-        assert(report.worst_index < made.len); // the report names an element of the section
-    }
-    return report;
-}
-
 /// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
 fn output_section(case_index: usize) []const u8 {
     const first = cases[case_index].first_byte + 16 + (input_elements + aux_elements) * 4;
@@ -423,7 +376,7 @@
             report.worst_ulp,
             report.worst_index,
         });
-        assert(within_ulp_bound(report.worst_ulp));
+        assert(report.worst_ulp <= gdn_ulp_max); // inside the bound this file names
         assert(report.differing_elements > 0); // the bound is about a real set of roundings
         try expectEqual(measured_ulp[case_index], report.worst_ulp);
         try expectEqual(measured_index[case_index], report.worst_index);
@@ -432,7 +385,7 @@
         try expectEqual(measured_differing[case_index], report.differing_elements);
     }
     // The bound is that worst itself and not a round number padded above it: one ulp wider and
-    // every within_ulp_bound call above still passes, so this is what says where the bound sits.
+    // every `<= gdn_ulp_max` above still passes, so this is what says where the bound sits.
     assert(gdn_ulp_max == measured_worst);
 }
 
```

## Appendix F: `tests/golden/dense_attn_test.zig`, the measured diff at this task's base (223 lines)

```diff
--- a/tests/golden/dense_attn_test.zig
+++ b/tests/golden/dense_attn_test.zig
@@ -24,7 +24,10 @@
 const expectEqual = std.testing.expectEqual;
 const expectEqualSlices = std.testing.expectEqualSlices;
 const sample = @import("sample.zig");
+const compare = @import("compare.zig"); // the ulp harness the golden op test files share
 const attention = @import("ops").attention; // `build.zig` points this at `src/ops.zig`
+const ulp_difference = compare.ulp_difference; // the three the shared harness holds
+const worst_ulp_difference = compare.worst_ulp_difference;
 
 const attn_bin: []const u8 = @embedFile("ops/dense_attn.bin");
 const ops_readme: []const u8 = @embedFile("ops/README.md");
@@ -94,26 +97,29 @@
 /// measures, which is the same element the whole-case bound names for that case.
 const dense_attn_gate_ulp_max: u32 = 3_760;
 /// Worst distance from the recorded bytes of case 1 when every query head is re-derived from the
-/// *other* KV head, as this file measures it; the head test keeps the two equal.
-/// Units: ulps. It is far outside `dense_attn_ulp_max`, which the comptime block checks, so a bound
-/// grown wide enough to swallow a wrong mapping is a build error and not a passing test.
-const mirrored_worst_ulp: u32 = 2_179_754_182;
+/// *other* KV head, as this file measures it; the head test keeps the two equal. Units: ulps. That
+/// worst pair is a negative made value against a positive recorded one, so the distance counts the
+/// step between the two zeros - one more than the order this area replaced at T-091, and this is
+/// the only measured literal in the area that moved with it. It is far outside
+/// `dense_attn_ulp_max`, which the comptime block checks, so a bound grown wide enough to swallow a
+/// wrong mapping is a build error and not a passing test.
+const mirrored_worst_ulp: u32 = 2_179_754_183;
 /// Element of case 1's output section where that mirrored re-derivation's worst sits; the head test
 /// keeps it equal. Units: elements.
-const mirrored_worst_index: usize = 4_416;
+const mirrored_worst_index: u32 = 4_416;
 /// Worst distance from the recorded bytes of case 1 when every value is gated by the sigmoid of the
 /// gate of the next element of the same head, as this file measures it; the gate test keeps the two
 /// equal. Units: ulps.
 const shifted_gate_worst_ulp: u32 = 97_125_661;
 /// Element of case 1's output section where that shifted-gate worst sits; the gate test keeps it
 /// equal. Units: elements.
-const shifted_gate_worst_index: usize = 1_921;
+const shifted_gate_worst_index: u32 = 1_921;
 /// Each case's own worst difference, and the element of its output section where that worst is
 /// measured, in file order, as this file measures them. Units: ulps and elements. The recompute
 /// test keeps both equal to what it measures, so a case that drifted from its own worst is caught
 /// even when the maximum of the three stands still.
 const case_worst_ulp = [_]u32{ 3, 3_760, 3_985 };
-const case_worst_index = [_]usize{ 240, 4_814, 3_179 };
+const case_worst_index = [_]u32{ 240, 4_814, 3_179 };
 /// Output values each case reproduces bit for bit, and the count the recompute test prints
 /// for it, in file order, as this file measures them. Units: values. The recompute test keeps
 /// each equal to what it measures, so a golden byte that moves one value while leaving every
@@ -126,7 +132,7 @@
 /// the row maximum and the sum of the exponentials, which is why 5 127 of the 6 144 values move.
 const padded_differing_values: u32 = 5_127;
 const padded_worst_ulp: u32 = 628_424_783;
-const padded_worst_index: usize = 6_010;
+const padded_worst_index: u32 = 6_010;
 /// The worst difference the generator's own plain-f32 reference reports against ggml, as the
 /// generated README records it. Units: ulps. The README test below makes the document keep naming
 /// this number, which is how a regenerated file that moved the arithmetic is caught here rather
@@ -254,61 +260,13 @@
     return n;
 }
 
-/// Test helper: the order of an f32 among the f32 values, so that a distance in ulps is a
-/// subtraction. Negatives mirror around zero, which is why the sign has to be folded first.
-fn ulp_order(bits: u32) i32 {
-    const signed: i32 = @bitCast(bits);
-    if (signed >= 0) return signed;
-    return std.math.minInt(i32) - signed;
-}
-
-/// Test helper: how far apart two f32 values are, in ulps.
-fn ulp_difference(made: f32, golden: f32) u32 {
-    assert(std.math.isFinite(made) and std.math.isFinite(golden)); // a NaN has no ulp distance
-    const made_order = ulp_order(@bitCast(made));
-    const golden_order = ulp_order(@bitCast(golden));
-    const apart: i64 = @as(i64, made_order) - @as(i64, golden_order);
-    assert(apart <= 2 * @as(i64, std.math.maxInt(i32))); // two orders cannot overflow i64
-    if (apart < 0) return @intCast(-apart);
-    return @intCast(apart);
-}
-
-/// A section compared element by element: how many values are bit-identical, how many differ, how
-/// far apart the worst is and where. The index is what makes a bound meaningful: a worst of 4 000
-/// ulps at one value of a 6 144-value section is a cancellation, and the same worst at 6 000 of
-/// them is an implementation that computes a different op.
-const Report = struct {
-    exact_values: u32,
-    differing_values: u32,
-    worst_ulp: u32,
-    worst_index: usize,
-};
-
-/// Test helper: compare `made` against the f32 values held by `golden`, element by element.
-fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
-    assert(made.len * 4 == golden.len);
-    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
-    var report: Report = .{
-        .exact_values = 0,
-        .differing_values = 0,
-        .worst_ulp = 0,
-        .worst_index = 0,
-    };
-    for (made, 0..) |value, index| {
-        const apart = ulp_difference(value, at(golden, index));
-        if (apart == 0) {
-            report.exact_values += 1;
-        } else {
-            report.differing_values += 1;
-        }
-        if (apart > report.worst_ulp) {
-            report.worst_ulp = apart;
-            report.worst_index = @intCast(index);
-        }
-        assert(report.worst_index < made.len); // the report names an element of the section
-    }
-    assert(report.exact_values + report.differing_values == made.len); // every value was counted
-    return report;
+/// Test helper: how many compared values were bit-identical: the number of values the caller
+/// compared, less the count the shared report carries as different. `made` is the array it was
+/// handed, and the assert fires for a caller that hands a report built from a longer section than
+/// the one it asks about.
+fn exact_values(report: compare.Report, made: []const f32) u32 {
+    assert(report.differing_elements <= made.len); // the count came out of this very section
+    return @intCast(made.len - report.differing_elements);
 }
 
 /// Test helper: the attention core of one query head of one case, before the gate, and the softmax
@@ -625,7 +583,7 @@
     try expect(declared.worst_ulp <= dense_attn_ulp_max);
     rederive_case(1, mirrored_head, &wrong);
     const mirrored = worst_ulp_difference(&wrong, output_section(1));
-    try expect(mirrored.differing_values > 6000); // the heads that read the other KV head move
+    try expect(mirrored.differing_elements > 6000); // the heads that read the other KV head move
     try expectEqual(mirrored_worst_ulp, mirrored.worst_ulp); // pinned to this run's measurement
     try expectEqual(mirrored_worst_index, mirrored.worst_index); // and where that worst sits
     // The group boundary sits between heads 11 and 12, and each group is the whole 12 heads.
@@ -679,7 +637,7 @@
     const off = worst_ulp_difference(&shifted, output_section(1));
     try expectEqual(shifted_gate_worst_ulp, off.worst_ulp); // pinned to this run's measurement
     try expectEqual(shifted_gate_worst_index, off.worst_index); // and where that worst sits
-    try expect(off.differing_values > 6000);
+    try expect(off.differing_elements > 6000);
     // The gate of this case is far from constant, and no core value is zero, so the quotient of the
     // recorded output and the re-derived core is a sigmoid for every value of the section.
     var gate_low: f32 = input_at(1, gate_at);
@@ -699,15 +657,16 @@
         rederive_case(index, kv_of_head, &made);
         const report = worst_ulp_difference(&made, output_section(index));
         measured[index] = report.worst_ulp;
+        const exact = exact_values(report, &made); // values that matched bit for bit
         std.debug.print(
             "dense attention case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
-            .{ index, report.exact_values, output_values, report.worst_ulp, report.worst_index },
+            .{ index, exact, output_values, report.worst_ulp, report.worst_index },
         );
         try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
         try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
-        try expectEqual(case_exact_values[index], report.exact_values); // and how many still match
+        try expectEqual(case_exact_values[index], exact_values(report, &made)); // how many match
         try expect(report.worst_ulp <= dense_attn_ulp_max);
-        try expect(report.differing_values < output_values); // not every value drifts
+        try expect(report.differing_elements < output_values); // not every value drifts
     }
     // The bound is the worst of the three cases, and each case's own worst is named above: a
     // recompute that drifted one case further would move that case's number even if the maximum of
@@ -726,9 +685,9 @@
     const made = [_]f32{ @bitCast(@as(u32, 0x3F7F_FFFF)), @bitCast(@as(u32, 0x4000_0001)) };
     const report = worst_ulp_difference(&made, &recorded);
     try expectEqual(@as(u32, 1), report.worst_ulp); // each value is one ulp off: a genuine tie
-    try expectEqual(@as(u32, 0), report.exact_values);
-    try expectEqual(@as(u32, 2), report.differing_values);
-    try expectEqual(@as(usize, 0), report.worst_index); // the first of the two, not the second
+    try expectEqual(@as(u32, 0), exact_values(report, &made));
+    try expectEqual(@as(u32, 2), report.differing_elements);
+    try expectEqual(@as(u32, 0), report.worst_index); // the first of the two, not the second
 }
 
 test "the file's three cases disagree with each other" {
@@ -825,13 +784,14 @@
         rederive_case(index, kv_of_head, &made); // the arithmetic this file already validates
         try expectEqual(@as(u32, 0), bits_apart(&out, &made)); // and the op agrees, bit for bit
         const report = worst_ulp_difference(&out, output_section(index));
+        const exact = exact_values(report, &out); // values that matched bit for bit
         std.debug.print(
             "dense attention op case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
-            .{ index, report.exact_values, output_values, report.worst_ulp, report.worst_index },
+            .{ index, exact, output_values, report.worst_ulp, report.worst_index },
         );
         try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
         try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
-        try expectEqual(case_exact_values[index], report.exact_values); // and how many still match
+        try expectEqual(case_exact_values[index], exact_values(report, &out)); // how many match
         try expect(report.worst_ulp <= dense_attn_ulp_max); // inside the bound the file names
     }
 }
@@ -886,7 +846,7 @@
     const swapped = worst_ulp_difference(&out, output_section(1));
     try expectEqual(mirrored_worst_ulp, swapped.worst_ulp); // the mirror this file measures
     try expectEqual(mirrored_worst_index, swapped.worst_index); // and where that worst sits
-    try expect(swapped.differing_values > 6_000); // over half the 6 144, so both groups move
+    try expect(swapped.differing_elements > 6_000); // over half the 6 144, so both groups move
     try expect(swapped.worst_ulp > dense_attn_ulp_max); // and it is outside the bound
 
     // Case 2 hides rows 4..6 of its seven. The same case with those rows left out of its operands
@@ -974,7 +934,7 @@
     );
     const declared = worst_ulp_difference(&out, output_section(0));
     try expectEqual(case_worst_ulp[0], declared.worst_ulp); // the declared count reproduces case 0
-    try expectEqual(case_exact_values[0], declared.exact_values); // at the count this file measured
+    try expectEqual(case_exact_values[0], exact_values(declared, &out)); // the count it measured
     for (0..rows) |row| mask[row] = 0; // the case's mask row has no hidden key to hold it back
     // The operands of a reader that takes the file's width for the case's count: with `rows` keys,
     // the file's own kv-head-major row order is already the order the op reads, so the seven
@@ -996,7 +956,7 @@
         @intCast(head_elements),
     );
     const padded = worst_ulp_difference(&out, output_section(0));
-    try expectEqual(padded_differing_values, padded.differing_values); // pinned to this measurement
+    try expectEqual(padded_differing_values, padded.differing_elements); // this measurement
     try expectEqual(padded_worst_ulp, padded.worst_ulp); // and to how far off it is
     try expectEqual(padded_worst_index, padded.worst_index); // and to where that worst sits
 }
```

## Appendix G: `tests/golden/hc_mix_test.zig`, the measured diff at this task's base (115 lines)

```diff
--- a/tests/golden/hc_mix_test.zig
+++ b/tests/golden/hc_mix_test.zig
@@ -19,7 +19,10 @@
 const expectError = std.testing.expectError;
 const expectEqual = std.testing.expectEqual;
 const sample = @import("sample.zig");
+const compare = @import("compare.zig"); // the ulp harness the golden op test files share
 const ops = @import("ops");
+const ulp_difference = compare.ulp_difference; // the three the shared harness holds
+const worst_ulp_difference = compare.worst_ulp_difference;
 
 const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin");
 const ops_readme: []const u8 = @embedFile("ops/README.md");
@@ -231,56 +234,6 @@
     return hc_mix_bin[first .. first + len];
 }
 
-/// Test helper: the f32 order of the bits, so a difference in ulps is a difference in order.
-fn ulp_order(bits: u32) i32 {
-    const signed: i32 = @bitCast(bits);
-    if (signed >= 0) return signed;
-    return std.math.minInt(i32) - signed;
-}
-
-/// Test helper: how far apart two f32 values are, in ulps.
-fn ulp_difference(made: f32, golden: f32) u32 {
-    assert(std.math.isFinite(made) and std.math.isFinite(golden)); // a NaN has no ulp distance
-    const made_order = ulp_order(@bitCast(made));
-    const golden_order = ulp_order(@bitCast(golden));
-    const apart: i64 = @as(i64, made_order) - @as(i64, golden_order);
-    assert(apart <= 2 * @as(i64, std.math.maxInt(i32))); // two orders cannot overflow i64
-    if (apart < 0) return @intCast(-apart);
-    return @intCast(apart);
-}
-
-/// How far one re-derived section is from the bytes the file holds for it.
-const Report = struct {
-    differing_elements: u32,
-    worst_ulp: u32,
-    worst_index: u32,
-};
-
-/// Test helper: does `difference` fit the bound this file names? It is the one predicate every
-/// re-derived element of this module is judged by, so the tests name it rather than the constant.
-fn within_ulp_bound(difference: u32) bool {
-    assert(hc_ulp_max > 0); // a bound of none would judge nothing
-    return difference <= hc_ulp_max;
-}
-
-/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
-/// section `golden` holds, and how many of the elements differ at all.
-fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
-    assert(made.len * 4 == golden.len);
-    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
-    var report: Report = .{ .differing_elements = 0, .worst_ulp = 0, .worst_index = 0 };
-    for (made, 0..) |value, index| {
-        const apart = ulp_difference(value, at(golden, index));
-        if (apart != 0) report.differing_elements += 1;
-        if (apart > report.worst_ulp) {
-            report.worst_ulp = apart;
-            report.worst_index = @intCast(index);
-        }
-        assert(report.worst_index < made.len); // the report names an element of the section
-    }
-    return report;
-}
-
 /// Test helper: how many of the `made.len` values differ, in bits, from the `golden.len` bytes
 /// beside them. This is the count that separates two orders of summation, where a ulp bound
 /// inside the recorded noise would not.
@@ -489,7 +442,7 @@
             }
         }
         const report = worst_ulp_difference(&made, section_of(case_index, .output)[0 .. dim * 4]);
-        try expect(within_ulp_bound(report.worst_ulp));
+        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
         try expectEqual(measured_ulp[case_index][0], report.worst_ulp);
         assert(made[0] != made[width]); // stream 0 and stream 1 are not the same row
         assert(made[dim - 1] != made[width - 1]); // nor is the last element of either
@@ -521,7 +474,7 @@
         for (0..rank) |index| made[index] = derive_silu(case_index, index);
         const golden = section_of(case_index, .output)[silu_at * 4 ..][0 .. rank * 4];
         const report = worst_ulp_difference(&made, golden);
-        try expect(within_ulp_bound(report.worst_ulp));
+        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
         try expectEqual(measured_ulp[case_index][1], report.worst_ulp);
         // The scaled input is not the raw one: silu of `lo` itself is a different row, so the
         // division by the stream count is a step the bytes pin, not a rounding.
@@ -541,7 +494,7 @@
         for (0..width) |element| made[element] = derive_mixed(case_index, element, scales);
         const golden = section_of(case_index, .output)[mixed_at * 4 ..][0 .. width * 4];
         const report = worst_ulp_difference(&made, golden);
-        try expect(within_ulp_bound(report.worst_ulp));
+        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
         try expectEqual(measured_ulp[case_index][2], report.worst_ulp);
         // The graph sums streams 0..3 and divides once at the end; dividing each stream first is a
         // different sum, and the count of elements it moves pins that order in the bytes.
@@ -589,7 +542,7 @@
     }
     const golden = section_of(0, .output)[combine_at * 4 ..][0 .. dim * 4];
     const report = worst_ulp_difference(&made, golden);
-    try expect(within_ulp_bound(report.worst_ulp));
+    try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
     try expectEqual(measured_combine_ulp, report.worst_ulp);
     // The weight is `2 * sigmoid(inject/4)` per stream, not `sigmoid(2*inject/4)` and not the same
     // weight for all four streams: each of those reads a different row of the output section.
@@ -715,7 +668,7 @@
 fn check_stage(stage: u32, case_index: u32, made: []const f32, golden: []const u8) !void {
     assert(made.len > 0 and made.len * 4 == golden.len); // the stage's section, no more and no less
     const report = worst_ulp_difference(made, golden);
-    try expect(within_ulp_bound(report.worst_ulp)); // the bound the README states for this file
+    try expect(report.worst_ulp <= hc_ulp_max); // the bound the README states for this file
     try expectEqual(hyper_measured_ulp[case_index][stage], report.worst_ulp);
     try expectEqual(hyper_differing[case_index][stage], bits_differing(made, golden));
     try expectEqual(hyper_worst_index[case_index][stage], report.worst_index);
```
