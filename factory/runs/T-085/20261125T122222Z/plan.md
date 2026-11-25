PLAN
## T-085: Gated dense attention reference op

## 1. Goal

Add `src/ops/attention.zig`: one query token of gated dense attention - `Q * K^T * scale` plus the
causal mask, a max-subtracted softmax, the weighted sum of the `V` rows, and the `sigmoid(gate)`
multiply - into caller-provided scratch with no allocation, and make the existing
`tests/golden/dense_attn_test.zig` consume that op and compare it against every recorded case.

## 2. Assumptions

- The op is one query token against its cached keys, so `n_kv` is `mask.len`; the caller passes one
  mask value per cached key row. The task text and `tests/golden/ops/README.md` give the mask that
  way (case 2's mask holds `0, 0, 0, 0, -inf, -inf -inf` for 7 rows); no row count parameter is
  added.
- `Q` and the gate are one tensor of `query_heads * head_elements` values; `K` and `V` are
  `kv_heads * mask.len * head_elements`, kv-head-major then row then element - exactly the byte map
  `tests/golden/ops/README.md` records ("kv-head-major then row then element, a row at
  `(kv * 7 + row) * 256`").
- The KV group mapping is `h / (query_heads / kv_heads)`. The base file `tests/golden/gen/dense_attn.c:478`
  states the broadcast as `kh = h / GQA; // GQA heads share one KV head` for `GQA =
  attn_head_count / attn_head_count_kv` (`:471-472`); the golden README records it for this model as
  query heads 0..11 onto KV head 0 and 12..23 onto KV head 1.
- Shapes the caller can get wrong are `error`s; shapes that only come from the tensor `len`s the op
  is handed are `assert`s. `mask.len` is the only count a caller can legitimately get out of range.
- Arithmetic order is fixed to what the existing `rederive_head` of `tests/golden/dense_attn_test.zig`
  does, so the op's outputs equal that helper's bit for bit and the case comparisons keep their
  recorded bounds. Nothing in the plan re-tunes `dense_attn_ulp_max`, `dense_attn_gate_ulp_max`,
  `mirrored_worst_ulp` or `shifted_gate_worst_ulp`.
- `gate` holds the raw pre-sigmoid value (the fixture's gate rows are drawn uniform in (-8, 8), and
  `dense_attn.c:237` records that the model's gate is the second half of the Q projection, sigmoided
  at `qwen4exp.cpp:849`), never a sigmoid already.
- A mask value is `0` or `-inf` in this framing. The op refuses when the largest mask value is not
  finite, which is the all-keys-hidden case here and keeps a `+inf` mask from producing NaN.
- `usize` stays out of `src/`: the op's index arithmetic is `u64`. `usize_count` is an advisory
  `no_increase` metric, not a gate, and the new test code raises it (see §8).

## 3. Files

| File | Change | Lines (before -> after) |
|---|---|---|
| `src/ops/attention.zig` | new: the op, its error set, and its six unit tests. Appendix A | 0 -> 474 |
| `src/ops.zig` | import the module, re-export `attention`, register the file in the area's `test` block. Appendix B | 49 -> 52 (`+3`) |
| `build.zig` | the golden module for `tests/golden/dense_attn_test.zig` takes the ops module | 106 (1 line changed, `+1 -1`) |
| `tests/golden/dense_attn_test.zig` | three new golden tests plus two helpers and three measured constants. Appendix D | 778 -> 1029 (`+251`) |
| `tests/equivalent_mutants.jsonl` | one claimed-equivalent guard-swap (reason in §7 item 12) | 8 -> 9 (`+1`) |

`git diff --numstat` after the change, measured in this session on a copy of the task base with the
appendices applied:

```
1	1	build.zig
3	0	src/ops.zig
474	0	src/ops/attention.zig
251	0	tests/golden/dense_attn_test.zig
```

(The fifth file, `tests/equivalent_mutants.jsonl`, is an append of the single line of Appendix E;
`wc -l` takes it from 8 to 9.)

## 4. Design

### 4.1 `src/ops/attention.zig`

Error set, one name per refusal, all four reachable and each pinned by a test (§7 item 10):

```zig
pub const AttentionError = error{
    HeadElementsInvalid,
    NoCachedKeys,
    ScratchTooSmall,
    AllKeysMasked,
};
```

The one public function, argument order `out, q, gate, k, v, mask, scores, scale, head_elements`
(the output first, then the four operands in the file's byte-map order, then scratch, then the two
scalars):

```zig
pub fn attention(
    out: []f32,
    q: []const f32,
    gate: []const f32,
    k: []const f32,
    v: []const f32,
    mask: []const f32,
    scores: []f32,
    scale: f32,
    head_elements: u32,
) AttentionError!void
```

No container-scope constant is added in `src/`: `head_elements`, `scale` and the head counts are
parameters, and the fixture widths live in the test section as literals.

Guard chain, in this order, each refusal a different error, and §7 item 10 feeds one input that
trips each condition plus an input that trips two adjacent ones:

1. `head_elements == 0` -> `HeadElementsInvalid` (every length below is divided by it).
2. `keys == 0` where `keys: u64 = @intCast(mask.len)` -> `NoCachedKeys`.
3. `@as(u64, scores.len) < keys` -> `ScratchTooSmall` (one weight slot per key).
4. `!std.math.isFinite(mask_top)` where `mask_top` is the max over `mask` -> `AllKeysMasked`. This
   scan is hoisted above the head loop so that no output is written when every key is hidden.

`keys` is a `u64` for every index product (`head * elements`, `row * elements`), so `usize` never
appears in this file.

Assertions inside `attention` (8, all able to fire on a hand-assembled slice):

- `assert(@as(u64, q.len) % elements == 0)` - `q` is whole head vectors.
- `assert(@as(u64, k.len) == @as(u64, v.len))` - `k` and `v` are the same shape.
- `assert(@as(u64, k.len) % row_elements == 0)` where `row_elements = keys * elements` - `k` and `v`
  are whole KV heads.
- `assert(kv_heads > 0)` - with no KV head no query head has a row.
- `assert(query_heads % kv_heads == 0)` - the groups are exact, no remainder head.
- `assert(@as(u64, out.len) == @as(u64, q.len))` - one output value per element of `q`.
- `assert(@as(u64, gate.len) == @as(u64, q.len))` - one gate value per output value.
- `assert(sum >= 1.0)` inside the head loop - the row holding `top` contributes `exp(0) = 1`, so the
  reciprocal of `sum` is real; this is the postcondition of the max subtraction, not a restatement of
  it, because `sum` is the f64 accumulation the loop writes.

Derived quantities: `elements: u64 = @intCast(head_elements)`; `keys: u64 = @intCast(mask.len)`;
`query_heads: u64 = @divTrunc(q.len, elements)`; `row_elements: u64 = keys * elements`;
`kv_heads: u64 = @divTrunc(k.len, row_elements)`; `heads_per_kv: u64 = @divExact(query_heads,
kv_heads)`; `weights = scores[0..keys]`.

Per query head `head` (0..query_heads): `head_base = head * elements`,
`kv_base = (head / heads_per_kv) * row_elements`, and for row `row` (0..keys)
`row_base = kv_base + row * elements`.

Arithmetic, in the order the golden re-derivation runs it:

- score: `total: f32 = 0; for (0..elements) |e| total += q[head_base + e] * k[row_base + e];` then
  `weights[row] = total * scale + mask[row]`, and `top = @max(top, weights[row])` with `top` starting
  at `-inf` (Appendix A cites `ggml/src/ggml-cpu/ops.cpp:5647`, `:5655`, `:5667-5668` - the
  `slope`-1.0 mask add of `:5637`).
- softmax: `weights[row] = @exp(weights[row] - top)`, `sum: f64` accumulating
  `@as(f64, weights[row])`, then `const reciprocal: f32 = @floatCast(1.0 / sum);` and
  `weights[row] *= reciprocal` (`ops.cpp:5675`, `:5682-5683`).
- values and gate: per element, `core: f32 = 0; for (0..keys) |row| core += weights[row] *
  v[kv_base + row * elements + e];` then `out[head_base + e] = core * (1.0 / (1.0 +
  @exp(-gate[head_base + e])))` (`ggml/src/ggml-cpu/vec.h:319` `ggml_vec_mad_f32`, called row at a
  time at `ggml/src/ggml-cpu/ops.cpp:4474`; the sigmoid `ggml/src/ggml-cpu/vec.h:936`).

Invariants: nothing is written to `out` or `scores` before the guards pass; on return every element
of `out` holds a value and `scores[0..keys]` holds the last head's weights; no allocator is
mentioned anywhere in the file (the `no-allocation-in-op` metric stays 0 for this file).

### 4.2 `src/ops.zig` (Appendix B, the whole file)

Three added lines, in the existing alphabetical-by-module position: `const attention_module =
@import("ops/attention.zig");`, `pub const attention = attention_module.attention;`, and
`_ = @import("ops/attention.zig");` inside the file's existing `test {}` block - the registration
the `registered-files` and `referenced-files` gates need, and the anchor that makes Zig compile and
run the module's tests before any product caller exists.

### 4.3 `build.zig` (one line)

Base line 88 reads `.{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = false },` (measured:
`grep -n 'dense_attn_test' build.zig` -> `88:`). It becomes `takes_ops = true`, which puts the ops
module in that test module's `addImport` list (`build.zig:71-91`) so the file's new
`@import("ops").attention` resolves. No other golden module changes.

### 4.4 `tests/golden/dense_attn_test.zig` (Appendix D, the whole file)

Two helpers and three constants, added at container scope, plus three tests:

- `fn case_operands(case_index: usize, q: []f32, gate: []f32, k: []f32, v: []f32, mask: []f32) usize`
  - copies one case's operand sections into the caller's buffers with the file's own `input_at` and
  `aux_at` readers and returns `case_n_kv(case_index)`, the row count the case declares for itself.
  The file stores K and V with every KV head holding all `rows` recorded rows; the op reads
  `kv * n_kv + row`, so the helper moves the rows into that order. Preconditions, asserted:
  `q.len == q_values and gate.len == gate_values`, `k.len == kv_values and v.len == kv_values`,
  `mask.len == rows`, and `kv_head_count * n_kv * head_elements <= k.len`.
- `fn bits_apart(a: []const f32, b: []const f32) u32` - counts how many index pairs differ in their
  f32 bits, via `@as(u32, @bitCast(...))`. Asserts: `a.len == b.len`, and `a.len % head_elements == 0`
  (a whole number of output head vectors).
- `const padded_differing_values: u32 = 5_631;`, `const padded_worst_ulp: u32 = 2_179_618_277;`,
  `const padded_worst_index: usize = 2_430;` - measured in this session by running case 0 through
  the op with all 7 recorded rows instead of its declared 1 (§7 item 14). §8 gives how they are
  pinned; they are the only new numbers in the file.

No existing helper, constant, comptime block or test body in that file changes.

## 5. Template

- `src/ops/attention.zig` copies the shape of `src/ops/delta_net.zig` (measured 514 lines: a
  21-line `//!` header naming the model reference and the golden file, a `pub const <Op>Error`, one
  `pub fn`, a `// Tests` rule, a `/// Test helper:` const block of small literal fixtures, then
  tests) and its guard-chain style: each guard is one `if ... return error.X;` with a trailing
  comment naming the work the guard protects. `src/ops/conv1d.zig` and `src/ops/router.zig` are the
  other two files of that shape.
- The three golden tests copy the shape of the existing tests of `tests/golden/dense_attn_test.zig`
  (the `worst_ulp_difference` report, then `try expectEqual(expected_ulp, report.worst_ulp)` with
  `std.debug.print` above each) and of `tests/golden/gdn_step_test.zig`, which is the only other
  golden file whose module takes the ops module - `build.zig:89` is the row that shows that flag.
  Do not copy the trailing `if (report.worst_ulp > bound) print` diagnostic block that
  `tests/golden/rope_test.zig:134` and `tests/golden/swiglu_test.zig:81` carry: in these tests the
  `expectEqual` of the measured worst sits above it, so that block can never run.

## 6. Steps

Each Check is a command with the output measured in this session's scratch tree; run it after the
step named.

1. Create `src/ops/attention.zig` from Appendix A, verbatim.
   Check: `wc -l src/ops/attention.zig` -> `474`; `grep -c usize src/ops/attention.zig` -> `0`.
2. Add the three lines of Appendix B to `src/ops.zig`.
   Check: `wc -l src/ops.zig` -> `52`; `grep -n 'attention' src/ops.zig` -> the import, the
   re-export and the `@import` inside `test {}`.
3. Set `takes_ops = true` on `build.zig:88`.
   Check: `grep -n 'dense_attn_test' build.zig` ->
   `88:        .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },`.
4. Replace `tests/golden/dense_attn_test.zig` with Appendix D.
   Check: `wc -l tests/golden/dense_attn_test.zig` -> `1029`; `git diff --numstat` for it -> `251  0`.
5. `zig fmt src build.zig` then `zig build test` with a fresh `ZIG_LOCAL_CACHE_DIR`.
   Check: exit 0, and the three printed lines exactly
   `dense attention op case 0: 5910 of 6144 values exact, worst 3 ulps at element 240`,
   `dense attention op case 1: 3653 of 6144 values exact, worst 3760 ulps at element 4814`,
   `dense attention op case 2: 4115 of 6144 values exact, worst 3985 ulps at element 3179`.
   Read the exit code, not the `failed command: ... --listen=-` line.
6. Append Appendix E's one line to `tests/equivalent_mutants.jsonl`.
   Check: `wc -l tests/equivalent_mutants.jsonl` -> `9`.
7. `fitness/run.sh . "$TMPDIR/fitness"` (with the mutation base the round's prompt gives).
   Check: every gate `pass`; `usize_count` is `warn` with value 135 (see §8).
8. Mutation pass over the changed lines only (`FITNESS_MUTATION_BASE=HEAD fitness/run.sh` in a copy,
   or the command in the round prompt). Check: `mutants_survived` 0. Do not run a whole-tree pass.

## 7. Tests

Six new unit tests in `src/ops/attention.zig` (Appendix A) and three new golden tests in
`tests/golden/dense_attn_test.zig` (Appendix D). The unit fixtures are literal: `width_two = 2`
elements, `q_pair = {3, 1}`, `k_row = {1, 2}`, `v_row = {4, -2}`, `mask_read = {0}`,
`gate_zero_pair = {0, 0}`, and every unwritten slot is prefilled with
`unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF))`, a quiet NaN no result of these fixtures can
produce.

1. `one key answers that key's value times the sigmoid of its gate` - `n_kv = 1`, gate `{0, -2}`,
   `scale` 0.25, a 4-slot scratch for 1 key. Asserts `scores[0] == 0x3F80_0000` (the weight 1, and
   not the score 1.25, which would be `0x3FA0_0000`); `out[0] == 0x4000_0000` (4 * 0.5) and
   `out[1] == 0xBE_74_20A9` (the measured bits of -2 * sigmoid(-2)); `out[1]` is not NaN and is not
   `v_row[1]`, so the gate really moved it off the value; `scores[1..4]` still hold the `unwritten`
   pattern, so the op wrote nothing past `mask.len`; no output slot is NaN.
2. `equal scores average the values of the key rows that head reads` - four identical key rows
   `{1, 2}`, value rows whose first column is 1, 3, 5, 7, mask all zeros, `scale` 1: every weight is
   `0x3E80_0000` (0.25, so the row is flat and one key did not win) and `out` is `0x4000_0000`
   (mean 4, gate 0.5) and `0x0000_0000`.
3. `the row maximum comes off every score before the exponential` - the same four rows and values at
   scores of 1e8 (`q_big = {10000, 0}`, rows `{10000, 1}`): every weight is again `0x3E80_0000` and
   `out` again `0x4000_0000` / `0x0000_0000`. The negative space is asserted on the score itself:
   `try expect(std.math.isInf(@exp(raw)))` for `raw: f32 = 1.0e8` - without the subtraction each
   exponential is `+inf`, the `f64` sum is `inf`, every weight becomes NaN and the 0.25 asserts fail.
4. `a key masked with minus infinity changes nothing` - four keys with rows
   `k_four = {1,2, 1,2, 2,0, 3,0}` and values `v_four = {1,0, 3,0, 100,0, 200,0}`, mask
   `{0, 0, -inf, -inf}`, `scale` 1, against the same call with the two hidden rows left out of the
   operands (`k_two`, `v_two`, mask `{0, 0}`): the two answers are asserted the same bits element by
   element; `out` is `0x3F80_0000` and `0x0000_0000`; the four weights are `0.5, 0.5, 0, 0` (the
   hidden rows carry no weight); and `k_four[4] != k_four[0] and v_four[4] != v_four[0]`, so the
   hidden rows are not empty operands and that zero is the mask's doing. A mask the op ignored would
   answer 4.2, not 1, at `out[0]`.
5. `query head h reads KV head h divided by the heads per KV head` - four identical query heads of
   two elements, two KV heads of one row each (`k_heads = {1,0, 0,2}`, `v_heads = {2,0, 0,4}`), one
   key, gate 0, `scale` 1, so `heads_per_kv` is 2 here and 12 in the recorded case: the eight output
   bit patterns are asserted literally (`0x3F80_0000, 0, 0x3F80_0000, 0` for heads 0-1 from KV head 0,
   then `0, 0x4000_0000, 0, 0x4000_0000` for heads 2-3 from KV head 1), plus `scores[0] ==
   0x3F80_0000`. A fold that took the remainder instead of the quotient pairs head 0 with head 2 and
   fails the first assert.
6. `a zero head width, no keys, a short scratch and a hidden row are refused, and 1 answers` - the
   guard chain in order, with two calls that trip two conditions at once so each junction is pinned:
   `head_elements = 0` with an empty `mask` too -> `HeadElementsInvalid` (width before key count: the
   swapped order would answer `NoCachedKeys`); `no_keys[0..0]` with a legal scratch ->
   `NoCachedKeys` (key count before the mask scan, which would answer `AllKeysMasked` for that same
   call); `scores[0..1]` against the two keys of `mask_two` -> `ScratchTooSmall`, and `k_rows` really
   holds both rows so the refusal is the scratch's; the same 1-slot scratch with `mask_hidden` (both
   keys hidden) -> `ScratchTooSmall`, pinning scratch before mask scan. Then `out` is asserted to
   still hold `0xFFFF_FFFF` in both slots - a refusal writes nothing. A scratch of exactly the two
   slots the keys need is accepted (`mask_part = {0, -inf}`), answering `0x3F80_0000` and
   `0x0000_0000`, so the bound is one short and not one too many. `mask_hidden` with a legal scratch
   -> `AllKeysMasked`. The smallest legal shape (`head_elements = 1`, one key, `scale` 0.5) answers
   `0x4060_0000` with weight `0x3F80_0000`. Finally an exhaustive `switch` over the four error names
   compiles, which pins the size of the error set.
7. `the area's attention answers each case at the worst that case measures` (golden, Appendix D) -
   each of the three cases in turn: `case_operands` fills the file's buffers and returns the case's
   own `n_kv` read from its aux section; `out` is prefilled with the `unwritten` NaN pattern and the
   op runs with `k[0 .. kv_head_count * n_kv * head_elements]` and `mask[0..n_kv]`; then
   `for (out) |value| try expect(std.math.isFinite(value))` (every output slot was written - no core
   value of these cases is a NaN), `rederive_case(index, kv_of_head, &made)` runs beside it, and
   `try expectEqual(@as(u32, 0), bits_apart(&out, &made))` asserts the op is bit for bit the
   re-derivation this file already validates. `worst_ulp_difference(&out, output_section(index))` is
   printed and pinned by three equalities to the base file's measured per-case constants -
   `case_worst_ulp[index]` (3 / 3 760 / 3 985), `case_worst_index[index]` (240 / 4 814 / 3 179) and
   `case_exact_values[index]` (5 910 / 3 653 / 4 115) - and inside the bound the base file names:
   `try expect(report.worst_ulp <= dense_attn_ulp_max)`.
8. `the op reads its group's KV head and nothing behind a mask of minus infinity` (golden) - case 1,
   which declares all 7 rows: the test asserts `held == kv_values` (so the exchange moves whole KV
   heads), swaps KV head 0's rows with KV head 1's in both `k` and `v`, and asserts the op's report
   equals the mirrored-mapping numbers this file already holds:
   `try expectEqual(mirrored_worst_ulp, swapped.worst_ulp)` and
   `try expectEqual(mirrored_worst_index, swapped.worst_index)`, plus
   `try expect(swapped.differing_values > 6000)` and `try expect(swapped.worst_ulp >
   dense_attn_ulp_max)`. Then case 2, which hides 3 of its 7 rows: `visible` counts the unhidden rows
   and the test asserts `visible == 4`; every V row it drops is asserted non-zero at its first
   element, so the short operand really leaves drawn values out; the call over the 4 visible rows is
   asserted bit-identical to the call over all 7 (`bits_apart(&full, &dropped) == 0`), and its report
   keeps `case_worst_ulp[2]` and `case_worst_index[2]`. A `-inf` mask row that still entered the
   maximum or the sum would move all of those.
9. `the op reads the rows a case declares and not the padding the file records` (golden) - case 0,
   `try expectEqual(@as(usize, 1), n_kv)`; the op over that one row reproduces `case_worst_ulp[0]`
   and `case_exact_values[0]`; then the mask is set to 7 zeros and the same call over
   `k[0..kv_values]` / `mask[0..rows]` is pinned to the three new measured literals:
   `padded_differing_values` (5 631), `padded_worst_ulp` (2 179 618 277) and `padded_worst_index`
   (2 430). Reading the padding still passes every other assertion in the file, so these three
   literals are the only thing that pins the row count - the reason they are equalities to a
   measurement and not a slack bound.
10. The fixture-shape asserts of those tests, in the file's `comptime` block:
    `assert(padded_worst_ulp > dense_attn_ulp_max)` - reading the padding stays outside the bound a
    right answer is inside; it sits beside the base file's existing
    `assert(mirrored_worst_ulp > dense_attn_ulp_max)` and `assert(shifted_gate_worst_ulp >
    dense_attn_gate_ulp_max)`. `case_operands` asserts `q.len == q_values and gate.len ==
    gate_values`, `k.len == kv_values and v.len == kv_values`, `mask.len == rows` and
    `kv_head_count * n_kv * head_elements <= k.len`; `bits_apart` asserts `a.len == b.len` and
    `a.len % head_elements == 0`. Each of those can fire: they are claims about the caller's buffers,
    not about the types.
11. Negative space of the golden calls: the op returns an error union and every golden call is
    `try`-ed, so a refusal (a zero width, an empty mask, a short scratch, an all-`-inf` mask) fails
    the test instead of being ignored; `case_operands` returns the count the case declares, so a
    hardcoded row count in a test cannot pass case 0 and case 1 alike.
12. Claimed equivalent mutant (`tests/equivalent_mutants.jsonl`, Appendix E): the `guard-swap` of
    the `NoCachedKeys` and `ScratchTooSmall` guards. With `keys == 0` the comparison
    `@as(u64, scores.len) < keys` is false for every possible `scores.len`, and with `keys != 0` the
    first guard is false in both orders, so no input distinguishes the two orders. Items 6's two
    separate cases still pin each guard alone.
13. Every expected number in the unit tests is a literal bit pattern, so a mutant that moves a
    fixture constant (`width_two`, `q_pair`, `k_row`, `v_row`, `mask_read`, `gate_zero_pair`) changes
    an output and fails: the build still compiles, which is what makes the mutant reachable.
14. The three `padded_*` constants are pinned by the asserts of item 10 and by nothing else; they are
    measured, not derived, and §8 lists the risk that a later change to the fixture moves them.

## 8. Fitness risks

- `function-length` (`fn_lines_max <= 70`): the base tree's longest function is 65 lines. Appendix
  A's `attention` measures 65 lines with 8 asserts, and the two new test helpers measure 21 and 8, so
  the maximum stays 65. If any edit pushes `attention` past 70, split the per-head body into a
  `/// Test helper:`-free `fn` - do not delete asserts.
- `line-length`: 4 lines of the first draft were 101-110 columns; Appendix A is the wrapped version
  and measures `line_length_max` 100 (the same as the base tree, which already has lines at 100).
  `zig fmt` does not wrap anything, so the wrapping in Appendix A is load-bearing.
- `assertion-density` (>= 2 over `asserts / density_functions`): base measured `asserts` 491,
  `density_functions` 236, `assert_density` 2.0084745762711864 - density 2.08 over 236 functions,
  which is above the gate but the margin is thin, and the gate counts each function with >= 1 assert.
  Appendix A's `attention` is 8 asserts / 65 lines and Appendix D's helpers are 4 asserts / 21 lines
  and 1 assert / 8 lines, so `asserts` 505 over `density_functions` 239 measures 2.0418410041841004,
  an increase. Do not "help" the density with restatements: `no-vacuous-asserts` was 0 in the base
  tree and stays 0 with Appendix A and D as written (measured).
- `no-allocation-in-op`: the new file has no allocator and no `std.*Allocator` import;
  `allocation_sites` stays 3 (the three existing sites elsewhere).
- `layering` / `registered-files` / `referenced-files`: the new file sits in the `ops` area and
  imports only `std`; it is registered in `src/ops.zig`'s `test {}` block and reached from the test
  module in `build.zig`. Measured: 0 violations.
- `tests-never-shrink`: 399 -> 408 declarations (6 unit + 3 golden).
- `explicit-int-sizes` (`usize_count`, advisory `no_increase`): 123 -> 135. It is a `warn`, not a
  gate (`fitness/manifest.json`: `"on": "warn"`), and the rise is entirely in the new test code,
  which copies the surrounding file's `usize` style (`case_index`, the `for (0..head_count)` loops).
  `src/ops/attention.zig` itself holds 0 `usize`; keep it that way or the advisory grows further.
- `mutation`: measured by `FITNESS_MUTATION_BASE=HEAD fitness/run.sh` over a copy of the task base
  with these appendices applied: 47 planted, 46 killed, 8 did not compile, 1 claimed equivalent
  (item 12), `mutants_survived` 0, `mutants_equivalent` 1, `mutation_score` 1, 126 s. The planted set
  reaches the container-scope fixture constants of the new `src/` file (each limit mutant fails a
  literal output assert) and the guard chain. The guard chain needs item 6's two double-condition
  calls: without them a guard moved one slot along the chain survives.
- `fuzz-coverage` (`fuzz_edges`, tracked, noise): 844 base, 888 and 902 in two runs of the same tree.
  It is Zig's own edge count and not predicted.
- Golden acceptance: the op equals `rederive_head`'s output bit for bit (item 7's `bits_apart` == 0
  for all three cases), so the recorded `dense_attn_ulp_max` (3 985), `dense_attn_gate_ulp_max`
  (3 760), `case_worst_ulp` and `case_exact` all keep the values the base file measures: case 0
  5 910 of 6 144 exact and worst 3 ulps at 240, case 1 3 653 exact and 3 760 at 4 814, case 2 4 115
  exact and 3 985 at 3 179 (printed by the base file's own recompute test and reproduced verbatim by
  the new golden test). `mirrored_worst_ulp` (16 996 132 297) and `shifted_gate_worst_ulp` (4 001)
  are untouched.
- Risk the plan cannot measure: the three `padded_*` constants depend on `tests/golden/ops/dense_attn.bin`
  staying byte-identical. They are asserts of measured literals, not bounds, so a regenerated golden
  fails them loudly rather than silently.

```fitness-prediction
{"files": 51, "functions": 308, "tests": 408, "loc": 21970, "fn_lines_max": 65, "line_length_max": 100, "asserts": 505, "assert_density": 2.0418410041841004, "density_functions": 239, "recursive_fns": 0, "todo_count": 0, "usize_count": 135, "allocation_sites": 3, "vacuous_asserts": 0, "unreferenced_files": 0, "unregistered_files": 0, "layer_violations": 0, "fuzz_tests": 6, "alloc_untested_files": 0, "dependencies": 0, "import_cycles": 0, "parse_errors": 0, "swallowed_errors": 0, "unbounded_loops": 0, "mutation_score": 1, "mutation_ok": 1, "mutants_planted": 47, "mutants_killed": 46, "mutants_survived": 0, "mutants_equivalent": 1}
```

## 9. Out of scope

- No change to any golden `.bin`, to `tests/golden/gen/dense_attn.c`, or to `tests/golden/ops/README.md`.
- No change to the base constants of `tests/golden/dense_attn_test.zig` (`dense_attn_ulp_max`,
  `dense_attn_gate_ulp_max`, `mirrored_worst_ulp`, `shifted_gate_worst_ulp`, `readme_worst_ulp`,
  `case_worst_ulp`, `case_worst_index`, `case_exact`) or to any test that already exists there; only
  the three new tests and two new helpers are added.
- No KV cache, no RoPE, no causal-mask builder, no multi-token loop, no tiling or blocking, no AVX,
  no quantized-cache dequantization inside the op, no `model/` or `cli/` wiring, no caller in
  `src/` other than the re-export in `src/ops.zig`.
- No new error set in `src/ops.zig`, no change to another area, no new area.
- No mutation run over the whole tree (the round's own pass is enough and a full pass stalls the
  run), and no report file other than the round's own.
- No new `usize` in `src/`, no `TODO`/`FIXME`, no allocation in `src/ops/`.

Appendix A is `src/ops/attention.zig` as the scratch tree holds it; Appendix B is `src/ops.zig`;
Appendix C is the `build.zig` line; Appendix D is `tests/golden/dense_attn_test.zig`; Appendix E is
the one `tests/equivalent_mutants.jsonl` line.

## Appendix A: `src/ops/attention.zig` (474 lines)

The whole file as the scratch tree holds it: it compiles, its six tests pass, and `fitness/run.sh
over the tree that contains it measures `fn_lines_max` 65 for `attention`, 100 columns maximum
in the file, and 0 vacuous asserts. Paste it verbatim (Appendix A is the only owner of this code).

```zig
//! One query token's gated dense attention over the keys it has cached.
//!
//! One query token's gated dense attention over the keys it has cached.
//!
//! The dense attention layer of Qwen3.8-Flash-Next (`qwen4exp`) attends its query heads onto the
//! keys and values it has cached and gates the result: the graph is built at
//! `src/models/qwen4exp.cpp:843`, its `kq_scale` is set at `:838`, and the gate is `ggml_sigmoid`
//! at `:849` and `ggml_mul` at `:852`. The recorded bytes of one token of it are
//! `tests/golden/ops/dense_attn.bin`, whose generated document `tests/golden/ops/README.md` states
//! the shapes of a case -- 24 query heads onto 2 KV heads of 256 elements, the query heads in
//! groups of 12 -- and this op follows them. The KV cache itself, the RoPE of the keys and the
//! causal mask that fills `mask` all belong above this op.
//!
//! The one function is `attention`. A head's scores are its query's dot with each cached key row
//! times `scale`, plus that row's mask value; they are softmaxed with the row maximum subtracted,
//! and the weights price a weighted sum of the value rows; the gate's sigmoid multiplies that sum
//! element by element. The arithmetic runs in the order `tests/golden/dense_attn_test.zig`
//! re-derives the recorded cases, because `tests/golden/ops/README.md` records that a plain-f32
//! version of this arithmetic sits up to 3984 ulps from ggml's bytes, which sum the same terms in
//! another order:
//!
//! - scores: `total += q[e] * k[e]` in element order over f32, then `score = total * scale +
//!   mask[r]` -- `ggml_vec_scale_f32` at `ggml/src/ggml-cpu/ops.cpp:5647` and `wp[i] +=
//!   slope*mp_f32[i]` at `:5655`, with `slope` 1.0 when `max_bias` is 0 (`:5637`), and the model's
//!   `kq_scale` of `1/sqrt(key_length)` at `qwen4exp.cpp:838`.
//! - softmax: `exp(score - row_max)` from a maximum started at `-INFINITY`
//!   (`ggml/src/ggml-cpu/ops.cpp:5667-5668`), the exponentials summed in `ggml_float` (f64) by
//!   `ggml_vec_soft_max_f32` (`ggml/src/ggml-cpu/vec.cpp:531`), and the reciprocal folded into the
//!   weights at the one `float` conversion of `ggml_vec_scale_f32`'s parameter
//!   (`ggml/src/ggml-cpu/ops.cpp:5682-5683`).
//! - values: `total += weight[r] * v[r][e]` in key order over f32, the row-by-row accumulate
//!   `ggml_vec_mad_f32` (`ggml/src/ggml-cpu/vec.h:319`), called as one key's weight times its value
//!   row at a time at `ggml/src/ggml-cpu/ops.cpp:4474`.
//! - gate: `out[e] = total * (1 / (1 + exp(-gate[e])))`, `ggml_vec_sigmoid_f32` at
//!   `ggml/src/ggml-cpu/vec.h:936`, applied as the sigmoid and the multiply of `qwen4exp.cpp`.
//!
//! `q`, `k`, `v` and `gate` are f32 tensors this function reads only: the quantized cache is
//! dequantized by the layer above before it gets here. The caller owns `scores`, which this uses as
//! its workspace, and no allocation happens here.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// The errors of `attention`: every one is a shape the caller handed, not a value in the tensors.
pub const AttentionError = error{
    /// `head_elements` is 0, and every count below divides by it.
    HeadElementsInvalid,
    /// `mask` holds no key, so there is nothing to attend to and the sum below is 0.
    NoCachedKeys,
    /// `scores` holds fewer slots than `mask` holds keys, so a score would not fit.
    ScratchTooSmall,
    /// Every mask value is hidden, so the softmax would price `exp(-inf - -inf)`, which is NaN.
    AllKeysMasked,
};

/// One query token's gated dense attention over `mask.len` cached keys, bit for bit the
/// reference's.
///
/// `q` is `query_heads` head vectors of `head_elements` elements, `gate` the same shape as `q`, and
/// `out` is written with one value per element of `q`. `k` and `v` are `kv_heads` KV heads, each
/// holding `mask.len` rows of `head_elements` elements: the row a query head reads is the row its
/// key sits in, so the cache of a longer prompt is one row per key. Query head `h` reads KV head
/// `h / (query_heads / kv_heads)`: `tests/golden/ops/README.md` records that mapping for this model
/// as query heads 0..11 onto KV head 0 and 12..23 onto KV head 1, in groups of 12.
///
/// `scores` is the caller's scratch and needs `mask.len` slots; it holds the last query head's
/// softmax weights when the call returns and is not read by the caller afterwards. `scale` is the
/// model's `kq_scale`, `1.0f / sqrtf(float(key_length))` at `qwen4exp.cpp:838`, which is exactly
/// 0.0625 for the 256 elements this model records.
///
/// Preconditions: the shapes above, checked by assertion where they come from tensor lengths and by
/// `AttentionError` where a count or a width divides; nothing is written to `out` when an error is
/// returned. Postcondition: every element of `out` is written, and `scores[0 .. mask.len]` holds
/// the weights that priced it, each a finite number in 0 .. 1 that sums to 1 up to rounding.
pub fn attention(
    out: []f32,
    q: []const f32,
    gate: []const f32,
    k: []const f32,
    v: []const f32,
    mask: []const f32,
    scores: []f32,
    scale: f32,
    head_elements: u32,
) AttentionError!void {
    if (head_elements == 0) return error.HeadElementsInvalid; // every count below divides by it
    const elements: u64 = @intCast(head_elements); // one head of `q`, `k`, `v` or `gate`
    const keys: u64 = @intCast(mask.len); // the cached key rows this token reads
    if (keys == 0) return error.NoCachedKeys; // the softmax below divides by their count
    if (@as(u64, scores.len) < keys) return error.ScratchTooSmall; // one score slot per key
    var mask_top: f32 = -std.math.inf(f32); // the largest mask value; a hidden row is -inf
    for (mask) |value| mask_top = @max(mask_top, value);
    if (!std.math.isFinite(mask_top)) return error.AllKeysMasked; // every key hidden, see below

    assert(@as(u64, q.len) % elements == 0); // `q` is whole head vectors
    const query_heads: u64 = @divTrunc(@as(u64, q.len), elements); // 24 for the recorded case
    const row_elements: u64 = keys * elements; // one KV head's rows, stacked
    assert(@as(u64, k.len) == @as(u64, v.len)); // `k` and `v` are the same shape
    assert(@as(u64, k.len) % row_elements == 0); // `k` and `v` are whole KV heads
    const kv_heads: u64 = @divTrunc(@as(u64, k.len), row_elements); // 2 for the recorded case
    assert(kv_heads > 0); // with no KV head there is no row for any query head
    assert(query_heads % kv_heads == 0); // exact groups, the README's 24 query over 2 KV heads
    assert(@as(u64, out.len) == @as(u64, q.len)); // one output value per element of `q`
    assert(@as(u64, gate.len) == @as(u64, q.len)); // one gate value per output value

    const heads_per_kv: u64 = @divExact(query_heads, kv_heads); // 12 for the recorded case
    const weights = scores[0..keys]; // this head's weights, and nothing past them

    for (0..query_heads) |head| {
        const head_base: u64 = head * elements; // the head's `q`, `gate` and `out` elements
        const kv_base: u64 = (head / heads_per_kv) * row_elements; // its KV head's first row
        var top: f32 = -std.math.inf(f32); // the row maximum of ops.cpp:5667-5668
        for (0..keys) |row| {
            const row_base: u64 = kv_base + row * elements; // this key's row in `k`
            var total: f32 = 0; // the dot in f32, over the elements in order
            for (0..elements) |element| {
                total += q[head_base + element] * k[row_base + element];
            }
            weights[row] = total * scale + mask[row]; // scale, then the mask: :5647, :5655
            top = @max(top, weights[row]);
        }
        var sum: f64 = 0; // `ggml_float` of ops.cpp:5675: the sum is never f32
        for (0..keys) |row| {
            weights[row] = @exp(weights[row] - top); // the maximum comes off first
            sum += @as(f64, weights[row]); // the exponentials summed in f64, in key order
        }
        assert(sum >= 1.0); // the row holding `top` gives exp(0) = 1, so the divide is real
        const reciprocal: f32 = @floatCast(1.0 / sum); // one narrowing, ops.cpp:5682-5683
        for (0..keys) |row| weights[row] *= reciprocal; // the weights, ops.cpp:5683
        for (0..elements) |element| {
            var core: f32 = 0; // the weighted sum, ggml_vec_mad_f32 at vec.h:319
            for (0..keys) |row| {
                core += weights[row] * v[kv_base + row * elements + element];
            }
            const index: u64 = head_base + element; // this element of `gate` and `out`
            out[index] = core * (1.0 / (1.0 + @exp(-gate[index]))); // vec.h:936, then :852
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no attention result of the fixtures below can produce: every value they hold is a small
/// integer or a product of one with a sigmoid, so a slot still carrying this pattern (a quiet NaN)
/// was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the model's own fill for a key the causal mask hides, the value the recorded mask
/// row holds for its hidden rows: `attn_mask_hidden` of `tests/golden/gen/dense_attn.c:97`.
const hidden: f32 = -std.math.inf(f32);

/// Test helper: the fixture every one-head case shares. Two elements per head, so the dot of
/// `q_pair` with `k_row` is 3 * 1 + 1 * 2 = 5, and at `scale` 0.25 the score is 1.25.
const width_two: u32 = 2; // the fixture's `head_elements`, in elements
const q_pair: [2]f32 = .{ 3, 1 }; // one query head
const k_row: [2]f32 = .{ 1, 2 }; // one key row of one KV head
const v_row: [2]f32 = .{ 4, -2 }; // the value row that key reads
const mask_read: [1]f32 = .{0}; // one key, and no mask on it
const gate_zero_pair: [2]f32 = @splat(0); // sigmoid(0) is 0.5 exactly

test "one key answers that key's value times the sigmoid of its gate" {
    const gate_pair: [2]f32 = .{ 0, -2 }; // the second element's gate is not 0
    var scores: [4]f32 = @splat(unwritten); // twice the scratch the call needs
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_pair[0..2],
        k_row[0..2],
        v_row[0..2],
        mask_read[0..1],
        scores[0..4],
        0.25,
        width_two,
    );
    // One visible key: its weight is exp(1.25 - 1.25) = 1 exactly, whatever the score was, and the
    // scratch holds the weight and not the score (1.25 would be 0x3FA0_0000).
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(scores[0])));
    // out is `v` times the gate's sigmoid, element by element: 4 * 0.5 and -2 times sigmoid(-2).
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    // The second element is -2 times sigmoid(-2), the bits this fixture measures.
    try expectEqual(@as(u32, 0xBE_74_20A9), @as(u32, @bitCast(out[1])));
    try expect(!std.math.isNan(out[1]) and out[1] != v_row[1]); // the gate moved it off `v`
    // The scratch past `mask.len` is the caller's, and the op wrote nothing there.
    for (1..4) |slot| try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(scores[slot])));
    for (out) |value| try expect(!std.math.isNan(value)); // every output slot was written
}

test "equal scores average the values of the key rows that head reads" {
    // Four key rows of one KV head, all the same key, so all four scores are 5 and the softmax row
    // is flat: the answer is the mean of the four value rows, times the gate's 0.5.
    const k_rows: [8]f32 = .{ 1, 2, 1, 2, 1, 2, 1, 2 }; // four identical rows
    const v_rows: [8]f32 = .{ 1, 0, 3, 0, 5, 0, 7, 0 }; // their values, first column 1 3 5 7
    const mask_four: [4]f32 = @splat(0); // four keys, none hidden
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..8],
        v_rows[0..8],
        mask_four[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    for (scores) |weight| { // every weight is 0.25
        try expectEqual(@as(u32, 0x3E80_0000), @as(u32, @bitCast(weight)));
    }
    // (1 + 3 + 5 + 7) over 4 is 4, and the gate's sigmoid is 0.5.
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // the second column is 0
}

test "the row maximum comes off every score before the exponential" {
    // The same four equal rows and the same values, at scores of 1e8 instead of 5: subtracting the
    // row maximum first leaves exp(0) = 1 for every row and the same mean of `v`, while taking the
    // exponential of the score itself gives +inf for each, an infinite sum and a zero answer.
    const q_big: [2]f32 = .{ 10000, 0 }; // 10000 * 10000 is 1e8, exact in f32
    const k_rows: [8]f32 = .{ 10000, 1, 10000, 1, 10000, 1, 10000, 1 };
    const v_rows: [8]f32 = .{ 1, 0, 3, 0, 5, 0, 7, 0 };
    const mask_four: [4]f32 = @splat(0);
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_big[0..2],
        gate_zero_pair[0..2],
        k_rows[0..8],
        v_rows[0..8],
        mask_four[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    for (scores) |weight| { // the weights are 0.25 again
        try expectEqual(@as(u32, 0x3E80_0000), @as(u32, @bitCast(weight)));
    }
    // The same mean as the flat case, at the same gate.
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    // What the subtraction is for, stated on the score itself: `exp` of it overflows f32.
    const raw: f32 = 1.0e8;
    try expect(std.math.isInf(@exp(raw)));
}

test "a key masked with minus infinity changes nothing" {
    // Four keys, the last two hidden behind -inf. Their key rows differ from the visible two and
    // their value rows are ten times larger, so a mask the op ignored would answer something
    // else: with all four rows visible the first output element is 4.2, not 1.
    const k_four: [8]f32 = .{ 1, 2, 1, 2, 2, 0, 3, 0 }; // rows 2 and 3 have larger dots
    const v_four: [8]f32 = .{ 1, 0, 3, 0, 100, 0, 200, 0 }; // and values that would move the mean
    const mask_half: [4]f32 = .{ 0, 0, hidden, hidden }; // the model's own fill for a hidden key
    // The same call with the two hidden rows left out of the operands: rows 0 and 1 only.
    const k_two: [4]f32 = .{ 1, 2, 1, 2 };
    const v_two: [4]f32 = .{ 1, 0, 3, 0 };
    const mask_two: [2]f32 = @splat(0);
    var scores: [4]f32 = @splat(unwritten);
    var wide: [2]f32 = @splat(unwritten);
    var short: [2]f32 = @splat(unwritten);
    try attention(
        wide[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_four[0..8],
        v_four[0..8],
        mask_half[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    try attention(
        short[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_two[0..4],
        v_two[0..4],
        mask_two[0..2],
        scores[0..2],
        1.0,
        width_two,
    );
    // The hidden rows contributed nothing: the two answers are the same bits.
    for (wide, short) |one, other| { // the two answers are the same bits
        try expectEqual(@as(u32, @bitCast(one)), @as(u32, @bitCast(other)));
    }
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(wide[0]))); // (1+3)/2 = 2, at gate 0.5
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(wide[1])));
    // The weights of the hidden rows are zero and the visible ones 0.5; and the hidden rows are not
    // empty operands, which is what makes that zero the mask's doing.
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(scores[0]))); // 0.5
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(scores[1])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[2])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[3])));
    try expect(k_four[4] != k_four[0] and v_four[4] != v_four[0]);
}

test "query head h reads KV head h divided by the heads per KV head" {
    // Four identical query heads of two elements, two KV heads of one row each: only the mapping
    // can tell the answers apart. `heads_per_kv` is 2 here and 12 in the recorded case, and a fold
    // that took the remainder instead of the quotient pairs head 0 with head 2 instead of head 1.
    const q_heads: [8]f32 = @splat(1); // every query head the same vector
    const k_heads: [4]f32 = .{ 1, 0, 0, 2 }; // KV head 0's row, then KV head 1's row
    const v_heads: [4]f32 = .{ 2, 0, 0, 4 }; // the value row each group reads
    const gate_heads: [8]f32 = @splat(0);
    var scores: [1]f32 = @splat(unwritten);
    var out: [8]f32 = @splat(unwritten);
    try attention(
        out[0..8],
        q_heads[0..8],
        gate_heads[0..8],
        k_heads[0..4],
        v_heads[0..4],
        mask_read[0..1],
        scores[0..1],
        1.0,
        width_two,
    );
    // Heads 0 and 1 read KV head 0 and answer 2 * 0.5, 0; heads 2 and 3 read KV head 1 and answer
    // 0, 4 * 0.5. Each head has one key, so its weight is 1 and the dot's value cannot hide a wrong
    // row: what reaches `out` is the value row of the KV head the mapping picked.
    const expected = [_]u32{
        0x3F80_0000, 0x0000_0000, 0x3F80_0000, 0x0000_0000, // heads 0 and 1
        0x0000_0000, 0x4000_0000, 0x0000_0000, 0x4000_0000, // heads 2 and 3
    };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // One visible key, and its weight is the whole of it.
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(scores[0])));
}

test "a zero head width, no keys, a short scratch and a hidden row are refused, and 1 answers" {
    // Two keys and two rows, the operands the boundary calls below are handed: one KV head whose
    // rows are 1, 0 and 0, 1, values 2, 0 and 0, 4, and a query of 1, 1 that dots both rows to 1.
    const k_rows: [4]f32 = .{ 1, 0, 0, 1 };
    const v_rows: [4]f32 = .{ 2, 0, 0, 4 };
    const mask_two: [2]f32 = @splat(0); // two keys, neither hidden
    const mask_hidden: [2]f32 = .{ hidden, hidden }; // two keys, both hidden
    const mask_part: [2]f32 = .{ 0, hidden }; // two keys, one of them hidden
    const no_keys: [0]f32 = .{}; // no key at all, for `mask`
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);

    // The head width is the first guard: every count below divides by it, and this call has an
    // empty `mask` as well, so a width checked after the key count would answer `NoCachedKeys`.
    try expectError(error.HeadElementsInvalid, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        0,
    ));
    // The key count comes next: an empty `mask` has no maximum either, so a mask scan that ran
    // first would answer `AllKeysMasked` for the same call.
    try expectError(error.NoCachedKeys, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        width_two,
    ));
    // The scratch bound: one slot short of the two keys this call declares. The scratch is not the
    // only short operand here -- `k_rows` holds two rows -- so the refusal is the scratch's.
    try expectError(error.ScratchTooSmall, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_two[0..2],
        scores[0..1],
        1.0,
        width_two,
    ));
    // The same short scratch with every key hidden: the scratch guard runs before the mask scan,
    // so it is `ScratchTooSmall` and not `AllKeysMasked` that answers.
    try expectError(error.ScratchTooSmall, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_hidden[0..2],
        scores[0..1],
        1.0,
        width_two,
    ));
    // A refusal writes nothing: after the four above, `out` still holds the pattern no result of
    // these fixtures can produce.
    for (out) |value| try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    // A scratch of the two slots the keys need is legal: the bound is one short, not one too many.
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_part[0..2],
        scores[0..2],
        1.0,
        width_two,
    );
    // One key visible: its weight is 1 and its value row is 2, 0, at the gate's 0.5.
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    // Every key hidden refuses instead of answering NaN: the softmax of that row has no maximum.
    try expectError(error.AllKeysMasked, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_hidden[0..2],
        scores[0..4],
        1.0,
        width_two,
    ));
    // The smallest legal shape, one element a head and one key: the dot is 2 * 3 = 6, the score at
    // `scale` 0.5 is 3, its weight is 1, and the answer is 7 * 0.5.
    const one_element: [1]f32 = .{2};
    const one_key: [1]f32 = .{3};
    const one_value: [1]f32 = .{7};
    const gate_zero_one: [1]f32 = .{0}; // sigmoid(0) is 0.5
    var one_scores: [1]f32 = @splat(unwritten);
    var one_out: [1]f32 = @splat(unwritten);
    try attention(
        one_out[0..1],
        one_element[0..1],
        gate_zero_one[0..1],
        one_key[0..1],
        one_value[0..1],
        mask_read[0..1],
        one_scores[0..1],
        0.5,
        1,
    );
    try expectEqual(@as(u32, 0x4060_0000), @as(u32, @bitCast(one_out[0]))); // 3.5
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(one_scores[0]))); // weight 1
    // The last legal call above wrote both slots of `out`: 1 is the visible row's value 2 at the
    // gate's 0.5, and the second element of that row is 0.
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    // An exhaustive switch: it compiles because the four names above are the whole of the op's
    // error set, which is what the refusals above and this call agree on.
    attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        width_two,
    ) catch |err| switch (err) {
        error.HeadElementsInvalid => {},
        error.NoCachedKeys => {},
        error.ScratchTooSmall => {},
        error.AllKeysMasked => {},
    };
}
```

## Appendix B: `src/ops.zig` (52 lines)

The whole file after the change; the base is 49 lines and the three added lines are the
`attention_module` import, the `pub const attention` re-export, and the
`_ = @import("ops/attention.zig");` inside the existing `test {}` block.

```zig
//! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
//! module's relative `@import` inside the directory of that module's root file, so a test rooted
//! in `tests/golden/` cannot name `src/ops/rms_norm.zig` as a path; it imports this root instead.
//! Only names are re-exported here: `main.zig` names this root in its test block, and the product
//! reaches an op by path from the file that calls it; nothing re-declares a type or a table.
//! It is
//! also the area root of `src/ops/`: the block at the end names every file of the area, so a
//! file no other file imports still reaches the build and its tests run. The area sits above
//! `quant`
//! and below `model`, the order `fitness/analyzer/src/layers.zig` lists: an op knows the slices
//! its caller hands it and nothing of the model that calls it, so a value the model reads out of
//! the GGUF metadata arrives as an argument.

const gguf_model = @import("gguf/model_files.zig"); // the tensor pair an op is handed
// The size table prices the rows an op reads.
const tensor_type_module = @import("gguf/tensor_type.zig");

pub const Tensor = gguf_model.Tensor;
pub const TensorType = tensor_type_module.TensorType;
pub const row_bytes = tensor_type_module.row_bytes;
pub const from_u32 = tensor_type_module.from_u32;

const rms_norm_module = @import("ops/rms_norm.zig");
const swiglu_module = @import("ops/swiglu.zig");
const matvec_module = @import("ops/matvec.zig");
const rope_module = @import("ops/rope.zig");
const router_module = @import("ops/router.zig");
const conv1d_module = @import("ops/conv1d.zig");
const delta_net_module = @import("ops/delta_net.zig");
const attention_module = @import("ops/attention.zig");

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

pub const matvec = matvec_module.matvec;
pub const mrope = rope_module.mrope;
pub const MropeParameters = rope_module.Parameters;
pub const route = router_module.route;
pub const conv1d = conv1d_module.conv1d;
pub const recurrent_step = delta_net_module.recurrent_step;
pub const attention = attention_module.attention; // one query token, gated

test {
    _ = @import("ops/rms_norm.zig");
    _ = @import("ops/swiglu.zig");
    _ = @import("ops/matvec.zig");
    _ = @import("ops/rope.zig");
    _ = @import("ops/router.zig");
    _ = @import("ops/conv1d.zig");
    _ = @import("ops/delta_net.zig");
    _ = @import("ops/attention.zig");
}
```

## Appendix C: the `build.zig` hunk (5 lines)

Lines 86-90 of the changed `build.zig`, the tail of the `golden_modules` table. They replace the
same five lines of the base file (86-90, 106 lines before and after), and only line 88 differs:
`.takes_ops = false` becomes `.takes_ops = true`. `git diff -U2 build.zig` prints exactly this
change, one `+` and one `-`.

```zig
        .{ .root = "tests/golden/conv1d_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },
    };
    for (golden_modules) |module| {
```

## Appendix D: `tests/golden/dense_attn_test.zig` (1029 lines)

The whole file as the scratch tree holds it. The base is 778 lines; this is not an append but a
replace whose added text is the three `padded_*` constants and their comment (127-129), one
comptime assert (196), and the `@import("ops").attention` plus two helpers and three tests
(755-995). No base line of the file is reworded or removed: `git diff --numstat` for it is
`251 0`. It compiles in the module `build.zig` builds for it with the ops module imported, and
the three new tests print the measured report lines quoted in §6 step 5.

```zig
//! The gated dense attention of `tests/golden/ops/dense_attn.bin`, the fifth case kind of the
//! second op framing: one query token of one dense layer of the qwen4exp model. Three cases, each
//! holding `Q` (24 heads x 256 elements after norm and rope), the output gate of the same shape,
//! `K` and `V` (2 KV heads x 256 elements x 7 recorded key rows), the four counts and the mask row
//! of that query token, and what the op writes: the gated attention core, one 256-value vector per
//! query head. The bytes come from `tests/golden/gen/dense_attn.c`, which builds the plain ggml
//! graph `llm_graph_context::build_attn_mha` takes when flash attention is off - `ggml_permute`,
//! `ggml_mul_mat(k, q)`, `ggml_soft_max_ext`, `ggml_mul_mat(v, kq)` - and gates the result with
//! `ggml_sigmoid` and `ggml_mul` as `qwen4exp.cpp:849-852` does, on one thread at the SSE2
//! baseline.
//!
//! Three things are checked here and nowhere else: the head mapping (query head `h` reads KV head
//! `h / 12`, which is what `ggml_mul_mat(k, q)` broadcasts and nothing in the file states), the
//! gate (applied element by element to the attention core, not to one of its operands), and the
//! whole op re-derived in f32 from the operands the file holds and compared per element against a
//! named ulp bound. The third case hides three of its seven keys behind `-inf`, and the first reads
//! one key of the seven it records, so an implementation that ignored the mask or the row count
//! could not pass both.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const sample = @import("sample.zig");
const attention = @import("ops").attention; // `build.zig` points this at `src/ops.zig`

const attn_bin: []const u8 = @embedFile("ops/dense_attn.bin");
const ops_readme: []const u8 = @embedFile("ops/README.md");

/// The case kind this file is named for, the fifth of the second framing. Units: none. It is
/// `sample.op_id_dense_attn`, and the comptime block below pins this alias and the file's own first
/// header field each to `4`, so neither can move without the build failing.
const attn_op_id: u32 = sample.op_id_dense_attn;
/// Query heads the file records, `qwen4exp.attention.head_count`. Units: heads.
const head_count: usize = 24;
/// KV heads the file records, `qwen4exp.attention.head_count_kv`. Units: heads.
const kv_head_count: usize = 2;
/// Elements of one head, both `qwen4exp.attention.key_length` and `value_length`. Units: elements.
const head_elements: usize = 256;
/// Query heads per KV head, the group size the graph's broadcast gives. Units: heads.
const ratio: usize = head_count / kv_head_count; // 12
/// Key rows the file records, the longest case's context. Units: rows.
const rows: usize = 7;
/// Count scalars of the aux section: head count, KV head count, `n_kv`, `query_pos`. Units: values.
const scalar_count: usize = 4;
/// Values of the aux section: the four counts and one mask value per recorded key row. Units:
/// values.
const aux_values: usize = scalar_count + rows; // 11
/// Values of `Q`: one head per query head. Units: values.
const q_values: usize = head_count * head_elements; // 6 144
/// Values of the output gate, the same shape as `Q`. Units: values.
const gate_values: usize = head_count * head_elements; // 6 144
/// Values of `K`, and the same of `V`: one head per KV head per recorded row. Units: values.
const kv_values: usize = kv_head_count * rows * head_elements; // 3 584
/// Values of the input section: Q, the gate, K and V. Units: values.
const element_count: usize = q_values + gate_values + 2 * kv_values; // 19 456
/// Values of the output section: the gated core, one vector per query head. Units: values.
const output_values: usize = head_count * head_elements; // 6 144
/// Cases the file holds, exactly at `sample.op_case_count_max`: the widest walk the framing allows.
const case_count: usize = 3;
/// Bytes of one case: the header and the three sections. Units: bytes.
const case_bytes: usize = 16 + (element_count + aux_values + output_values) * 4; // 102 460
/// Input element offset of `Q`. Units: elements.
const q_at: usize = 0;
/// Input element offset of the output gate. Units: elements.
const gate_at: usize = q_values; // 6 144
/// Input element offset of `K`. Units: elements.
const k_at: usize = q_values + gate_values; // 12 288
/// Input element offset of `V`. Units: elements.
const v_at: usize = k_at + kv_values; // 15 872
/// Aux offset of `n_kv`, the rows a case reads. Units: values.
const n_kv_at: usize = 2;
/// Aux offset of `query_pos`. Units: values.
const query_pos_at: usize = 3;
/// Aux offset of the first mask value. Units: values.
const mask_at: usize = scalar_count; // 4
/// The `kq_scale` of `qwen4exp.cpp:838`, `1.0f / sqrtf(256)`. Units: none. Exact in f32: 256 is a
/// power of two and its square root is 16.
const kq_scale: f32 = 0.0625;
/// Widest f32 difference the re-derived case may have from the recorded one. Units: ulps. It is the
/// worst the three cases measure, reached by case 2 at element 3 179 of its output, where the drawn
/// `Q` and `K` cancel inside a 256-term dot and a masked row leaves weights far below 1, so the
/// difference lands in the low bits of a small value; case 1's own worst is 3 760 ulps at element
/// 4 814 and case 0's is 3 ulps at element 240, where the one visible key leaves a softmax weight
/// of exactly 1.0 and only the dot order and the gate's exponential differ. The recompute test
/// prints each case's own worst and index, and the asserts after those lines pin this constant to
/// the largest of the three and each index to where it was measured.
const dense_attn_ulp_max: u32 = 3_985;
/// Widest f32 difference the gate step alone may add. Units: ulps. The core is re-derived first and
/// the `qwen4exp.cpp:849-852` sigmoid-and-multiply applied on top, so this is the worst the gate
/// test measures over case 1's 6 144 elements, at element 4 814; the gate test pins it to what it
/// measures, which is the same element the whole-case bound names for that case.
const dense_attn_gate_ulp_max: u32 = 3_760;
/// Worst distance from the recorded bytes of case 1 when every query head is re-derived from the
/// *other* KV head, as this file measures it; the head test keeps the two equal.
/// Units: ulps. It is far outside `dense_attn_ulp_max`, which the comptime block checks, so a bound
/// grown wide enough to swallow a wrong mapping is a build error and not a passing test.
const mirrored_worst_ulp: u32 = 2_179_754_182;
/// Element of case 1's output section where that mirrored re-derivation's worst sits; the head test
/// keeps it equal. Units: elements.
const mirrored_worst_index: usize = 4_416;
/// Worst distance from the recorded bytes of case 1 when every value is gated by the sigmoid of the
/// gate of the next element of the same head, as this file measures it; the gate test keeps the two
/// equal. Units: ulps.
const shifted_gate_worst_ulp: u32 = 97_125_661;
/// Element of case 1's output section where that shifted-gate worst sits; the gate test keeps it
/// equal. Units: elements.
const shifted_gate_worst_index: usize = 1_921;
/// Each case's own worst difference, and the element of its output section where that worst is
/// measured, in file order, as this file measures them. Units: ulps and elements. The recompute
/// test keeps both equal to what it measures, so a case that drifted from its own worst is caught
/// even when the maximum of the three stands still.
const case_worst_ulp = [_]u32{ 3, 3_760, 3_985 };
const case_worst_index = [_]usize{ 240, 4_814, 3_179 };
/// Output values each case reproduces bit for bit, and the count the recompute test prints
/// for it, in file order, as this file measures them. Units: values. The recompute test keeps
/// each equal to what it measures, so a golden byte that moves one value while leaving every
/// recorded worst ulp where it is fails a test and not only the printed line.
const case_exact_values = [_]u32{ 5_910, 3_653, 4_115 };
/// Output values of case 0 that move when a reader hands the op all seven recorded rows instead of
/// the one row the case declares, and the worst distance that answer has from the recorded output
/// section and the element it sits at, as this file measures them. The padding test keeps all three
/// equal to what it measures. Units: values, ulps and elements. The zeros of the padding rows enter
/// the row maximum and the sum of the exponentials, which is why 5 631 of the 6 144 values move.
const padded_differing_values: u32 = 5_631;
const padded_worst_ulp: u32 = 2_179_618_277;
const padded_worst_index: usize = 2_430;
/// The worst difference the generator's own plain-f32 reference reports against ggml, as the
/// generated README records it. Units: ulps. The README test below makes the document keep naming
/// this number, which is how a regenerated file that moved the arithmetic is caught here rather
/// than in a review of the prose.
const readme_worst_ulp: u32 = 3984;

/// One case of the file, measured from the generated bytes.
const Case = struct {
    first_byte: usize,
    last_byte: usize,
    n_kv: usize,
    query_pos: usize,
    hidden_rows: usize,
};

/// The three cases in file order: one key at position 0, seven keys at position 6, and seven keys
/// at position 3 with the last three hidden behind `-inf`.
const cases = [_]Case{
    .{ .first_byte = 0, .last_byte = 102_460, .n_kv = 1, .query_pos = 0, .hidden_rows = 0 },
    .{ .first_byte = 102_460, .last_byte = 204_920, .n_kv = 7, .query_pos = 6, .hidden_rows = 0 },
    .{ .first_byte = 204_920, .last_byte = 307_380, .n_kv = 7, .query_pos = 3, .hidden_rows = 3 },
};

comptime {
    // The fixture, not the reader: a file that is not the one this table describes would make every
    // range and offset below agree with the wrong bytes.
    assert(attn_bin.len == 307_380);
    assert(attn_op_id == 4); // the fifth kind, the number its own header field holds
    assert(std.mem.readInt(u32, attn_bin[0..4], .little) == 4); // the fifth kind, by its own header
    assert(cases.len == case_count);
    assert(cases.len == sample.op_case_count_max); // the widest walk the framing allows
    assert(cases[0].first_byte == 0);
    assert(cases[1].first_byte == cases[0].last_byte);
    assert(cases[2].first_byte == cases[1].last_byte);
    assert(cases[2].last_byte == attn_bin.len); // the three cases cover the file exactly
    assert(case_bytes * cases.len == attn_bin.len);
    assert(ratio == 12);
    assert(head_count == ratio * kv_head_count); // the broadcast is exact, with no remainder head
    // The byte map: each width and offset is the number the generated README records for that
    // operand, and each range ends where the next one begins.
    assert(q_values == 6_144); // Q at input element 0: 24 heads of 256 elements
    assert(gate_at == 6_144); // the output gate, the README's next offset
    assert(k_at == 12_288); // and K after it
    assert(v_at == 15_872); // and V after KV head 0's seven rows
    assert(kv_values == 3_584); // the gap those two offsets leave: 2 KV heads x 7 rows x 256
    assert(element_count == v_at + kv_values);
    assert(aux_values > scalar_count); // the mask row starts after the four counts
    assert(mask_at + rows == aux_values); // and runs to the end of the aux section
    assert(output_values == q_values); // one output vector per query head, and no more
    // One case prices out to the recorded byte range, and the three counts sit inside the limits
    // the walk enforces - the element count and the aux count by a wide margin, and the case count
    // exactly at its bound, which is what makes a fourth case a refusal and not a read.
    assert(case_bytes == 102_460);
    assert(element_count + 1 < sample.op_element_count_max); // one wider is still a legal header
    assert(aux_values + 1 < sample.op_aux_count_max);
    assert(output_values + 1 < sample.op_output_count_max);
    // The refusals below name each limit as a literal one above it, so a limit that moved is a
    // compile error here and not a header that quietly agrees with the moved guard.
    assert(99_585 == sample.op_element_count_max + 1);
    assert(513 == sample.op_aux_count_max + 1);
    assert(99_073 == sample.op_output_count_max + 1);
    // The widths the model's metadata gives, and the shapes the README records.
    assert(aux_values == 11); // four counts and one mask value per recorded row
    assert(output_values == 6_144); // the gated core, one vector per query head
    assert(mirrored_worst_ulp > dense_attn_ulp_max); // a wrong mapping stays outside the bound
    assert(shifted_gate_worst_ulp > dense_attn_gate_ulp_max); // and a shifted gate stays outside it
    assert(padded_worst_ulp > dense_attn_ulp_max); // and reading the padding stays outside it
    assert(readme_worst_ulp > 0); // the number the generated document names is a measurement
}

/// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
fn at(section: []const u8, index: usize) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
}

/// Test helper: the `index`th f32 of the `case_index`th case's input section.
fn input_at(case_index: usize, index: usize) f32 {
    assert(index < element_count); // the input section, not the aux section next to it
    return at(attn_bin[cases[case_index].first_byte + 16 ..], index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's aux section, the four counts first.
fn aux_at(case_index: usize, index: usize) f32 {
    assert(index < aux_values); // the aux section, not the output section next to it
    return at(attn_bin[cases[case_index].first_byte + 16 + element_count * 4 ..], index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's output section.
fn output_at(case_index: usize, index: usize) f32 {
    assert(index < output_values); // the output section, the last of the case
    const first = cases[case_index].first_byte + 16 + (element_count + aux_values) * 4;
    return at(attn_bin[first..], index);
}

/// Test helper: the `count` f32 values of the `case_index`th case's input section from `start`, as
/// the bytes the file holds. One call names one whole operand of the byte map.
fn input_part(case_index: usize, start: usize, count: usize) []const u8 {
    assert(start + count <= element_count); // inside the input section, not past its end
    const first = cases[case_index].first_byte + 16 + start * 4;
    return attn_bin[first .. first + count * 4];
}

/// Test helper: the aux section of the `case_index`th case, as the bytes the file holds.
fn aux_section(case_index: usize) []const u8 {
    const first = cases[case_index].first_byte + 16 + element_count * 4;
    assert(first + aux_values * 4 <= attn_bin.len); // the section lies inside the file
    return attn_bin[first .. first + aux_values * 4];
}

/// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
fn output_section(case_index: usize) []const u8 {
    const first = cases[case_index].first_byte + 16 + (element_count + aux_values) * 4;
    assert(first + output_values * 4 <= attn_bin.len); // the section lies inside the file
    return attn_bin[first .. first + output_values * 4];
}

/// Test helper: the `n_kv` a case declares, read from its own aux section. Units: rows.
fn case_n_kv(case_index: usize) usize {
    const declared: f32 = aux_at(case_index, n_kv_at);
    assert(declared >= 1 and declared <= @as(f32, @floatFromInt(rows))); // a case reads whole rows
    const n: usize = @intFromFloat(declared);
    assert(@as(f32, @floatFromInt(n)) == declared); // the count is held exactly
    return n;
}

/// Test helper: the order of an f32 among the f32 values, so that a distance in ulps is a
/// subtraction. Negatives mirror around zero, which is why the sign has to be folded first.
fn ulp_order(bits: u32) i32 {
    const signed: i32 = @bitCast(bits);
    if (signed >= 0) return signed;
    return std.math.minInt(i32) - signed;
}

/// Test helper: how far apart two f32 values are, in ulps.
fn ulp_difference(made: f32, golden: f32) u32 {
    assert(std.math.isFinite(made) and std.math.isFinite(golden)); // a NaN has no ulp distance
    const made_order = ulp_order(@bitCast(made));
    const golden_order = ulp_order(@bitCast(golden));
    const apart: i64 = @as(i64, made_order) - @as(i64, golden_order);
    assert(apart <= 2 * @as(i64, std.math.maxInt(i32))); // two orders cannot overflow i64
    if (apart < 0) return @intCast(-apart);
    return @intCast(apart);
}

/// A section compared element by element: how many values are bit-identical, how many differ, how
/// far apart the worst is and where. The index is what makes a bound meaningful: a worst of 4 000
/// ulps at one value of a 6 144-value section is a cancellation, and the same worst at 6 000 of
/// them is an implementation that computes a different op.
const Report = struct {
    exact_values: u32,
    differing_values: u32,
    worst_ulp: u32,
    worst_index: usize,
};

/// Test helper: compare `made` against the f32 values held by `golden`, element by element.
fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
    assert(made.len * 4 == golden.len);
    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
    var report: Report = .{
        .exact_values = 0,
        .differing_values = 0,
        .worst_ulp = 0,
        .worst_index = 0,
    };
    for (made, 0..) |value, index| {
        const apart = ulp_difference(value, at(golden, index));
        if (apart == 0) {
            report.exact_values += 1;
        } else {
            report.differing_values += 1;
        }
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
        assert(report.worst_index < made.len); // the report names an element of the section
    }
    assert(report.exact_values + report.differing_values == made.len); // every value was counted
    return report;
}

/// Test helper: the attention core of one query head of one case, before the gate, and the softmax
/// weights that produced it, re-derived in plain f32 from the operands the file holds. `kv_of` says
/// which recorded KV head the query head reads, which is the mapping under test; the arithmetic
/// follows the kernel: the in-order dot, then `* kq_scale`, then `+ slope * mask` with `slope` 1.0
/// (`ggml/src/ggml-cpu/ops.cpp:5647, :5655`), then the row maximum, the exponentials of the
/// differences, a `double` sum of the f32 exponentials, and the reciprocal folded into the weights
/// at the one `float` conversion of `:5682-5683`. `core` holds the 256 values and `weights` the
/// `rows` weights, those past the case's `n_kv` left at zero.
fn rederive_head(
    case_index: usize,
    head: usize,
    kv_of: usize,
    core: []f32,
    weights: []f32,
) void {
    assert(core.len == head_elements);
    assert(weights.len == rows);
    assert(head < head_count);
    assert(kv_of < kv_head_count);
    const n_kv = case_n_kv(case_index);
    const q_start = q_at + head * head_elements;
    const k_start = k_at + kv_of * rows * head_elements;
    const v_start = v_at + kv_of * rows * head_elements;
    var score: [rows]f32 = undefined;
    for (0..n_kv) |row| {
        var total: f32 = 0;
        for (0..head_elements) |element| {
            total += input_at(case_index, q_start + element) *
                input_at(case_index, k_start + row * head_elements + element);
        }
        score[row] = total * kq_scale + aux_at(case_index, mask_at + row);
    }
    for (n_kv..rows) |row| score[row] = std.math.inf(f32); // an impossible score for a row the
    // case never reads, so a maximum scan that reached one would fail the finite assert below
    var largest: f32 = -std.math.inf(f32);
    for (0..n_kv) |row| largest = @max(largest, score[row]);
    assert(std.math.isFinite(largest)); // a row with a visible key has a finite maximum
    var sum: f64 = 0;
    for (0..rows) |row| weights[row] = 0;
    for (0..n_kv) |row| {
        weights[row] = @exp(score[row] - largest);
        sum += @as(f64, weights[row]);
    }
    assert(sum > 0.0); // the row whose score is the maximum contributes 1.0, so the sum is never 0
    const reciprocal: f32 = @floatCast(1.0 / sum); // the one conversion of ops.cpp:5682-5683
    for (0..n_kv) |row| weights[row] *= reciprocal;
    for (0..head_elements) |element| {
        var total: f32 = 0;
        for (0..n_kv) |row| {
            total += weights[row] * input_at(case_index, v_start + row * head_elements + element);
        }
        core[element] = total;
    }
}

/// Test helper: the KV head of a query head, the mapping the graph is claimed to build.
fn kv_of_head(head: usize) usize {
    assert(head < head_count);
    return head / ratio;
}

/// Test helper: the KV head mirrored across the group boundary, the wrong mapping the head test
/// re-derives with. Units: heads.
fn mirrored_head(head: usize) usize {
    assert(head < head_count);
    return kv_head_count - 1 - kv_of_head(head);
}

/// Test helper: the whole op of one case, gated, re-derived in f32. `made` is written in the file's
/// own element order, head `h` at `h * 256`. The gate step is `qwen4exp.cpp:849-852`:
/// `out = core * (1 / (1 + expf(-gate)))`.
fn rederive_case(case_index: usize, kv_of: fn (usize) usize, made: []f32) void {
    assert(made.len == output_values);
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for (0..head_count) |head| {
        rederive_head(case_index, head, kv_of(head), &core, &weights);
        for (0..head_elements) |element| {
            const index = head * head_elements + element;
            const gate = input_at(case_index, gate_at + index);
            made[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
        }
    }
}

test "the dense attention file is three cases of the second framing's fifth kind" {
    var walk = try sample.OpCases.init(attn_bin, attn_op_id);
    var seen: usize = 0;
    while (try walk.next()) |got| : (seen += 1) {
        try expectEqual(attn_op_id, got.op_id);
        try expectEqual(@as(u32, @intCast(element_count)), got.element_count);
        try expectEqual(@as(u32, @intCast(aux_values)), got.aux_count);
        try expectEqual(@as(u32, @intCast(output_values)), got.output_count);
        // The three sections tile the case, and the case tiles its slot in the file.
        try expectEqual(@as(u64, element_count) * 4, got.input_bytes);
        try expectEqual(@as(u64, aux_values) * 4, got.aux_bytes);
        try expectEqual(@as(u64, output_values) * 4, got.output_bytes);
        const sections = got.input_bytes + got.aux_bytes + got.output_bytes;
        try expectEqual(@as(u64, case_bytes - 16), sections);
        try expectEqualSlices(u8, input_part(seen, 0, element_count), got.input);
        try expectEqualSlices(u8, aux_section(seen), got.aux);
        const declared: f32 = @bitCast(
            std.mem.readInt(u32, got.aux[n_kv_at * 4 ..][0..4], .little),
        );
        try expectEqual(@as(f32, @floatFromInt(cases[seen].n_kv)), declared);
        try expectEqualSlices(u8, output_section(seen), got.output);
    }
    try expectEqual(case_count, seen);
    try expectEqual(@as(usize, 0), walk.rest.len); // the three cases cover the file exactly
}

/// Test helper: one case header of this framing. The counts are the file's own unless the caller
/// changes one, so each refusal below names the one count that moved.
fn case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8 {
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], op_id, .little);
    std.mem.writeInt(u32, head[4..8], elements, .little);
    std.mem.writeInt(u32, head[8..12], aux, .little);
    std.mem.writeInt(u32, head[12..16], outputs, .little);
    return head;
}

test "a header that is not this kind, that is empty, or that is past a limit is refused" {
    // The id comes first: a sixth kind of case is corrupt before any count of it is measured, and
    // the file itself is refused under the id it does not declare.
    const foreign = case_header(attn_op_id + 1, element_count, aux_values, output_values);
    try expectError(error.UnknownOp, sample.read_op_case(&foreign, attn_op_id));
    var other = try sample.OpCases.init(attn_bin, attn_op_id + 1);
    try expectError(error.UnknownOp, other.next());
    // An empty section is refused before the counts are priced: this header is empty *and* past the
    // element limit, and answers for being empty.
    const empty = case_header(attn_op_id, 0, 513, output_values);
    try expectError(error.EmptyOpCase, sample.read_op_case(&empty, attn_op_id));
    const no_aux = case_header(attn_op_id, element_count, 0, output_values);
    try expectError(error.EmptyOpCase, sample.read_op_case(&no_aux, attn_op_id));
    const no_output = case_header(attn_op_id, element_count, aux_values, 0);
    try expectError(error.EmptyOpCase, sample.read_op_case(&no_output, attn_op_id));
    // One above each limit, with the other two counts the file's own, so the bound itself is the
    // only thing that moved.
    const too_wide = case_header(attn_op_id, 99_585, aux_values, output_values);
    try expectError(error.TooManyOpElements, sample.read_op_case(&too_wide, attn_op_id));
    const too_many_aux = case_header(attn_op_id, element_count, 513, output_values);
    try expectError(error.TooManyOpAuxValues, sample.read_op_case(&too_many_aux, attn_op_id));
    const too_many_out = case_header(attn_op_id, element_count, aux_values, 99_073);
    try expectError(error.TooManyOpOutputValues, sample.read_op_case(&too_many_out, attn_op_id));
    // A header one element and one value wider than the file's own is still inside every limit, so
    // what refuses it is the buffer, not a count: 16 bytes hold no sections at all.
    const legal = case_header(attn_op_id, element_count + 1, aux_values + 1, output_values + 1);
    try expectError(error.TruncatedOpCase, sample.read_op_case(&legal, attn_op_id));
    // A file cut inside its last case is a short read, never a short case: the walk hands out the
    // two whole cases and refuses the third for want of its last byte.
    var cut = try sample.OpCases.init(attn_bin[0 .. attn_bin.len - 1], attn_op_id);
    for (0..2) |_| _ = try cut.next();
    try expectError(error.TruncatedOpCase, cut.next());
    try expectEqual(@as(usize, 2), cut.walked);
    // Three cases plus a fourth whole one: the walk hands out three and refuses the fourth by its
    // own count limit, before reading that header. Junk after the third reaches the same refusal.
    var four: [case_bytes * 4]u8 = undefined;
    @memcpy(four[0..attn_bin.len], attn_bin);
    @memcpy(four[attn_bin.len..][0..case_bytes], attn_bin[0..case_bytes]);
    var walk = try sample.OpCases.init(&four, attn_op_id);
    for (0..case_count) |_| _ = try walk.next();
    try expectError(error.OpCaseCountTooLarge, walk.next());
    try expectEqual(sample.op_case_count_max, walk.walked);
    var junk: [attn_bin.len + 1]u8 = undefined;
    @memcpy(junk[0..attn_bin.len], attn_bin);
    junk[attn_bin.len] = 0;
    var tail = try sample.OpCases.init(&junk, attn_op_id);
    for (0..case_count) |_| _ = try tail.next();
    try expectError(error.OpCaseCountTooLarge, tail.next());
    var foreign_walk = try sample.OpCases.init(&junk, attn_op_id + 1);
    try expectError(error.UnknownOp, foreign_walk.next());
}

test "the byte map puts Q, the gate, K and V at the offsets the README records" {
    try expectEqual(@as(usize, 0), q_at);
    try expectEqual(@as(usize, 6144), gate_at);
    try expectEqual(@as(usize, 12288), k_at);
    try expectEqual(@as(usize, 15872), v_at);
    try expectEqual(@as(usize, 19456), element_count);
    try expectEqual(@as(usize, 11), aux_values);
    try expectEqual(@as(usize, 6144), output_values);
    // Q of head 23 ends where the gate begins, the gate ends where K begins, and V of KV head 1 row
    // 6 ends where the input section does, so no offset below is off by a head or a row.
    try expectEqual(
        input_part(1, q_at, q_values).ptr + q_values * 4,
        input_part(1, gate_at, gate_values).ptr,
    );
    try expectEqual(
        input_part(1, gate_at, gate_values).ptr + gate_values * 4,
        input_part(1, k_at, kv_values).ptr,
    );
    try expectEqual(
        input_part(1, k_at, kv_values).ptr + kv_values * 4,
        input_part(1, v_at, kv_values).ptr,
    );
    try expectEqual(
        input_part(1, v_at, kv_values).ptr + kv_values * 4,
        input_part(1, 0, element_count).ptr + element_count * 4,
    );
    // One row of K is 256 values, and the file holds a KV head's rows contiguously: KV head 1
    // begins `rows` rows after KV head 0, which is the kv-head-major order the README records.
    try expectEqual(
        input_part(1, k_at + 1 * rows * head_elements, head_elements).ptr,
        input_part(1, k_at, head_elements).ptr + rows * head_elements * 4,
    );
    try expectEqual(@as(usize, 1024), input_part(1, k_at, head_elements).len);
    // The aux section sits between the input and output sections of every case, and the mask row
    // starts where the four counts end.
    try expectEqual(
        aux_section(1).ptr + aux_values * 4,
        output_section(1).ptr,
    );
}

test "each case declares the heads, the rows and the position it is run at" {
    for (cases, 0..) |record, index| {
        try expectEqual(@as(f32, @floatFromInt(head_count)), aux_at(index, 0));
        try expectEqual(@as(f32, @floatFromInt(kv_head_count)), aux_at(index, 1));
        try expectEqual(@as(f32, @floatFromInt(record.n_kv)), aux_at(index, n_kv_at));
        try expectEqual(@as(f32, @floatFromInt(record.query_pos)), aux_at(index, query_pos_at));
        try expectEqual(record.n_kv, case_n_kv(index));
        // The mask of a case is one value per recorded row, whatever the case reads, and this file
        // hides rows rather than offsetting them: a visible row's mask value is exactly 0.
        var hidden: usize = 0;
        for (0..rows) |row| {
            const mask = aux_at(index, mask_at + row);
            if (mask == 0) continue;
            try expect(std.math.isInf(mask) and mask < 0);
            hidden += 1;
        }
        try expectEqual(record.hidden_rows, hidden);
        // Every recorded operand is finite, and so is everything the op wrote.
        for (0..kv_values) |element| {
            try expect(std.math.isFinite(input_at(index, k_at + element)));
            try expect(std.math.isFinite(input_at(index, v_at + element)));
        }
        for (0..output_values) |element| try expect(std.math.isFinite(output_at(index, element)));
    }
}

test "the padding rows of the one-key case are zeros and the case names its own n_kv" {
    // Case 0 records seven rows and reads one, declaring that count itself. Rows 1..6 of both KV
    // heads are zeros, and row 0 of both is not, so the zeros are padding and not the operand.
    try expectEqual(@as(usize, 1), cases[0].n_kv);
    try expectEqual(@as(f32, 1), aux_at(0, n_kv_at));
    for (0..kv_head_count) |kv| {
        for (1..rows) |row| {
            const k_row = k_at + (kv * rows + row) * head_elements;
            const v_row = v_at + (kv * rows + row) * head_elements;
            for (0..head_elements) |element| {
                try expectEqual(@as(f32, 0), input_at(0, k_row + element));
                try expectEqual(@as(f32, 0), input_at(0, v_row + element));
            }
        }
        try expect(input_at(0, k_at + kv * rows * head_elements) != 0);
        try expect(input_at(0, v_at + kv * rows * head_elements) != 0);
    }
    // The seven-row cases draw every recorded row: the zeros belong to the one-key case alone, so a
    // reader cannot take the padding of one case for the shape of all three.
    for (1..case_count) |index| {
        for (0..kv_head_count) |kv| {
            for (1..rows) |row| {
                try expect(input_at(index, k_at + (kv * rows + row) * head_elements) != 0);
            }
        }
    }
    try expectEqual(@as(usize, 7), case_n_kv(1));
    try expectEqual(@as(usize, 7), case_n_kv(2));
}

test "a mask of minus infinity removes its rows from the weights" {
    // Case 2 hides rows 4..6 of its seven. Recomputed, those weights are zero and the visible rows
    // keep a positive weight, and the visible weights are a softmax row that sums to 1.
    try expectEqual(@as(usize, 3), cases[2].hidden_rows);
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for ([_]usize{ 0, 7, 11, 12, 23 }) |head| {
        rederive_head(2, head, kv_of_head(head), &core, &weights);
        var sum: f32 = 0;
        for (0..4) |row| {
            try expect(weights[row] > 0); // a row under no mask keeps its weight
            sum += weights[row];
        }
        for (4..rows) |row| try expectEqual(@as(f32, 0), weights[row]);
        try expect(@abs(sum - 1) < 1e-6); // the reciprocal is of this row's sum, not another's
    }
    // The hidden rows hold drawn values, so a weight of zero is the mask's doing and not an empty
    // operand: each of rows 4..6 of both KV heads has a non-zero element.
    for (0..kv_head_count) |kv| for (4..rows) |row| {
        var drawn = false;
        for (0..head_elements) |element| {
            if (input_at(2, v_at + (kv * rows + row) * head_elements + element) != 0) drawn = true;
            if (input_at(2, k_at + (kv * rows + row) * head_elements + element) != 0) drawn = true;
        }
        try expect(drawn);
    };
    // The one-key case has one visible row, and so one weight of exactly 1.0: its softmax is exact.
    rederive_head(0, 0, kv_of_head(0), &core, &weights);
    try expectEqual(@as(f32, 1), weights[0]);
    for (1..rows) |row| try expectEqual(@as(f32, 0), weights[row]);
}

test "query head h reads kv head h/12, for every element of that head's output" {
    // The mapping the graph is claimed to build, checked against the recorded output of case 1, the
    // case that reads all seven rows of both KV heads: the declared group (`h / 12`) reproduces the
    // case, and the mirrored group reproduces almost nothing of it.
    var made: [output_values]f32 = undefined;
    var wrong: [output_values]f32 = undefined;
    rederive_case(1, kv_of_head, &made);
    const declared = worst_ulp_difference(&made, output_section(1));
    try expect(declared.worst_ulp <= dense_attn_ulp_max);
    rederive_case(1, mirrored_head, &wrong);
    const mirrored = worst_ulp_difference(&wrong, output_section(1));
    try expect(mirrored.differing_values > 6000); // the heads that read the other KV head move
    try expectEqual(mirrored_worst_ulp, mirrored.worst_ulp); // pinned to this run's measurement
    try expectEqual(mirrored_worst_index, mirrored.worst_index); // and where that worst sits
    // The group boundary sits between heads 11 and 12, and each group is the whole 12 heads.
    try expectEqual(@as(usize, 0), kv_of_head(0));
    try expectEqual(@as(usize, 0), kv_of_head(11));
    try expectEqual(@as(usize, 1), kv_of_head(12));
    try expectEqual(@as(usize, 1), kv_of_head(23));
    // Head by head, every one of the 256 values of a head comes from that head's own KV head: an
    // output vector built half from one group and half from the other would fail here and pass the
    // whole-case loop above.
    var head_core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for (0..head_count) |head| {
        rederive_head(1, head, kv_of_head(head), &head_core, &weights);
        var inside: u32 = 0;
        for (0..head_elements) |element| {
            const index = head * head_elements + element;
            const gate = input_at(1, gate_at + index);
            const value = head_core[element] * (1.0 / (1.0 + @exp(-gate)));
            if (ulp_difference(value, output_at(1, index)) <= dense_attn_ulp_max) inside += 1;
        }
        try expectEqual(@as(u32, @intCast(head_elements)), inside);
    }
}

test "the gate is applied elementwise as sigmoid of the gate value" {
    // `qwen4exp.cpp:849-852`: the attention core times `1/(1 + expf(-gate))`, one gate value per
    // output value. The core is re-derived first and the gate step applied on top of it, so what is
    // measured here is the gate alone. `shifted` takes the gate of the next element of the same
    // head - a gate applied at the wrong offset, or held at one value across a head.
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    var gated: [output_values]f32 = undefined;
    var shifted: [output_values]f32 = undefined;
    var nonzero_core: u32 = 0;
    for (0..head_count) |head| {
        rederive_head(1, head, kv_of_head(head), &core, &weights);
        for (0..head_elements) |element| {
            const index = head * head_elements + element;
            if (core[element] != 0) nonzero_core += 1;
            const gate = input_at(1, gate_at + index);
            gated[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
            const neighbour = head * head_elements + (element + 1) % head_elements;
            const next = input_at(1, gate_at + neighbour);
            shifted[index] = core[element] * (1.0 / (1.0 + @exp(-next)));
        }
    }
    const applied = worst_ulp_difference(&gated, output_section(1));
    try expectEqual(dense_attn_gate_ulp_max, applied.worst_ulp); // pinned to this run's measurement
    try expectEqual(case_worst_index[1], applied.worst_index); // the element the case test names
    const off = worst_ulp_difference(&shifted, output_section(1));
    try expectEqual(shifted_gate_worst_ulp, off.worst_ulp); // pinned to this run's measurement
    try expectEqual(shifted_gate_worst_index, off.worst_index); // and where that worst sits
    try expect(off.differing_values > 6000);
    // The gate of this case is far from constant, and no core value is zero, so the quotient of the
    // recorded output and the re-derived core is a sigmoid for every value of the section.
    var gate_low: f32 = input_at(1, gate_at);
    var gate_high: f32 = input_at(1, gate_at);
    for (0..gate_values) |index| {
        gate_low = @min(gate_low, input_at(1, gate_at + index));
        gate_high = @max(gate_high, input_at(1, gate_at + index));
    }
    try expect(gate_high - gate_low > 1);
    try expectEqual(@as(u32, @intCast(output_values)), nonzero_core);
}

test "the whole case is recomputed within the recorded ulp difference" {
    var made: [output_values]f32 = undefined;
    var measured: [case_count]u32 = .{ 0, 0, 0 };
    for (0..case_count) |index| {
        rederive_case(index, kv_of_head, &made);
        const report = worst_ulp_difference(&made, output_section(index));
        measured[index] = report.worst_ulp;
        std.debug.print(
            "dense attention case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
            .{ index, report.exact_values, output_values, report.worst_ulp, report.worst_index },
        );
        try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
        try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
        try expectEqual(case_exact_values[index], report.exact_values); // and how many still match
        try expect(report.worst_ulp <= dense_attn_ulp_max);
        try expect(report.differing_values < output_values); // not every value drifts
    }
    // The bound is the worst of the three cases, and each case's own worst is named above: a
    // recompute that drifted one case further would move that case's number even if the maximum of
    // the three stood still.
    var largest: u32 = 0;
    for (measured) |worst| largest = @max(largest, worst);
    try expectEqual(dense_attn_ulp_max, largest);
    try expect(dense_attn_ulp_max >= 1); // a measured drift, not a bit-for-bit claim
}

test "the report names the first element of a tie for the worst distance" {
    // The report helper's own tie rule, pinned on a pair where two elements are each one ulp from
    // their recorded value: every ulp bound in this file is quoted at an element, and that element
    // is the first of the ones reaching the worst, not the last.
    const recorded = [_]u8{ 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x40 }; // 1.0f then 2.0f
    const made = [_]f32{ @bitCast(@as(u32, 0x3F7F_FFFF)), @bitCast(@as(u32, 0x4000_0001)) };
    const report = worst_ulp_difference(&made, &recorded);
    try expectEqual(@as(u32, 1), report.worst_ulp); // each value is one ulp off: a genuine tie
    try expectEqual(@as(u32, 0), report.exact_values);
    try expectEqual(@as(u32, 2), report.differing_values);
    try expectEqual(@as(usize, 0), report.worst_index); // the first of the two, not the second
}

test "the file's three cases disagree with each other" {
    for (0..case_count) |a| {
        for (a + 1..case_count) |b| {
            const parts = [_]struct { start: usize, count: usize }{
                .{ .start = q_at, .count = q_values },
                .{ .start = gate_at, .count = gate_values },
                .{ .start = k_at, .count = kv_values },
                .{ .start = v_at, .count = kv_values },
            };
            for (parts) |part| {
                try expect(!std.mem.eql(
                    u8,
                    input_part(a, part.start, part.count),
                    input_part(b, part.start, part.count),
                )); // each operand of one case is drawn on a stream of its own
            }
            try expect(!std.mem.eql(u8, output_section(a), output_section(b)));
        }
    }
}

/// Test helper: what no gated core of these cases can be: every recorded output value is a small
/// finite number, so a slot of `out` still carrying this pattern (a quiet NaN) was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the operands of the `case_index`th case, in the shape `src/ops/attention.zig` is
/// handed. `q` and `gate` are the whole sections; `k` and `v` hold only the `n_kv` rows the case
/// declares, in the order the op reads them, KV head `kv` at `kv * n_kv + row` -- which is not the
/// file's order, where every KV head holds all `rows` recorded rows. `mask` holds one value per row
/// the case reads. The return is that row count, read from the case's own aux section. Units: rows.
fn case_operands(case_index: usize, q: []f32, gate: []f32, k: []f32, v: []f32, mask: []f32) usize {
    assert(q.len == q_values and gate.len == gate_values); // the two full sections of the case
    assert(k.len == kv_values and v.len == kv_values); // a buffer for every recorded row
    assert(mask.len == rows); // one mask value per recorded row, as the file holds them
    const n_kv = case_n_kv(case_index);
    assert(kv_head_count * n_kv * head_elements <= k.len); // the rows the op reads fit the buffer
    for (0..q_values) |element| q[element] = input_at(case_index, q_at + element);
    for (0..gate_values) |element| gate[element] = input_at(case_index, gate_at + element);
    for (0..kv_head_count) |kv| {
        for (0..n_kv) |row| {
            const from = (kv * rows + row) * head_elements; // the file's row of this KV head
            const to = (kv * n_kv + row) * head_elements; // and the op's row of that KV head
            for (0..head_elements) |element| {
                k[to + element] = input_at(case_index, k_at + from + element);
                v[to + element] = input_at(case_index, v_at + from + element);
            }
        }
    }
    for (0..n_kv) |row| mask[row] = aux_at(case_index, mask_at + row);
    return n_kv;
}

/// Test helper: how many output values of `a` and `b` are not the same bits. Units: values.
fn bits_apart(a: []const f32, b: []const f32) u32 {
    assert(a.len == b.len); // two buffers of one shape, of the case's whole output
    assert(a.len % head_elements == 0); // whole head vectors, as every output section here is
    var apart: u32 = 0;
    for (a, b) |one, other| {
        if (@as(u32, @bitCast(one)) != @as(u32, @bitCast(other))) apart += 1;
    }
    return apart;
}

test "the area's attention answers each case at the worst that case measures" {
    // The op of `src/ops/attention.zig` on the recorded operands of all three cases: its output is
    // bit for bit the re-derivation this file already validates, so the ulp report it gets against
    // the recorded output section is the same one, at the same element, in both directions.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined; // the caller's scratch, wider than any case needs
    var out: [output_values]f32 = undefined;
    var made: [output_values]f32 = undefined;
    for (0..case_count) |index| {
        @memset(&out, unwritten); // a slot the op leaves unwritten stays a NaN no core value is
        const n_kv = case_operands(index, &q, &gate, &k, &v, &mask);
        const held = kv_head_count * n_kv * head_elements; // K and V values the case declares
        try attention(
            out[0..],
            q[0..],
            gate[0..],
            k[0..held],
            v[0..held],
            mask[0..n_kv],
            scores[0..rows],
            kq_scale,
            @intCast(head_elements),
        );
        for (out) |value| try expect(std.math.isFinite(value)); // every output slot was written
        rederive_case(index, kv_of_head, &made); // the arithmetic this file already validates
        try expectEqual(@as(u32, 0), bits_apart(&out, &made)); // and the op agrees, bit for bit
        const report = worst_ulp_difference(&out, output_section(index));
        std.debug.print(
            "dense attention op case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
            .{ index, report.exact_values, output_values, report.worst_ulp, report.worst_index },
        );
        try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
        try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
        try expectEqual(case_exact_values[index], report.exact_values); // and how many still match
        try expect(report.worst_ulp <= dense_attn_ulp_max); // inside the bound the file names
    }
}

test "the op reads its group's KV head and nothing behind a mask of minus infinity" {
    // Case 1, the case that reads all seven rows of both KV heads: its two KV heads of operands
    // exchanged, so the op's own `h / 12` lands on the other group. That is the mirrored mapping
    // this file already measured, so its worst distance and the element it sits at are pinned to
    // those numbers, and both sit far outside the bound a right answer is inside.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined; // the caller's scratch, wider than any case needs
    var out: [output_values]f32 = undefined;
    var full: [output_values]f32 = undefined;
    var dropped: [output_values]f32 = undefined;
    var kept: [kv_values]f32 = undefined; // one KV head's worth, to exchange the two with
    const n_kv = case_operands(1, &q, &gate, &k, &v, &mask);
    const held = kv_head_count * n_kv * head_elements; // 3 584 values: this case reads every row
    try expectEqual(@as(usize, kv_values), held); // so the exchange below moves whole KV heads
    @memcpy(&kept, &k);
    for (0..head_elements) |element| {
        for (0..n_kv) |row| {
            const zero: usize = (0 * n_kv + row) * head_elements + element; // KV head 0's cell
            const one: usize = (1 * n_kv + row) * head_elements + element; // and KV head 1's
            k[one] = kept[zero];
            k[zero] = kept[one];
        }
    }
    @memcpy(&kept, &v);
    for (0..head_elements) |element| {
        for (0..n_kv) |row| {
            const zero: usize = (0 * n_kv + row) * head_elements + element;
            const one: usize = (1 * n_kv + row) * head_elements + element;
            v[one] = kept[zero];
            v[zero] = kept[one];
        }
    }
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv],
        scores[0..rows],
        kq_scale,
        @intCast(head_elements),
    );
    const swapped = worst_ulp_difference(&out, output_section(1));
    try expectEqual(mirrored_worst_ulp, swapped.worst_ulp); // the mirror this file measures
    try expectEqual(mirrored_worst_index, swapped.worst_index); // and where that worst sits
    try expect(swapped.differing_values > 6000); // every head of the second group moves
    try expect(swapped.worst_ulp > dense_attn_ulp_max); // and it is outside the bound

    // Case 2 hides rows 4..6 of its seven. The same case with those rows left out of its operands
    // altogether -- four K rows, four V rows, four mask values -- answers the same bits as the
    // seven-row call: a hidden row carries no weight, and it moves neither the row maximum nor the
    // sum of the exponentials. Its V rows hold drawn values, so leaving them out changes operands.
    var k_short: [kv_values]f32 = undefined; // four rows of each of the two KV heads
    var v_short: [kv_values]f32 = undefined;
    var mask_short: [rows]f32 = undefined;
    const n_kv2 = case_operands(2, &q, &gate, &k, &v, &mask);
    try expectEqual(@as(usize, 7), n_kv2);
    var visible: usize = 0; // the rows of case 2 that no mask hides
    for (0..n_kv2) |row| {
        if (mask[row] != 0) continue;
        for (0..kv_head_count) |kv| {
            const from = (kv * n_kv2 + row) * head_elements; // the row the case reads
            const to = (kv * 4 + visible) * head_elements; // and where the short operand holds it
            for (0..head_elements) |element| {
                k_short[to + element] = k[from + element];
                v_short[to + element] = v[from + element];
            }
        }
        mask_short[visible] = mask[row];
        visible += 1;
    }
    try expectEqual(@as(usize, 4), visible); // the file hides three of this case's seven
    for (0..kv_head_count) |kv| for (4..n_kv2) |row| {
        try expect(v[(kv * n_kv2 + row) * head_elements] != 0); // drawn values, not empty rows
    };
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv2],
        scores[0..rows],
        kq_scale,
        @intCast(head_elements),
    );
    @memcpy(&full, &out); // the seven-row answer, the case as recorded
    try attention(
        dropped[0..],
        q[0..],
        gate[0..],
        k_short[0 .. kv_head_count * visible * head_elements],
        v_short[0 .. kv_head_count * visible * head_elements],
        mask_short[0..visible],
        scores[0..rows],
        kq_scale,
        @intCast(head_elements),
    );
    try expectEqual(@as(u32, 0), bits_apart(&full, &dropped)); // the hidden rows moved no bit
    const hidden = worst_ulp_difference(&dropped, output_section(2));
    try expectEqual(case_worst_ulp[2], hidden.worst_ulp); // still this case's own measured worst
    try expectEqual(case_worst_index[2], hidden.worst_index); // at the element it sits at
}

test "the op reads the rows a case declares and not the padding the file records" {
    // Case 0 declares one key row and the file records seven, rows 1..6 of both KV heads all zeros.
    // Read as seven keys with that case's own mask row (seven zeros, nothing hidden), it answers
    // something else: the padding rows enter the row maximum and the sum, so the answer leaves the
    // bound the recorded case is inside. What selects the rows is the `n_kv` of the case's aux
    // section, and this is the refusal of a reader that took the file's width for the case's count.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined;
    var out: [output_values]f32 = undefined;
    const n_kv = case_operands(0, &q, &gate, &k, &v, &mask);
    try expectEqual(@as(usize, 1), n_kv); // the count the case declares for itself
    const held = kv_head_count * n_kv * head_elements; // 512 values: one row of each KV head
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv],
        scores[0..rows],
        kq_scale,
        @intCast(head_elements),
    );
    const declared = worst_ulp_difference(&out, output_section(0));
    try expectEqual(case_worst_ulp[0], declared.worst_ulp); // the declared count reproduces case 0
    try expectEqual(case_exact_values[0], declared.exact_values); // at the count this file measured
    for (0..rows) |row| mask[row] = 0; // the case's mask row has no hidden key to hold it back
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..kv_values],
        v[0..kv_values],
        mask[0..rows],
        scores[0..rows],
        kq_scale,
        @intCast(head_elements),
    );
    const padded = worst_ulp_difference(&out, output_section(0));
    try expectEqual(padded_differing_values, padded.differing_values); // pinned to this measurement
    try expectEqual(padded_worst_ulp, padded.worst_ulp); // and to how far off it is
    try expectEqual(padded_worst_index, padded.worst_index); // and to where that worst sits
}

test "the README records the graph, the head map, the mask and the serve profile" {
    const needles = [_][]const u8{
        "## Dense attention (the second framing's fifth case kind)",
        "| dense_attn.bin |", // the per-case table row, the record of `n_kv` and `query_pos`
        "uint32_t op_id = 4",
        "`ggml_mul_mat(k, q)` at :2660",
        "ggml_prec_set_acc(kq, GGML_PREC_F32)` at :2665",
        "ggml_soft_max_ext(kq, kq_mask, kq_scale, hparams.f_max_alibi_bias)` at :2694",
        "`ggml_mul_mat(v, kq)` at",
        "ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849",
        "`ggml_mul(cur, gate_sigmoid)` at :852",
        "`ggml_flash_attn_ext` at :2632",
        "query head `h`",
        "reads KV head `h / 12`",
        "kv 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1",
        "`K` at 12288 and `V` at 15872",
        "the output gate at 6144",
        "then the `7` mask values at 4",
        "0.0, 0.0, 0.0, 0.0, -inf, -inf, -inf",
        "hides 3 of them",
        "rows 1..6 of",
        "`kq_scale` is `0.0625`",
        "`--kv int8` on the recorded command line",
        "LLAMA_FLASH_ATTN_TYPE_AUTO",
        "third_party/strata-llama/src/llama-context.cpp:3732-3738",
    };
    for (needles) |needle| try expect(std.mem.indexOf(u8, ops_readme, needle) != null);
    // The ulp bound the generated document names, spelled from the constant above so that a
    // regenerated file whose arithmetic moved fails here.
    var bound: [48]u8 = undefined;
    const measured = try std.fmt.bufPrint(&bound, "three cases is `{d}`", .{readme_worst_ulp});
    try expect(std.mem.indexOf(u8, ops_readme, measured) != null);
    try expect(std.mem.indexOf(u8, ops_readme, "three cases is `5000`") == null);
}
```

## Appendix E: the appended line of `tests/equivalent_mutants.jsonl` (1 line)

One line appended to the 8 the base file holds (`wc -l` then reads 9). The reason text is what the
evaluator judges, so it states the two measurements that make the swap indistinguishable.

```jsonl
{"file": "src/ops/attention.zig", "operator": "guard-swap", "original": "if (keys == 0) return error.NoCachedKeys; // the softmax below divides by their count\n    if (@as(u64, scores.len) < keys) return error.ScratchTooSmall; // one score slot per key", "mutated": "if (@as(u64, scores.len) < keys) return error.ScratchTooSmall; // one score slot per key\n    if (keys == 0) return error.NoCachedKeys; // the softmax below divides by their count", "reason": "With `keys == 0` the second guard's `@as(u64, scores.len) < keys` is a comparison of a `u64` with 0, false for every length `scores` can have, so the swapped order still reaches `NoCachedKeys`; with `keys != 0` the first guard is false in both orders. No input gives a different answer to the two orders, so no test can tell them apart. Measured on this tree: the run that planted it left every one of the 408 tests at the same verdict, and the two refusals each have their own case - `mask.len` 0 answers `NoCachedKeys` and a 1-slot `scores` against 2 keys answers `ScratchTooSmall`."}
```
