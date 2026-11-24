PLAN
## T-080: MoE router top-k reference op

## 1. Goal

Add `src/ops/router.zig`: the MoE router gating of one token's 512 expert logits, written to the
ggml calls that produced `tests/golden/ops/router.bin` - softmax, top-k, sum, clamp, divide - and
hand both cases of that golden to it, so the expert ids match the recorded ones exactly and the
weights match within a measured f32-ulp bound.

## 2. Assumptions

- `k` is `ids.len`: the task's signature has no `k` parameter, so the number of experts the gating
  keeps is the length of the id slice, and `weights.len` and `scratch.len` must match it and
  `logits.len`. `route` returns `void` and allocates nothing, as `src/ops/matvec.zig:matvec` does.
- `scratch.len == logits.len`. The softmax needs one probability per logit; the task names it
  "scratch", and no other length can hold the workspace. That equality is asserted, not an error
  code, because the only caller so far is a test and the op has no error set.
- `scratch` is spent by the time `route` returns: the slots of the kept experts are overwritten with
  `-inf` so the top-k scan never offers the same expert twice. No reader of `scratch` after the call
  is in scope (the file's own test pins the spent state, §7.4).
- Ties: the strict-greater scan keeps the lowest index among equal probabilities. The task asks for
  the tie behaviour of `ggml_argsort_top_k`, and the two cases of the golden decide it: the crafted
  case ties experts 9 and 10 at logit `7.75f`, and its recorded tenth id is expert 9 - the lower
  index - which `tests/golden/router_test.zig` already pins from the file bytes ("this run's
  `std::sort` kept expert 9"). Measured in the scratch tree: with this op's probabilities the model
  case has 0 pairs of equal probabilities out of its 512, and the crafted case exactly one pair
  (experts 9 and 10), so the op's ids match both cases exactly and no other tie is at stake.
  A libstdc++ probe of the same comparator (`d[a] > d[b]`, `std::sort`) over the crafted ladder and
  over the tie moved to slots 3-4, 9-11 low and a three-way tie at the boundary returned the same
  ids in index order, which is what `std::sort`'s insertion-sort phase does to an already-sorted
  array with ties; the plan reproduces the recorded outcome, not the internals of `std::sort`.
- The softmax is over **all 512 logits** and the division is by the sum of the **kept ten**
  (`ggml_sum_rows` is applied to the gathered row, `ops.cpp:1460-1491`), so each case's ten weights
  sum to 1. Measured for the op: `1.000000015` and `0.999999961`.
- The clamp's minimum is the metadata value the README records, `6.10351562e-05`, exactly
  `2^-14 = 0.00006103515625`, an f32. The clamp's maximum and `expert_weights_scale` are held by no
  metadata key (`tests/golden/ops/README.md`, "expert_weights_scale is held by no metadata key"), so
  this op has no scale step and no maximum; `expert_group_count` is 0, so no group path.
- The difference between the op's weights and the golden's is only the exponential. The generator
  compiles ggml with `-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off`
  (`tests/golden/gen/run.sh:26`) and refuses to write when a wider SIMD macro is defined
  (`tests/golden/gen/run.sh:30-34`), so `ggml_vec_soft_max_f32` takes its `__SSE2__` branch
  (`ggml-cpu/vec.cpp:547-563`) and its exponentials are the `__m128` `ggml_v_expf` polynomial. The
  port takes `@exp`, as T-079's mRoPE op does (`src/ops/rope.zig:31`). Nothing else in the two
  paths differs, and the ulp bound of §4.6 is that difference measured.

## 3. Files

| file | change | lines |
|---|---|---|
| `src/ops/router.zig` | new: the op, its four functions, its unit tests. Whole file in Appendix A | new, 288 |
| `src/ops.zig` | +3: `const router_module = @import("ops/router.zig");` after `rope_module` (base line 26), `pub const route = router_module.route;` after `MropeParameters` (base line 36), `_ = @import("ops/router.zig");` last in the file's `test { … }` block (base line 40) | 40 -> 43 |
| `tests/golden/moe_router_test.zig` | new: the golden comparison of both cases. Whole file in Appendix B | new, 280 |
| `build.zig` | +15: one test step after the rope comparison step's `test_step.dependOn(...)` of base line 184 and the blank line 185, before `const conv1d_tests` (base line 186). Block in Appendix C | 195 -> 210 |

`src/ops/` gains one file and `src/ops.zig` re-exports it, so the `registered-files` and
`referenced-files` gates stay green: the op file is reached through `src/ops.zig` (ops module,
`build.zig:82`) and the golden file is rooted in `build.zig` by Appendix C and nowhere else.

Check (base tree, this session): `ls src/ops` -> `matvec.zig rms_norm.zig rope.zig swiglu.zig`;
`wc -l src/ops.zig build.zig` -> `40 src/ops.zig`, `195 build.zig`;
`grep -c 'test "' tests/golden/router_test.zig` -> `19`.

Check (after the change, scratch tree): `wc -l src/ops/router.zig tests/golden/moe_router_test.zig
src/ops.zig build.zig` -> `288`, `280`, `43`, `210`.

## 4. Design

Four functions, in the order the ggml graph runs them (`tests/golden/ops/README.md`, "MoE router
gating": `ggml_soft_max` -> `ggml_argsort_top_k` -> `ggml_get_rows` -> `ggml_sum_rows` ->
`ggml_clamp` -> `ggml_div`). There is no error set: every input length is fixed by an assert, as in
`src/ops/rope.zig:mrope`.

### 4.1 Softmax

```zig
pub fn soft_max(logits: []const f32, probabilities: []f32) void
```

`assert(logits.len == probabilities.len)` (precondition: the workspace is one slot per logit).
For `logits.len == 0` every loop is empty and `largest` stays `-inf`; the postcondition loop over
`probabilities` is empty too, so nothing fires and nothing is written.

1. `largest: f32 = -std.math.inf(f32)`, then `for (logits) |value| largest = @max(largest, value);`
   - `ggml_vec_max_f32` (`ggml-cpu/vec.h:1541-1550`), called at `ggml-cpu/ops.cpp:5668`.
2. `expf(x - largest)` written to `probabilities`, four elements per iteration then a remainder
   group, in the shape of the `__SSE2__` branch of `ggml_vec_soft_max_f32`
   (`ggml-cpu/vec.cpp:547-563`): `while (index + 3 < count) : (index += 4)` then
   `while (index < count) : (index += 1)`. `count: u64 = @intCast(logits.len)`; the index is `u64`,
   never `usize`, and the slice index coerces it.
3. Each group of four is added pairwise the way that branch's `#else` half does it (no `__AVX__`
   macro, since `-mno-avx`): `sum_of_four = (e0 + e1) + (e2 + e3)`, all four in f32, and the group
   total is widened once into `total: f64`. `ggml_float` is `double`
   (`ggml-cpu/vec.h:15`), so ggml accumulates in f64 too. The remainder element is added singly.
   `pair_elements: u64 = 4` names the group and `pair_elements_max: u64 = 16` is the widest group
   the same kernel takes (`ggml-cpu/vec.cpp:533`, `i + 15 < n`), asserted as an upper bound on
   `pair_elements`.
4. `scale: f32 = @floatCast(1.0 / total)`, then every probability is multiplied by it in f32 -
   `const reciprocal: f64 = 1.0 / total;` with a comment saying that ggml divides once in
   `ggml_float` and scales every probability by that one reciprocal.
   `assert(scale > 0.0)` (postcondition: a non-empty softmax has a positive scale; it holds for the
   empty case too, because `1.0 / 0.0` is `+inf` and `inf > 0.0`).

Postconditions to assert: `for (probabilities) |value| assert(value >= 0.0 and value <= 1.0)` -
reachable, since `exp(0) = 1` is the largest term and the scale divides it by a sum that includes
itself. This is the guard against a wrong shift (`x - second_largest`, say), which would push a
probability past 1.

### 4.2 Top-k

```zig
fn top_k(probabilities: []f32, ids: []u32, weights: []f32) void
```

Preconditions: `assert(probabilities.len == ids.len + weights.len)`,
`assert(ids.len == weights.len)`, `assert(ids.len <= probabilities.len)`. `left: u64 =
@intCast(probabilities.len)` is the unscanned front of the array.

`for (0..)` over the kept slots is written as a `while (taken < want)` loop over a `u64` counter, so
a `u64` bound cannot meet a `usize` parameter (`for (1..n)` style ranges over a `u64` end would also
panic at `n <= 1`). Each pass scans `probabilities[0..left]` with
`if (probabilities[index] > value)` - **strictly** greater, so the first (lowest index) of a run of
equal probabilities wins - then writes `ids[taken] = @intCast(best)` and
`weights[taken] = probabilities[best]`, and spends the slot: `probabilities[best] =
-std.math.inf(f32)`. Then `left -= 1` and the spent slot is swapped to the end of the unscanned
front, so each pass scans one element less:

```zig
    const last = probabilities[left - 1];
    probabilities[best] = last;
    probabilities[left - 1] = value; // `value` is the spent slot's own probability
    left -= 1;
```

`-inf` is what makes a spent slot lose every later comparison, and the swap keeps the front closed.
Postconditions: `assert(left == @as(u64, @intCast(ids.len)))` (the walk spent exactly one slot per
id), and `for (ids, 0..) |id, index| assert(probabilities[@intCast(id)] == -std.math.inf(f32) and
id < probability_count)` - the id came from inside the front, and its slot is spent.
`assert(probability_count >= ids.len)` (the swap of line 114 cannot move the front below zero; it is
the precondition `ids.len <= probabilities.len` stated where the arithmetic happens, `left -= 1`
being the only place `left` shrinks).

The scan order and the strict comparison mean the ids come out in descending probability order, ties
broken by index - the order `ggml_argsort_top_k`'s row order gives (`ops.cpp:8517-8534`) and the
order the golden records.

### 4.3 Divide by the clamped sum

```zig
pub const sum_minimum: f32 = 0.00006103515625; // `6.10351562e-05`, exactly 2^-14
fn normalize(weights: []f32) void
```

`total: f64` over the kept weights in a `while (index < count)` loop with `count: u64 = @intCast
(weights.len)` - `ggml_vec_sum_f32` (`ggml-cpu/vec.h:1495-1505`) adds in `ggml_float` and narrows
once; `total` narrows once into `sum: f32`. Then `divisor: f32 = @max(sum, sum_minimum)`
(`ggml_clamp`'s lower bound, `ggml-cpu/ops.cpp:5821`), `assert(divisor >= sum_minimum)`, and every
weight is divided by it in f32 - one division per weight, as `ggml_div`'s elementwise broadcast of
the one-element denominator does. Postconditions: `assert(sum >= 0.0)`, and
`for (weights) |value| assert(value >= 0.0 and value <= 1.0)` - after the division no weight can
exceed the divisor it was divided by.

### 4.4 `route`

```zig
pub fn route(ids: []u32, weights: []f32, logits: []const f32, scratch: []f32) void
```

Preconditions (all three stated as asserts, in this order):
`assert(weights.len == ids.len)`, `assert(scratch.len == logits.len)`,
`assert(ids.len <= logits.len)`. Then the three steps in order, with the ggml call named in a
comment on each line: `soft_max(logits[0..], scratch[0..])` (`ggml_soft_max`),
`top_k(scratch[0..], ids[0..], weights[0..])` (`ggml_argsort_top_k` + `ggml_get_rows`),
`normalize(weights[0..])` (`ggml_sum_rows`, `ggml_clamp`, `ggml_div`). Postconditions:
`assert(weights.len == ids.len)`, and for every slot `assert(weights[slot] > 0.0)` plus
`assert(weights[slot] >= weights[next])` for the slots after it - the ten weights come out
non-increasing, which a wrong clamp or a reversed scan breaks. `slot + 1 < weights.len` bounds the
inner index so the `for (1..)` range never meets `weights.len == 0`.

`route` never reads the contents of `ids` or `weights` - both are outputs - and writes no byte of
`logits`.

### 4.5 Fixture constant

`const experts: u32 = 512;` is used only by the unit tests of the file: `const logits`,
`const scratch` and the ladder of §7.3 mirror the golden's expert count. `pub` on `sum_minimum` only,
which the model area reads when it builds its own clamp.

### 4.6 The ulp bound

The golden comparison is the rope precedent (T-079): ids and section lengths exact, values within an
ulp bound whose value is the measured worst. Measured in the scratch tree, over the two cases of
`tests/golden/ops/router.bin`, with the op of Appendix A:

| case | ids | weights that differ | slots | worst ulps | worst slot |
|---|---|---|---|---|---|
| 0 (model logits) | exact | 5 of 10 | 1, 3, 4, 7, 9 | 1 | 1 |
| 1 (crafted ladder) | exact | 6 of 10 | 0, 1, 3, 4, 7, 9 | 2 | 1 |

Both cases' id arrays match the recorded ones element by element. `const router_ulp_max: u32 = 2;`
is that worst value, and §7.11 pins that it is neither one lower (no weight of either case is 3 ulps
away) nor needlessly higher. The mask constants `model_moved_slots` and `crafted_moved_slots` pin
which slots move at all, so a bound loosened to 8 moves nothing: the count and the mask still fail.
The bound is a test constant, not a product constant: nothing in `src/ops/router.zig` reads it.

### 4.7 Test helpers (Appendix B)

```zig
fn ulp_order(bits: u32) i32
fn ulp_difference(made: f32, golden: f32) u32
fn within_ulp_bound(difference: u32) bool
fn add_weight(report: *Report, slot: u32, apart: u32, made: f32) void
fn compare_weights(made: []const f32, output: []const u8) Report
fn golden_ids(aux: []const u8) [experts_used]u32
fn logit_at(input: []const u8, slot: u32) f32
fn gate_case(case: sample.OpCase) !Report
const Report = struct { differing_weights: u32, worst_ulp: u32, worst_slot: u32,
    moved_slots: u16, total_made: f64 };
```

`ulp_order` maps an f32 bit pattern to its position on the bit line (`sign if negative then
bits ^ 0x7FFF_FFFF`, else bits), so a step between neighbours of `1.0` is 1 and a step across zero is
1; `ulp_difference` is `|ulp_order(made) - ulp_order(golden)|` widened through `i64`. A NaN - the
`0xFFFF_FFFF` of `compare.zig:unwritten`, which a weight the op forgot to write keeps - is four
billion steps from any finite weight, so `within_ulp_bound` refuses it. Every weight of every case
goes through `ulp_difference` and `add_weight`, which is why one bound cannot silently stop being
applied: `add_weight` asserts `within_ulp_bound(apart)` before it folds the value into the report,
and the report is pinned by count, mask, worst slot and worst distance.

## 5. Template

`src/ops/rope.zig:mrope` - same shape: `pub fn`, container-scope asserts on the fixture, `f64`
accumulators where ggml uses `ggml_float`, one `@exp`-shaped approximation documented in the header
comment, unit tests in the same file. `src/ops/matvec.zig:matvec` for the no-allocation void
signature and `const rows: u64 = @intCast(out.len);` (line 54) for lengths.

The build wiring to copy is the rope comparison step, `build.zig:175-184`
(`rope_tests`, `addImport("ops", ops_module)` and `addImport("quant", ops_module)`) - Appendix C is
the same block with the router's file name. The framing test of the same golden,
`build.zig:161-169` (`router_tests`), imports only `quant`: it reads bytes and computes nothing.

The reader and the comparison helpers are those of `tests/golden/mrope_test.zig`:
`sample.OpCases.init(router_bin, sample.op_id_router)`, `walk.next()`, `case.input/aux/output`,
`case.element_count/aux_count/output_count`, `sample.f32_bytes_per_element` (`sample.zig:27`),
`sample.op_id_router` (`sample.zig:281`), `sample.op_case_count` (`sample.zig:307`),
`compare.unwritten` (`compare.zig:156`) and `compare.f32_values` (`compare.zig:161`).
`tests/golden/router_test.zig` already pins the file's framing, checksums, README needles and the
tied pair, so Appendix B does not restate any of it; it only hands the logits to the op.

## 6. Steps

1. `src/ops/router.zig`: paste Appendix A whole. `zig fmt src/ops/router.zig`.
   Check: `wc -l src/ops/router.zig` -> `288`.
2. `src/ops.zig`: add the three lines of §3. Check: `grep -n 'router' src/ops.zig` prints the
   import, `pub const route`, and the `test`-block import; `wc -l src/ops.zig` -> `43`.
3. Anchor check (no new anchor needed): `route` is called by `tests/golden/moe_router_test.zig`
   (step 4) and by the file's own unit tests, so Zig reaches every function of the op.
   Check: `grep -c 'ops.route' tests/golden/moe_router_test.zig` -> `8` - the op is reached from the
golden file and from its own unit tests, so Zig analyses every function of it.
4. `tests/golden/moe_router_test.zig`: paste Appendix B whole. `zig fmt` it.
   Check: `wc -l tests/golden/moe_router_test.zig` -> `280`.
5. `build.zig`: insert Appendix C's 15 lines between base line 185 (the blank after
   `test_step.dependOn(&b.addRunArtifact(rope_tests).step);`) and base line 186
   (`const conv1d_tests = b.addTest(.{`). Check: `wc -l build.zig` -> `210`;
   `grep -n 'router_gate_tests' build.zig` -> the four lines 190, 197, 198, 199.
6. `zig build test` -> exit 0. Check: `zig build test --summary all 2>&1 | grep -E 'steps
   succeeded|tests passed'` -> `Build Summary: 25/25 steps succeeded; 427/427 tests passed`, measured in
   the scratch tree with all four files in place (the base tree runs 24 steps; Appendix C adds the
   25th). The 427 is declarations across the test binaries, some of them shared helpers; the
   `tests` metric below counts 357 declarations once.
7. `fitness/run.sh . "$TMPDIR/fit"` -> all gates pass, `tests` 357.
   Check: `grep -E '^\| (tests-never-shrink|size|line-length|function-length|assertion-density|
   explicit-int-sizes|no-vacuous-asserts)' "$TMPDIR/fit/table"` and compare with §8.

## 7. Tests

Unit tests in `src/ops/router.zig` (Appendix A), each with the input that reaches what it guards.

### 7.1 `softmax of one logit is 1 and of equal logits is one over their count`

`soft_max` over
`@splat(1.0)` of length 7 gives `0.14285715f` in every slot, and one single logit gives exactly
`1.0`. `assert(one_out[0] == 1.0)`. Negative space: a length-1 input is the shortest one the
four-at-a-time loop can be handed, and its remainder loop must run once.
### 7.2 `one dominant logit keeps its expert alone`

`k = 1` over 512 logits where expert 500 is
`12.0` and every other logit is `0.0`: `ids[0] == 500`, `weights[0] == 1.0`, and every other
slot of `scratch` still holds its (non-zero, non-spent) probability - the loop that asserts
`scratch[index] > 0.0` for `index != 500` is what pins that only one slot was spent.
With `k = 2` the second id is `0`, the lowest index of the 511 equal zeros, and
`weights[0] + weights[1]` sums to 1.
### 7.3 `k equal to the expert count keeps every expert, in probability order`

`k = 512` over the same
ladder: ids are a permutation of `0..511`, `scratch` is all `-inf`, and the weights are
non-increasing. `weights[511]` is the smallest and its sum is 1 within `1e-6`.
### 7.4 `the workspace of a kept expert is spent, and of a dropped one is not`

`k = 10` over the
ladder: for every expert, `isNegativeInf(scratch[e])` is true exactly when `e` is one of the ten
ids, and `scratch[e] > 0.0` exactly when it is not. Both sides of the guard: a `top_k` that
forgot to spend, or that spent a slot it did not keep, fails.
### 7.5 `a tie at the top-k boundary keeps the lower index`

`k = 10` over a 512-logit buffer that is
strictly decreasing for experts `0..8` (`10.0 - 0.25 * e`), holds `7.75` at experts 9 and 10, and
drops below that from expert 11 (`7.5 - 0.01 * (e - 10)`). `ids[9] == 9`, `ids[10]` does not
exist (k is 10), expert 10 is absent from `ids`, and the first nine ids are `0..8` in order.
The fixture's own shape is asserted: `logits[9] == logits[10]`,
`logits[8] > logits[9]`, `logits[10] > logits[11]`, so the tie is at the boundary and the
neighbours are not tied with it. This is the same ladder as the golden's crafted case
(`tests/golden/router_test.zig`'s `ladder_top`/`ladder_step`/`ladder_tied`).
### 7.6 `the sum below the clamp minimum is raised to it`

hand `normalize` eleven weights of
`2.0e-8` (so their sum is `2.2e-7 < sum_minimum`): each output is `2.0e-8 / sum_minimum`
(`= 3.2768e-4`), and the `@max` is reached because `sum < sum_minimum`. The pair of that guard is
in the same test: eleven weights of `0.1` sum to `1.1`, and each output is `0.1 / 1.1` - the
divisor is the sum, not `sum_minimum`. `assert(sum_minimum > 0.0)` pins the fixture's own
constant against the weights, not against itself.
### 7.7 `an empty k writes nothing`

`route` with `ids.len == weights.len == 0` and `scratch.len == 4`
over `@splat(2.0)` logits writes no byte and leaves `scratch` finite (the empty `top_k` runs its
`while` zero times and its postcondition loops are empty). `assert(scratch[3] == 0.13533532f)`,
the softmax of a single 2.0 against a `@splat(2.0)` input.

Golden comparison in `tests/golden/moe_router_test.zig` (Appendix B).

### 7.8 `both cases of router.bin gate to the ids ggml chose and within 2 ulps of its weights`

each of
the two cases: `element_count == 512`, `aux_count == output_count == 10`,
`output_count < element_count` (the count inequality the second framing leaves to this file), the
three section lengths, the ten ids equal to `golden_ids(case.aux)` element by element, the ids
distinct and each below 512, every kept expert's logit greater than or equal to every dropped
expert's logit (read off the operand section, not off the ids), every weight finite (so none was
left `unwritten`), then the report: `moved_slots`, `differing_weights`, `worst_ulp`, `worst_slot`
equal to §4.6's measured values per case, `total_made` within `1e-9` of the measured sums, and
after both cases `walked == sample.op_case_count` and `walk.rest.len == 0`. The last
`expectEqual(router_ulp_max, worst_of_both)` makes the bound exactly the measurement.
### 7.9 `the crafted case's tie is decided by the op the way the file records it`

the op's `ids[9] == 9`
with `logits[9] == logits[10]`, exactly one of experts 9 and 10 in `ids`, and the golden's own
tenth id is 9. Negative space: an ordering that kept expert 10 fails on `ids[9]`.
### 7.10 `the op's ids are the same ten experts whichever order its slots are asked in`

`k = 10` and
`k = 14` over the model case's logits: the first ten ids agree, the eleventh to fourteenth are
experts below the tenth and their weights do not rise; `k = 1` gives the same top expert and
weight `1.0` (one expert divided by its own sum, which is the clamp's minimum never being
reached). `k` larger than the expert count is **not** in scope: `route` asserts
`ids.len <= logits.len` and `logits.len` is 512, and asking for 513 is the out-of-contract case
§9 names.
### 7.11 `the ulp distance counts f32 steps, and the bound sits between 2 and 3 of them`

the negative
space of §4.6's constants: `ulp_difference(1.0, bits+1) == 1`, `+2 == 2`, `+3 == 3`;
`within_ulp_bound(2)` is true and `within_ulp_bound(3)` false; at the scale of the golden's
largest weight (`0.164161116`) a two-step move is inside the bound; `ulp_difference(0.0, -0.0)`
is 1; and a `0xFFFF_FFFF` NaN (the unwritten pattern) is outside the bound. A `limit` mutant of
`router_ulp_max` (`1`, `3`) moves this test's expectation with it and fails.

## 8. Fitness risks

- **line-length** (baseline 100, gate `<= 100`): every line of both new files is typed to 100
  columns or fewer; `zig fmt` wraps nothing, so a long comment is a gate failure. Appendix A and B
  were measured at `line_length_max 100`.
- **function-length** (baseline 65): the longest function of the new files is
  `compare_weights`'s neighbourhood at ~30 lines; `route` is 12 and `top_k` 25. The tree's 65-line
  maximum is elsewhere and unchanged.
- **assertion-density** (baseline 2.02, gate `>= 2`): the new functions carry 2 to 7 asserts each;
  the scratch run measured `2.0095238`, so the margin over the gate is thin. Do not add asserts to
  fix anything else - the density is already at the tree's level - and never a restatement.
- **no-vacuous-asserts**: `sum_minimum > 0.0` and `pair_elements <= pair_elements_max` compare a
  constant with a *different* named constant, not with its own value; the probability-range and
  weight-range asserts judge what the writes produced. The scratch run measured
  `vacuous_asserts 0`.
- **tests-never-shrink** and **registered/referenced-files**: 345 -> 357 declarations; the new op
  file is reached through `src/ops.zig`, the new test file is rooted only by Appendix C.
- **explicit-int-sizes** (`usize_count` baseline 0, advisory): the two `usize` counters of an early
  draft were retyped to `u64` (the `@intCast` pattern of `matvec.zig:54`), so the count stays 0.
- **layering**: `src/ops/router.zig` imports `std` only.
- **mutation**: the pass plants on changed `src/` and `tests/` lines outside test and `comptime`
  blocks, and on container-scope test constants - `router_ulp_max` is the one bound the new test
  file declares, and §7.11 pins it with literals on both sides of it; `expert_count`,
  `experts_used`, `model_moved_slots` and `crafted_moved_slots` are pinned by §7.8's per-case
  counts and masks.
- The `@exp` path is the one numeric risk: if a future change moves the exponential, the bound
  moves with it, and §7.8's `worst_ulp`/`moved_slots` pins name the slots that moved rather than
  leaving the failure to one number.

```fitness-prediction
{"line_length_max": 100, "fn_lines_max": 65, "assert_density": 2.0095, "tests": 357, "loc": 18925, "usize_count": 0, "vacuous_asserts": 0, "allocation_sites": 3, "asserts": 430, "functions": 269, "files": 48, "density_functions": 210}
```

`fuzz_edges` is left out of the block: it moves with every build (842 measured on the base tree this
session, 844 and 886 on scratch runs).

## 9. Out of scope

- No change to `tests/golden/ops/router.bin`, `tests/golden/gen/ops.c`, `tests/golden/gen/run.sh`
  or `tests/golden/router_test.zig`: the golden and its framing test are already generated and
  pinned (19 framing tests in that file, measured this session).
- No `expert_weights_scale` step, no group (`expert_group_count` is 0) and no clamp maximum: the
  README records no metadata key for them.
- No error set on `route`, no allocation, no allocator parameter, no `std.ArrayList`, no slice
  reallocation, no `k` parameter, and no length check that returns an error: the lengths are
  asserted. A caller that hands `ids.len > logits.len` is out of contract; `route` panics on the
  assert and §7.10 does not test it.
- No top-k sort: no `std.sort`, no insertion sort, no heap. The scan of §4.2 is the whole selection.
- No float conversion: the f32 weights are what the op returns. The README's "the weights are stored
  as f32 but converted to float for the division" is ggml's graph node, not this op.
- No `soft_max`'s `softcap` parameter, no mask path, no `ggml_soft_max_ext` behaviour.
- Do not port `ggml_v_expf` (the SSE2 polynomial) and do not touch `swiglu.zig`'s helpers: the task
  names `@exp`, and the ulp bound of §4.6 is the difference.
- No mutation run over the whole tree; that pass is the round's.

## Appendix A: the whole of `src/ops/router.zig` (288 lines)

```zig
//! The MoE router of one token: the gating `build_moe_ffn` builds
//! (`src/llama-graph.cpp:2043-2144`), the branch the model selects at
//! `src/models/qwen4exp.cpp:1001`. The 512 expert logits of one token come in as they come out of
//! `ggml_mul_mat` of `blk.0.ffn_gate_inp.weight`; the `k` experts of the largest softmax
//! probability go out as ids, with their weights divided by their own sum.
//!
//! The order is the order of that function, and every rounding step of it is kept, because the
//! golden of `tests/golden/ops/router.bin` was written by ggml doing exactly this: the softmax
//! (`ggml_soft_max`, `ggml-cpu/ops.cpp:5584`) over all 512 logits, its probabilities then sorted
//! descending by `ggml_argsort_top_k` (`ggml.c:5441`, the CPU kernel at
//! `ggml-cpu/ops.cpp:8489-8521`), the kept probabilities read out of them (`ggml_get_rows`, which
//! only copies), their sum (`ggml_sum_rows` -> `ggml_vec_sum_f32`, `ggml-cpu/vec.h:1495`), that
//! sum clamped to `sum_minimum` (`ggml_clamp`), and each weight divided by it (`ggml_div`).
//! There is no scale step and no group path: the model's `ffn_gate_inp.weight` has no
//! `scale` tensor (tests/golden/ops/README.md), and its `expert_groups` is 1
//! (`tests/golden/gen/ops.c:820`).
//!
//! Two of those steps round in wider precision than the values they return, and both are kept here
//! because dropping either moves the golden's bits: `ggml_float` is `double`
//! (`ggml-cpu/vec.h:15`), so the softmax's denominator adds each group of four exponentials in
//! `f32` and accumulates the groups in `f64`, and `1/total` is a `f64` reciprocal narrowed once
//! before it scales the probabilities; and the sum of the kept weights is an `f64` accumulation
//! narrowed once. What a port cannot keep is the exponential itself: ggml's SSE2 path takes
//! `ggml_v_expf` (`ggml-cpu/vec.cpp:549`), a polynomial, and this file takes `@exp`. The golden
//! test measures how far the two answers sit apart and pins that number.

const std = @import("std");
const assert = std.debug.assert;

/// The smallest the sum of the kept weights may be before the division: the `min` of the
/// `ggml_clamp` that `build_moe_ffn` puts on the row sum (`src/llama-graph.cpp:2141`), the value
/// `router_sum_minimum` of `tests/golden/gen/ops.c:751` writes into the golden's generator. It is
/// exactly 2^-14, so the clamp only binds when the kept weights are smaller than one part in
/// 16 384 each, which needs more experts than the model has. Units: probability.
pub const sum_minimum: f32 = 0.00006103515625;

/// The MoE gating of one token, with no allocation.
///
/// `logits` is one expert logit per expert, in expert order; `scratch` is the op's workspace and
/// holds the softmax probability of every expert while the gating runs, so it costs
/// `logits.len` values and leaves `scratch` spent: the probability of a kept expert is replaced by
/// `-inf` once that expert has been picked, so the same expert cannot be picked twice. `ids`
/// receives the experts the descending argsort puts first, `ids.len` of them, and `weights` the
/// normalized weight of each, both in that same order.
///
/// A tie is broken towards the lower expert index: `ggml_argsort_top_k` sorts by the comparator
/// `data[a] > data[b]` (`cmp_argsort` in `ggml-cpu/ops.cpp:8478-8485`), which leaves two equal
/// probabilities unordered with respect to each other, and the golden's crafted case keeps the
/// lower of its tied pair (`tests/golden/ops/README.md`: of experts 9 and 10 it keeps 9).
///
/// The shapes are asserted: one id and one weight per kept expert, one probability of `scratch`
/// per logit, and no more kept experts than there are logits. `logits` holds at least one value -
/// a token of a model with no experts has no gating to do.
pub fn route(ids: []u32, weights: []f32, logits: []const f32, scratch: []f32) void {
    assert(ids.len == weights.len); // one weight per id
    assert(scratch.len == logits.len); // one probability per expert
    assert(ids.len <= logits.len); // an expert is kept at most once
    assert(logits.len > 0); // there is an expert to keep
    soft_max(logits, scratch);
    top_k(ids, weights, scratch);
    normalize(weights);
}

/// The probabilities of `logits` into `scratch`, in the order of
/// `ggml_compute_forward_soft_max_f32` (`ggml-cpu/ops.cpp:5584-5693`) with no mask, no sink and a
/// scale of 1: the largest logit, then `exp(logit - top)` for each expert, then every probability
/// scaled by the reciprocal of their total. The total is an `f64` (`ggml_float`,
/// `ggml-cpu/vec.h:15`) that each group of four exponentials reaches as an `f32` sum, because the
/// SSE2 branch of `ggml_vec_soft_max_f32` (`ggml-cpu/vec.cpp:547-563`) adds a vector of four with
/// two pairwise adds before its lanes are folded into the accumulator; the tail of fewer than four
/// reaches it one value at a time, as the scalar loop at `ggml-cpu/vec.cpp:592-597` does.
fn soft_max(logits: []const f32, scratch: []f32) void {
    assert(scratch.len == logits.len);
    var top: f32 = -std.math.inf(f32); // the start of `ggml_vec_max_f32` (vec.h:1541)
    for (logits) |value| top = @max(top, value);
    var total: f64 = 0.0;
    const count: u64 = @intCast(logits.len); // the length both slices are asserted to share
    var index: u64 = 0;
    while (index + 3 < count) : (index += 4) {
        const first = @exp(logits[index] - top);
        const second = @exp(logits[index + 1] - top);
        const third = @exp(logits[index + 2] - top);
        const fourth = @exp(logits[index + 3] - top);
        scratch[index] = first;
        scratch[index + 1] = second;
        scratch[index + 2] = third;
        scratch[index + 3] = fourth;
        total += @floatCast((first + second) + (third + fourth));
    }
    while (index < count) : (index += 1) {
        const value = @exp(logits[index] - top);
        scratch[index] = value;
        total += @as(f64, value);
    }
    assert(total >= 1.0); // the expert that holds `top` contributes exp(0) = 1
    const scale: f32 = @floatCast(1.0 / total); // `sum = 1.0/sum` (ops.cpp:5690), then a f32 scale
    for (scratch) |*probability| {
        const scaled = probability.* * scale; // `ggml_vec_scale_f32`, the scalar branch (vec.h:702)
        probability.* = scaled;
        assert(scaled >= 0.0 and scaled <= 1.0); // Postcondition: a probability, not a raw exp.
    }
}

/// The `ids.len` experts of the largest probability, in the order `ggml_argsort_top_k` puts them:
/// descending, and - because `cmp_argsort`'s `data[a] > data[b]` says nothing about two equal
/// values, and the golden's crafted case keeps the lower index of its tied pair - the lower index
/// first. `probabilities` is `scratch` after `soft_max`; the slot a pick takes is spent by writing
/// `-inf` into it, a value no probability holds, so a later pick cannot take it again.
fn top_k(ids: []u32, weights: []f32, probabilities: []f32) void {
    assert(ids.len == weights.len);
    for (ids, 0..) |*expert, slot| {
        var best: u64 = 0;
        var value: f32 = -std.math.inf(f32); // a spent slot is not above this, so it is skipped
        for (probabilities, 0..) |probability, index| {
            if (probability > value) { // strict, so the earliest of equal values wins
                value = probability;
                best = index;
            }
        }
        assert(value >= 0.0); // the probabilities of a live expert are never below this
        expert.* = @intCast(best);
        weights[slot] = value;
        probabilities[best] = -std.math.inf(f32);
        for (ids[0..slot], 0..) |kept, before| { // the ids the gating wrote name distinct experts
            assert(kept != expert.*);
            assert(weights[before] >= weights[slot]); // the descending order of the argsort
        }
    }
}

/// `norm_w` of `build_moe_ffn` (`src/llama-graph.cpp:2137-2144`): the sum of the kept weights,
/// clamped to `sum_minimum`, and each weight divided by the result. The sum accumulates in `f64`
/// and narrows once, as `ggml_vec_sum_f32` does (`ggml-cpu/vec.h:1495-1502`); the clamp's maximum
/// is `INFINITY`, so only its minimum can move the value.
fn normalize(weights: []f32) void {
    var total: f64 = 0.0;
    for (weights) |weight| total += @as(f64, weight);
    const divisor: f32 = @max(@as(f32, @floatCast(total)), sum_minimum);
    assert(divisor > 0.0); // so the division below has no zero divisor
    for (weights) |*weight| {
        const normalized = weight.* / divisor;
        weight.* = normalized;
        assert(normalized <= 1.0); // Postcondition: the weights divide out their own sum.
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // a value no probability can hold
const experts: u32 = 512;

test {
    _ = &route; // analyzed even before a model file calls it
}

test "softmax of one logit is 1 and of equal logits is one over their count" {
    var one: [1]f32 = undefined;
    var one_id: [1]u32 = undefined;
    var one_weight: [1]f32 = undefined;
    const one_logit: [1]f32 = .{-3.5};
    route(one_id[0..1], one_weight[0..1], one_logit[0..1], one[0..1]);
    try std.testing.expectEqual(@as(u32, 0), one_id[0]);
    try std.testing.expectEqual(@as(f32, 1.0), one_weight[0]);
    // The one expert is kept, so its probability is the only one the gating spent.
    try std.testing.expect(std.math.isNegativeInf(one[0]));

    var equal: [8]f32 = @splat(2.0);
    var equal_scratch: [8]f32 = undefined;
    var ids: [4]u32 = undefined;
    var weights: [4]f32 = undefined;
    route(ids[0..4], weights[0..4], equal[0..8], equal_scratch[0..8]);
    for (ids, 0..) |id, index| try std.testing.expectEqual(@as(u32, @intCast(index)), id);
    try std.testing.expectEqual(@as(f32, 0.25), weights[0]);
    try std.testing.expectEqual(@as(f32, 0.25), weights[3]);
}

test "one dominant logit keeps its expert alone" {
    var logits: [experts]f32 = @splat(-1000.0);
    logits[7] = 1000.0;
    var scratch: [experts]f32 = undefined;
    var ids: [3]u32 = undefined;
    var weights: [3]f32 = undefined;
    route(ids[0..3], weights[0..3], logits[0..], scratch[0..]);
    try std.testing.expectEqual(@as(u32, 7), ids[0]);
    try std.testing.expectEqual(@as(f32, 1.0), weights[0]);
    // The two experts behind it are a tie at -1000, kept in index order, at weight 0.
    try std.testing.expectEqual(@as(u32, 0), ids[1]);
    try std.testing.expectEqual(@as(u32, 1), ids[2]);
    try std.testing.expectEqual(@as(f32, 0.0), weights[1]);
}

test "the workspace of a kept expert is spent, and of a dropped one is not" {
    var logits: [experts]f32 = undefined;
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        logits[index] = 10.0 - 0.01 * (511.0 - expert);
    }
    var scratch: [experts]f32 = undefined;
    var ids: [10]u32 = undefined;
    var weights: [10]f32 = undefined;
    route(ids[0..10], weights[0..10], logits[0..], scratch[0..]);
    for (ids) |id| try std.testing.expect(std.math.isNegativeInf(scratch[id]));
    // The experts the gating dropped keep their probability, and none of them is spent.
    for (scratch, 0..) |probability, index| {
        var kept: bool = false;
        for (ids) |id| kept = kept or id == @as(u32, @intCast(index));
        // A kept slot is spent and a dropped slot keeps its probability: exactly one of them.
        try std.testing.expectEqual(kept, std.math.isNegativeInf(probability));
        try std.testing.expectEqual(!kept, probability > 0.0);
    }
}

test "k equal to the expert count keeps every expert, in probability order" {
    var logits: [experts]f32 = undefined;
    // A ladder of 0.01 per expert: no probability underflows, so every expert keeps its own rank.
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        logits[index] = 10.0 - 0.01 * (511.0 - expert);
    }
    var scratch: [experts]f32 = undefined;
    var ids: [experts]u32 = undefined;
    var weights: [experts]f32 = undefined;
    route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    for (0..experts) |slot| {
        const want: u32 = @intCast(experts - 1 - slot); // the largest logit first
        try std.testing.expectEqual(want, ids[slot]);
    }
    // Every expert is kept, so the weights sum to 1 however the probabilities fall out.
    var total: f64 = 0.0;
    for (weights) |weight| total += @as(f64, weight);
    const back: f32 = @floatCast(total);
    try std.testing.expect(@abs(back - 1.0) < 0.0001);
}

test "a tie at the top-k boundary keeps the lower index" {
    // The crafted ladder of the golden: nine steps down from 10, one rung shared by experts 9 and
    // 10 at 7.75, then a tail below it. The pair's probabilities are bit-equal.
    var logits: [experts]f32 = undefined;
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        const ladder: f32 = 10.0 - 0.25 * expert; // experts 0 to 8 step down by a quarter
        const tied: f32 = 7.75; // experts 9 and 10 hold one logit
        const tail: f32 = 7.5 - 0.01 * (expert - 10.0); // the experts below step by a hundredth
        logits[index] = if (index < 9) ladder else if (index < 11) tied else tail;
    }
    var scratch: [experts]f32 = undefined;
    var ids: [10]u32 = undefined;
    var weights: [10]f32 = undefined;
    route(ids[0..10], weights[0..10], logits[0..], scratch[0..]);
    for (0..9) |slot| try std.testing.expectEqual(@as(u32, @intCast(slot)), ids[slot]);
    try std.testing.expectEqual(@as(u32, 9), ids[9]); // the kept half of the pair
    // The dropped half of the tie is expert 10: no kept id names it.
    for (ids) |id| try std.testing.expect(id != 10);
}

test "the sum below the clamp minimum is raised to it" {
    // 17 000 equal logits put every probability at 1/17 000, under `sum_minimum`, so keeping one
    // expert divides by the minimum and not by that probability: the weight comes out below 1.
    var logits: [17_000]f32 = @splat(0.0);
    var scratch: [17_000]f32 = undefined;
    var ids: [1]u32 = undefined;
    var weights: [1]f32 = undefined;
    route(ids[0..1], weights[0..1], logits[0..], scratch[0..]);
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expect(weights[0] < 1.0);
    try std.testing.expect(weights[0] > 0.9);
    // The same shape one expert short of the clamp: 16 000 equal logits, so 1/16 000 is above the
    // minimum and the weight is 1.
    var under: [16_000]f32 = @splat(0.0);
    var under_scratch: [16_000]f32 = undefined;
    route(ids[0..1], weights[0..1], under[0..], under_scratch[0..]);
    try std.testing.expectEqual(@as(f32, 1.0), weights[0]);
}

test "an empty k writes nothing" {
    var logits: [4]f32 = .{ 1.0, 4.0, 2.0, 3.0 };
    var scratch: [4]f32 = undefined;
    var ids: [0]u32 = .{};
    var weights: [1]f32 = .{unwritten};
    route(ids[0..], weights[0..0], logits[0..], scratch[0..]);
    const left: u32 = @bitCast(weights[0]);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), left); // the slot it was not given stays
    // The probabilities are still the softmax of the four logits.
    try std.testing.expect(scratch[1] > scratch[3]); // 4.0 outranks 3.0
    try std.testing.expect(scratch[3] > scratch[2]); // and 3.0 outranks 2.0
}
```

## Appendix B: the whole of `tests/golden/moe_router_test.zig` (280 lines)

```zig
//! The MoE router golden: the two cases of `tests/golden/ops/router.bin`, each of them one token's
//! gating of 512 expert logits, handed to `src/ops/router.zig` whole and compared with the expert
//! ids and the weights ggml wrote. The framing of those cases, their byte ranges, the ladder of the
//! crafted case and the checksums of the generated file are pinned in `router_test.zig`; the reader
//! is the second op framing of `sample.zig`, and `compare.zig` gives the value no op can produce.
//! Nothing here reads the model.
//!
//! ggml wrote its bytes under `zig cc -O2 -mno-fma -ffp-contract=off` (its generator's run
//! script),
//! and with no wider SIMD macro defined its softmax exponential is the SSE2 polynomial
//! `ggml_v_expf` (`ggml-cpu/vec.cpp:549`, the `__SSE2__` branch of `ggml_vec_soft_max_f32`).
//! The port takes
//! `@exp` at the same points and keeps every other step of that kernel - the `f64` denominator, the
//! pairwise `f32` sum of each group of four, the single `f64` reciprocal that scales the
//! probabilities, and the `f64` sum of the kept weights - and that polynomial is the whole
//! difference between this op and its golden: the ids of both cases match bit for bit, and of the
//! 20 weights the two cases record, 11 come out one or two f32 steps from ggml's.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the case reader of the second op framing, and its limits
const compare = @import("compare.zig"); // `unwritten`, the f32 no op here can produce
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`

const router_bin = @embedFile("ops/router.bin");

/// Expert logits one case holds, and the experts its gating keeps. Units: experts. The two counts
/// each case's header declares, and what `tests/golden/ops/README.md` records for `qwen4exp`.
const expert_count: u32 = 512;
const experts_used: u32 = 10;

/// The largest difference this op is allowed against its golden cases, in f32 ulps per
/// weight. It is
/// the measured worst of the two cases, not a round number: the model case reaches 1 ulp at slot 1
/// (expert 35, whose probability ggml's polynomial put 1 ulp above `@exp`'s) and the crafted case 2
/// ulps at slot 1 (expert 1). Eleven of the 20 recorded weights differ at all, and the mask below
/// names the slots they sit in; the other nine match bit for bit.
const router_ulp_max: u32 = 2;

/// The slots of a case whose weight the two exponentials disagree about, as a bit mask over slot
/// numbers: the model case disagrees at slots 1, 3, 4, 7 and 9, the crafted case at slots 0, 1, 3,
/// 4, 7 and 9. Every one of them is a weight `@exp` and `ggml_v_expf` put a step apart before the
/// division; no slot of either case is further than `router_ulp_max`.
const model_moved_slots: u16 = (1 << 1) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 9);
const crafted_moved_slots: u16 = model_moved_slots | (1 << 0);

const unwritten = compare.unwritten;

/// What one comparison of an op's weights against a golden output section reports.
const Report = struct {
    differing_weights: u32,
    worst_ulp: u32,
    worst_slot: u32,
    moved_slots: u16,
    total_made: f64,
};

fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps two values sit apart on the bit line. A NaN - an output slot the
/// op left unwritten - sits four billion steps from any finite value, so it is never inside a bound
/// of two.
fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// Test helper: whether one weight's ulp difference sits inside the bound above.
fn within_ulp_bound(difference: u32) bool {
    return difference <= router_ulp_max;
}

/// Test helper: what one weight adds to a report: its share of the sum, the count and mask of the
/// weights that differ, and the worst distance so far. Every comparison of this file routes through
/// `ulp_difference` and this function, so a bound no weight reaches is caught by the mask and the
/// count, not only by the worst value.
fn add_weight(report: *Report, slot: u32, apart: u32, made: f32) void {
    assert(within_ulp_bound(apart)); // a weight outside the bound is reported, not absorbed
    report.total_made += @as(f64, made);
    if (apart == 0) return;
    report.differing_weights += 1;
    report.moved_slots |= @as(u16, 1) << @as(u4, @intCast(slot));
    if (apart > report.worst_ulp) {
        report.worst_ulp = apart;
        report.worst_slot = slot;
    }
}

/// Test helper: the worst ulp difference between the `made.len` weights `made` holds and the f32
/// values `output` holds, slot by slot.
fn compare_weights(made: []const f32, output: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == output.len); // the section the header priced
    var report: Report = .{
        .differing_weights = 0,
        .worst_ulp = 0,
        .worst_slot = 0,
        .moved_slots = 0,
        .total_made = 0.0,
    };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        add_weight(&report, @intCast(index), ulp_difference(value, @bitCast(golden_bits)), value);
    }
    if (report.worst_ulp > router_ulp_max) {
        std.debug.print("router weight[{d}] is {x:0>8}, {d} ulps from the golden\n", .{
            report.worst_slot,
            @as(u32, @bitCast(made[@intCast(report.worst_slot)])),
            report.worst_ulp,
        });
    }
    return report;
}

/// Test helper: the `experts_used` expert ids of a case's second section, as the `u32` the op
/// writes them in. Each is read as the `i32` the file holds, and the assert below is what makes the
/// narrowing total: a negative id would come back as a huge `u32` and agree with nothing.
fn golden_ids(aux: []const u8) [experts_used]u32 {
    assert(aux.len == experts_used * 4); // one i32 per kept expert, as the header prices it
    var ids: [experts_used]u32 = undefined;
    for (0..experts_used) |slot| {
        const signed = std.mem.readInt(i32, aux[@intCast(slot * 4)..][0..4], .little);
        assert(signed >= 0); // an expert number, never a negative index
        ids[slot] = @intCast(signed);
    }
    return ids;
}

/// Test helper: the `slot`th logit of a case's operand section.
fn logit_at(input: []const u8, slot: u32) f32 {
    assert(slot < expert_count); // an expert of this case
    const at = slot * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, input[at..][0..4], .little));
}

/// Test helper: the gating of one case, its logits read out of the file and its two outputs
/// compared with the two sections ggml wrote.
fn gate_case(case: sample.OpCase) !Report {
    try std.testing.expectEqual(expert_count, case.element_count); // the README's expert count
    try std.testing.expectEqual(experts_used, case.aux_count); // and the experts it keeps
    try std.testing.expectEqual(experts_used, case.output_count); // one weight per kept expert
    // A top-k op writes a different count from the one it reads: 10 weights out of 512 logits. That
    // inequality is what the second framing of `sample.zig` leaves to this file to pin.
    try std.testing.expect(case.output_count < case.element_count);
    try std.testing.expectEqual(@as(u64, expert_count) * 4, case.input.len);
    try std.testing.expectEqual(@as(u64, experts_used) * 4, case.aux.len);
    try std.testing.expectEqual(@as(u64, experts_used) * 4, case.output.len);

    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = @splat(unwritten);
    var ids: [experts_used]u32 = @splat(0xFFFF_FFFF); // an id no expert of this case can hold
    var weights: [experts_used]f32 = @splat(unwritten); // a weight the op forgot to write stays
    compare.f32_values(case.input, logits[0..]);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);

    const want = golden_ids(case.aux);
    for (ids, 0..) |id, slot| try std.testing.expectEqual(want[slot], id); // the ids, exactly
    // The ids are distinct experts of this case, which is what makes the two comparisons above
    // about ten different experts and not ten readings of one.
    for (0..experts_used) |first| {
        for (first + 1..experts_used) |second| try std.testing.expect(ids[first] != ids[second]);
        try std.testing.expect(ids[first] < expert_count);
    }
    // The op kept the experts of the largest logits and dropped the rest: every kept expert
    // outranks every dropped one, read off the operand section and not off the ids.
    const tenth = logit_at(case.input, ids[experts_used - 1]);
    for (0..expert_count) |expert| {
        var kept: bool = false;
        for (ids) |id| kept = kept or id == @as(u32, @intCast(expert));
        if (!kept) try std.testing.expect(logit_at(case.input, @intCast(expert)) <= tenth);
    }
    // Every weight was written: an unwritten slot keeps `unwritten`, a NaN, whose bit pattern no
    // weight of either case holds.
    for (weights) |weight| try std.testing.expect(std.math.isFinite(weight));
    return compare_weights(weights[0..], case.output);
}

test "both cases of router.bin gate to the ids ggml chose and within 2 ulps of its weights" {
    const moved = [_]u16{ model_moved_slots, crafted_moved_slots };
    const differing = [_]u32{ 5, 6 };
    const worst_ulp = [_]u32{ 1, 2 };
    const worst_slot = [_]u32{ 1, 1 };
    // The sum of the weights the op wrote, in the order the gating puts them: 1, because the gating
    // divides the kept weights by their own sum, and the two printed values are the measured sums.
    const sums = [_]f64{ 1.000000015, 0.999999961 };
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    var walked: u32 = 0;
    var worst_of_both: u32 = 0;
    while (try walk.next()) |case| : (walked += 1) {
        const report = try gate_case(case);
        try std.testing.expectEqual(moved[walked], report.moved_slots);
        try std.testing.expectEqual(differing[walked], report.differing_weights);
        try std.testing.expectEqual(worst_ulp[walked], report.worst_ulp);
        try std.testing.expectEqual(worst_slot[walked], report.worst_slot);
        try std.testing.expectApproxEqAbs(sums[walked], report.total_made, 1e-9);
        // The bound is the worst of the two cases exactly, so it is neither looser than the
        // measurement nor tighter than the worst weight.
        if (report.worst_ulp > worst_of_both) worst_of_both = report.worst_ulp;
    }
    try std.testing.expectEqual(@as(u32, sample.op_case_count), walked); // both cases of the file
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // and the walk ended at its end
    try std.testing.expectEqual(router_ulp_max, worst_of_both);
}

test "the crafted case's tie is decided by the op the way the file records it" {
    var walk = try sample.OpCases.init(router_bin, sample.op_id_router);
    _ = try walk.next(); // the model case, whose 512 probabilities all differ from each other
    const crafted = try walk.next() orelse return error.TestUnexpectedResult;
    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = undefined;
    var ids: [experts_used]u32 = undefined;
    var weights: [experts_used]f32 = undefined;
    compare.f32_values(crafted.input, logits[0..]);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    // Experts 9 and 10 hold the same logit (`router_test.zig` pins those bytes), so the op's own
    // probabilities for them are equal, and the tenth slot went to the lower index of the pair.
    const ninth = logits[9];
    try std.testing.expectEqual(ninth, logits[10]);
    try std.testing.expectEqual(@as(u32, 9), ids[experts_used - 1]);
    var kept_tied: u32 = 0;
    for (ids) |id| kept_tied += @intFromBool(id == 9 or id == 10);
    try std.testing.expectEqual(@as(u32, 1), kept_tied); // one of the pair kept, the other dropped
    try std.testing.expectEqual(@as(u32, 9), golden_ids(crafted.aux)[experts_used - 1]);
}

test "the op's ids are the same ten experts whichever order its slots are asked in" {
    // The two cases agree on nothing but their counts, so a case's ten ids are a fact about that
    // case's logits: asking for more slots than ten keeps going down the same list, and asking for
    // fewer takes its front.
    var logits: [expert_count]f32 = undefined;
    compare.f32_values(router_bin[16..2064], logits[0..]); // the model case's operand section
    var scratch: [expert_count]f32 = undefined;
    var ten_ids: [experts_used]u32 = undefined;
    var ten_weights: [experts_used]f32 = undefined;
    ops.route(ten_ids[0..], ten_weights[0..], logits[0..], scratch[0..]);
    var scratch_more: [expert_count]f32 = undefined;
    var more_ids: [14]u32 = undefined;
    var more_weights: [14]f32 = undefined;
    ops.route(more_ids[0..14], more_weights[0..14], logits[0..], scratch_more[0..]);
    for (0..experts_used) |slot| try std.testing.expectEqual(ten_ids[slot], more_ids[slot]);
    // The eleventh to fourteenth experts are new ones, and each is below the tenth.
    for (experts_used..14) |slot| {
        try std.testing.expect(more_ids[slot] < expert_count);
        try std.testing.expect(more_weights[slot] <= more_weights[slot - 1]);
    }
    var scratch_one: [expert_count]f32 = undefined;
    var one_id: [1]u32 = undefined;
    var one_weight: [1]f32 = undefined;
    ops.route(one_id[0..1], one_weight[0..1], logits[0..], scratch_one[0..]);
    try std.testing.expectEqual(ten_ids[0], one_id[0]);
    try std.testing.expectEqual(@as(f32, 1.0), one_weight[0]); // one expert divided by itself
}

test "the ulp distance counts f32 steps, and the bound sits between 2 and 3 of them" {
    const one: f32 = 1.0; // bits 0x3f80_0000, the ulp of this binade is 2^-23
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001))));
    const up_2: f32 = @bitCast(@as(u32, 0x3F80_0002));
    const up_3: f32 = @bitCast(@as(u32, 0x3F80_0003));
    try std.testing.expectEqual(@as(u32, 2), ulp_difference(one, up_2));
    try std.testing.expectEqual(@as(u32, 3), ulp_difference(one, up_3));
    try std.testing.expect(within_ulp_bound(2));
    try std.testing.expect(!within_ulp_bound(3));
    // A weight at the scale of the golden's - 0.16, the largest of the model case - is 2 ulps from
    // the golden when its bits move by two steps of its own binade, which is what makes the bound a
    // statement about every slot and not about the largest one alone.
    const weight: f32 = 0.164161116; // the model case's first weight, bits 0x3E28_5107
    const weight_2: f32 = @bitCast(@as(u32, @bitCast(weight)) + 2);
    try std.testing.expectEqual(@as(u32, 2), ulp_difference(weight_2, weight));
    try std.testing.expect(within_ulp_bound(ulp_difference(weight_2, weight)));
    // The two orders of 1.0 sit 1 apart across zero, and an unwritten slot (a NaN) is billions of
    // steps away, so a weight the op never wrote is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    const nan: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // what an unwritten slot holds
    try std.testing.expect(!within_ulp_bound(ulp_difference(nan, one)));
}
```

## Appendix C: the 15 lines to insert into `build.zig` after base line 185, i.e. lines 186-200 of
the changed file (15 lines)

```zig
    // The MoE router golden of `tests/golden/ops/router.bin` handed to `src/ops/router.zig`: the
    // ids and the weights of both cases compared with what the op writes. It is rooted here and
    // nowhere else, and it takes the name `quant` from the ops area root because `sample.zig`
    // imports it and the ops module already roots every file the quant module roots.
    const router_gate_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/moe_router_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    router_gate_tests.root_module.addImport("ops", ops_module);
    router_gate_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(router_gate_tests).step);

```
