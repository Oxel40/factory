PLAN
## T-083: DeltaNet recurrent step reference op

## 1. Goal

Add `src/ops/delta_net.zig`, the op behind T-082's `gdn_step.bin`: one token of the gated delta
rule per value head (scale `q` by `1/sqrt(head_size)`, decay the state by `exp(g)`, price
`d = beta * (v - state·k)`, add `k ⊗ d` to the state in place, output `state·q`), and make
`tests/golden/gdn_step_test.zig` compare the two recorded cases against that op bit for bit.

`task.md` states the acceptance in one sentence each: "Every case of T-082's golden matches, the
output and the state after. It is bit for bit if the order of operations allows it." In the scratch
copy it does allow it: 0 of 99 072 recorded values differ in either case (Appendix D), so the plan
takes the bit-for-bit branch and writes no ULP bound.

## 2. Assumptions

- `head_size` is a parameter, not the literal 128: `task.md` writes `1/sqrt(128)`, and the C++ it
  points at prices it from the width -- `delta-net-base.cpp:319` is
  `const float scale = 1.0f / sqrtf(S_k);` -- so the op takes the width and derives the scale the
  same way. `tests/golden/gdn_step_test.zig` passes its recorded 128, and the scale both sides
  reach for 128 is the one f32 `0x3db504f3` (Appendix D.1).
- The op derives the key-head count from `q.len / head_size` and maps value head `h` to key head
  `h % key_heads`. That is the README's rule, "`value head h of the file reads key head h mod 2`"
  (`tests/golden/ops/README.md`, the `gdn_step.bin` section), and it is `ggml_repeat`'s tiling, not
  `h / 3`. With the recorded 2 key heads and 6 value heads it is the same function as `h mod 2`.
- "State updated in place, in a buffer the caller owns, no allocation" is read as: `state` is a
  mutable slice the caller passes, the op allocates nothing (no `allocator` parameter, no
  `std.*` container), and the update is column by column so no scratch cell is needed.
- The state block is column-major in the file's sense: element `r + c * head_size` of a block is
  `state[row r][column c]` (README, "Within a state block the first index is the fastest"). The op
  uses that order and no other.
- The error set is inferred (`!void`), with exactly two members returned by the op itself,
  `HeadSizeInvalid` and `NoKeyValueHeads`. Every other shape mismatch is an `assert`, because
  `parse`-style preconditions of a hand-assembled operand set are the caller's bug, not an input.
- A refusal writes nothing: no output slot and no state cell is touched before the two guards run.
- The existing `gdn_step_test.zig` tests are left exactly as they are. They re-derive the step in
  f32 and print the recorded ulp counts (see §6 step 5); this task only appends to that file and
  flips one `build.zig` flag.

## 3. Files

| path | action | lines |
|---|---|---|
| `src/ops/delta_net.zig` | new: `recurrent_step` and its six unit tests | +375, `wc -l` 375 (Appendix A) |
| `src/ops.zig` | register the file: import, re-export, area test block | 46 to 49, `+3` (Appendix C.1) |
| `tests/golden/gdn_step_test.zig` | append two golden tests and two helpers, and give the file the `ops` import | 600 to 724, `+124` = `+1` at base line 19 and `+123` appended (Appendix B) |
| `build.zig` | `gdn_step_test.zig` takes the `ops` module | 105, one line changed at :87 (Appendix C.2) |

Nothing else. `src/main.zig` stays at 28 lines: no op file is referenced there, only area roots
(`src/ops.zig` is the root, and it is already referenced). `tests/golden/ops/gdn_step.bin`,
`tests/golden/gen/gdn_step.c` and `tests/golden/ops/README.md` are read, never rewritten.

## 4. Design

New file `src/ops/delta_net.zig`. Signature (exact, in this parameter order):

```zig
pub fn recurrent_step(
    out: []f32,
    state: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g: []const f32,
    beta: []const f32,
    head_size: u32,
) !void
```

Guards, in this order -- the order is pinned by §7 item 6, which hands both bad inputs at once and
expects the earlier guard's error:

```zig
    if (head_size == 0) return error.HeadSizeInvalid; // the division below takes it
    const head_elements: u64 = @intCast(head_size); // one head's worth of elements
    const key_heads: u64 = @divTrunc(@as(u64, q.len), head_elements); // whole vectors of `q`
    if (key_heads == 0) return error.NoKeyValueHeads; // the fold below takes it
    const value_heads: u64 = g.len; // one gate pair per value head
```

Preconditions, all `assert` (postconditions on the lengths the writes would otherwise overrun; each
is killable because deleting it lets a fixture read past its operand and the Debug bounds check
panics):

```zig
    assert(@as(u64, q.len) % head_elements == 0); // `q` holds whole key vectors
    assert(@as(u64, k.len) == q.len); // one key vector of `k` per key head, as for `q`
    assert(@as(u64, beta.len) == value_heads); // one beta per gate
    assert(@as(u64, v.len) == value_heads * head_elements); // one value per element of a head
    assert(@as(u64, out.len) == v.len); // one output value per value
    assert(@as(u64, state.len) == @as(u64, v.len) * head_elements); // a block per value head
```

Constants, derived once, no literal limits introduced:

- `head_elements`, `key_heads`, `value_heads`, `block = head_elements * head_elements`,
  `state_base = head * block`, `key_base = (head % key_heads) * head_elements`,
  `v_base = head * head_elements`, `first = state_base + column * head_elements`. All `u64`, so
  `value_heads * block` for the model's 48 heads and 128 width (786 432) never overflows.
- `scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_size)))` -- `delta-net-base.cpp:319`.
- `decay: f32 = @floatCast(@exp(@as(f64, g[head])))` -- one f32 per head, `:339`. **The wider
  argument is load-bearing**: over the whole set of gates the generator can draw, `g = -(k/256)`
  for `k = 0..1023`, Zig's f32 `@exp` differs from glibc's `expf` on 100 of the 1 024 values, while
  `@exp` on a f64 narrowed to f32 agrees on all 1 024 (Appendix D.1). That is what makes the golden
  bit-exact; `exp` is the one value the task allows a ULP argument for, and it needs none.
- `b: f32 = beta[head]` -- `:350`.

The invariant that lets one pass replace the graph's two writes: a column's `dot`, its update and
its output read and write only that column's cells, so `state` is never read after the cell that
produces its own `dot` was overwritten. Appendix A states that in the file's comment above the
column loop, and it is why there is no scratch block (§2).

The body, per value head and per column (full text in Appendix A):

1. `dot: f64` accumulates `@as(f64, state[first + row] * decay * k[key_base + row])` for
   `row = 0..head_size`: the two f32 products are the graph's two temp tensors (`mul(mul(s, exp(g)),
   k)` at `:344-345`), and the accumulator is `ggml_vec_sum_f32`'s `ggml_float` (double), in
   element order -- `sum_rows` is one thread, `ops.cpp:1460-1491`, cited in the README.
2. `need: f32 = v[v_base + column] - @as(f32, @floatCast(dot))` (`:349`), then
   `d: f32 = need * b` (`:350`). The f64 sum narrows **once**, into `need`.
3. For `row = 0..head_size`: `decayed: f32 = state[first + row] * decay` (`:340`),
   `updated: f32 = decayed + k[key_base + row] * d` (`:359-361`), store it into `state`, and
   accumulate `sum: f64` with `@as(f64, updated * (q[key_base + row] * scale))` (`:321`, `:366`).
4. `out[v_base + column] = @floatCast(sum)` -- the second and last narrowing (`:366`).

The `@as(f32, @floatCast(dot))` annotation is required: bare `@floatCast` has no known result type
there (measured: `error: @floatCast must have a known result type`).

Container-scope test helpers in the new file, each `/// Test helper:` or a doc comment:

- `const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));` -- a quiet NaN no fixture sum can
  produce, so an unwritten slot never matches an expected zero.
- `const head_two: u32 = 2;` and the read-only fixture arrays `q_north`, `k_east`, `v_pair`,
  `beta_none`, `gate_zero`, `gate_minus_one`, all `[1]f32` or `[2]f32`.

## 5. Template

`src/ops/conv1d.zig:conv1d` is the structure to copy: an op that names the GGML reference in
comments, prices its arithmetic in the reference's own precision, guards its widths with an error
and its shapes with asserts, and ends with `// Tests` and fixtures whose expected values are pinned
as bit patterns. Its `const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));` and its exhaustive
`catch |err| switch (err)` idiom (conv1d.zig:189-193) are copied here with both error members.
`src/ops/router.zig:route` is the shape for the `% ` fold written with `u64` locals.
`tests/golden/conv1d_test.zig` is the golden side: `@import("ops")` plus the `takes_ops = true`
table row in `build.zig:84-87`. Appendix A and Appendix B are the measured result of applying that
shape, not a sketch of it.

## 6. Steps

1. Create `src/ops.zig`'s registration first so the new file is reachable: paste Appendix C.1 over
   `src/ops.zig` (three added lines, and no other line of that file moves).
2. Create `src/ops/delta_net.zig` as Appendix A, whole file, unchanged. `zig fmt` is already
   applied to the paste; the long `recurrent_step(...)` calls in the tests are one argument per
   line because `zig fmt` joins a call only when it fits in the line-length gate.
3. Edit `tests/golden/gdn_step_test.zig` twice and nowhere else: insert Appendix B.1's single
   line after the base file's line 19 (the last of its `@import` lines), and append Appendix B.2's
   block after the base file's last line, its line 600 (the closing `}` of its last test). Nothing
   before that insertion and nothing between line 20 and line 600 of the base changes.
4. Change `build.zig:87` from `.{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = false },`
   to `takes_ops = true` (Appendix C.2). Nothing else in `build.zig` moves: the table drives
   `addImport("ops", ops_module)` for the module.
5. `zig build test`. Expected exit 0. Then check the checks:

```
Check: wc -l src/ops/delta_net.zig          -> 375
Check: wc -l src/ops.zig                    -> 49
Check: wc -l tests/golden/gdn_step_test.zig -> 724
Check: wc -l build.zig                      -> 105
Check: grep -c 'takes_ops = true' build.zig -> 7
Check: grep -c '^test ' src/ops/delta_net.zig        -> 6
Check: grep -c '^test ' tests/golden/gdn_step_test.zig -> 14
Check: grep -c 'gdn_step case' <zig build test log>   -> 2
```

The last line is the two pre-existing T-082 diagnostics, unchanged by this task, and they prove the
old f32 re-derivation tests still run:

```
gdn_step case 0: 645 of 99072 elements differ, worst 8 ulps at 202
gdn_step case 1: 20918 of 99072 elements differ, worst 4096 ulps at 80049
```

6. `fitness/run.sh . <out>` -- all gates pass (§8). Then `zig fmt --check src build.zig`.
7. Report. No whole-tree mutation pass (the round runs its own; §7 already names each kill input).

## 7. Tests

The six unit tests are in `src/ops/delta_net.zig` (Appendix A); the two golden tests are appended in
Appendix B. Every expected value below is the measured bit pattern from the scratch run, not a
hand-summed prediction, and the comments in the pasted code name which quantity each one is.

1. `beta of zero leaves the state decayed and adds nothing to it` -- with `beta` of 0 and the gate
   `-1`, each of the four cells of the two-by-two block equals its own input times `exp(-1)`
   (`0x3EBC_5AB2`, `0x3F3C_5AB2`, `0x3F8D_4406`, `0x3FBC_5AB2` for inputs 1, 2, 3, 4), and
   `state[0]` is **not** the `0x3F80_0000` it arrived as: the negative of "the state was left
   alone". `o` is the two columns' row-0 cells at `1/sqrt(2)` (`0x3E85_2FC4`, `0x3F47_C7A7`), so a
   step that skipped the decay in the output also fails. This is `task.md`'s "`beta = 0` leaves the
   state only decayed".
2. `g of zero with beta of zero leaves the state exactly as it came` -- the same fixture with the
   gate at 0: all four cells keep their own bit pattern (`0x3F80_0000` to `0x4080_0000`), while
   `o` still prices `1 * (1/sqrt(2))` = `0x3F35_04F3` and `3 * (1/sqrt(2))` = `0x4007_C3B6`, so the
   test does not pass by writing nothing. `task.md`'s second required case.
3. `a zero state and beta of zero answer zero and stay zero` -- a block of zeros with the gate `-2`
   and `beta` 0 answers `0x0000_0000` for both outputs and keeps `0x0000_0000` in all four cells,
   asserted per cell as *positive* zero: `-0.0` is the other pattern, and nothing in these sums has
   a sign to carry. `task.md`'s third required case.
4. `value head h reads key head h mod key_heads` -- four value heads, `head_size` 2, two key heads,
   all four blocks the same bytes, gates and betas 0. Key vector 0 is `1, 0` and key vector 1 is
   `0, 1`, so heads 0 and 2 answer `0x3F35_04F3, 0x4007_C3B6` and heads 1 and 3 answer
   `0x3FB5_04F3, 0x4035_04F3`: pairs `(0,2)` and `(1,3)` are equal in bits, `out[0] != out[2]`, and
   each cell of the state is the byte it came with. A fold of `h / 2` instead of `h % 2` pairs
   `(0,1)` and fails the first equality; a fold of `h % value_heads` runs off the end of `q`.
5. `the update feeds the output, so o is read from the state after the step` -- `state` column 0 is
   rows 2 and 2, `k` is `1, 0`, `v` is `4, 0`, `beta` 1, gate 0: `dot` is 2, `d` is
   `(4 - 2) * 1 = 2`, so `state[0]` becomes exactly 4 and `state[1]` exactly 2, and `o[0]` is
   `0x4035_04F3` = `4 * (1/sqrt(2))`, explicitly **not** `0x3FB5_04F3` = `2 * (1/sqrt(2))`, the
   sum over the pre-update block. `o[1]` is `0x0000_0000`, the column `v` leaves alone.
6. `a head size of 0 and a q with no whole vector are refused, and 1 answers` -- `head_size` 0 with
   a whole `q` answers `HeadSizeInvalid`; `q` of no elements at `head_size` 2 answers
   `NoKeyValueHeads`; both bad inputs at once answers `HeadSizeInvalid`, which is the pin on the
   order of the two guards; and `q` of one element at `head_size` 2 -- one short of a whole vector,
   the boundary on the other side of `key_heads == 0` -- answers `NoKeyValueHeads` rather than
   reading a partial vector. Afterwards `out` still holds `0xFFFF_FFFF` in both slots (a refusal
   writes nothing). Then the smallest legal shape, `head_size` 1 with `state` 2, `q` 1, `k` 1,
   `v` 5, `g` 0, `beta` 0.5: state and output are both exactly 3.5, all binary-exact, so this pins
   the whole pipeline at one cell without a literal to copy. The test ends with the exhaustive
   `catch |err| switch (err)` over the two members.
7. Golden, `the op of src/ops writes both cases' o and state bit for bit` -- for each of the two
   recorded cases: the fixture-shape asserts (`q`'s two recorded key vectors differ, `k`'s differ,
   and `g[0] != g[1] and beta[0] != beta[1]`) so the fold is judged on operands that can tell the
   key heads apart; `o` pre-filled with `unwritten` and asserted free of it (`untouched == 0` over
   all 768 slots, so no slot escaped the write); then `bits_differing(case, 0, out) == 0` and
   `bits_differing(case, state_out_at, state) == 0` -- **zero** differing values of the 99 072, not
   a ULP bound. For case 1 only, `changed == 98 304`: every cell of the drawn state moved, in the
   caller's own buffer, so a step that copied or ignored its state fails.
8. Golden, `the op reads its value head's own key head, and the swapped pair moves every output` --
   the same operands with each pair of recorded key vectors exchanged in place (the shape the
   README says the subset exists to keep). Asserts the swap happened (`q[0..128]` now equals the
   recorded `q[128..256]`), then that **all** `v_elements = 768` output values and **all**
   `state_elements = 98 304` state values differ from the recorded bytes. A fold that ignored the
   mapping would answer the recorded bytes and pass nothing else.
9. Both golden tests use the helpers `operands_into` (4 asserts on the byte map: the two key
   operands, `v`, the two gate arrays, and the starting state) and `bits_differing` (1 assert that
   the compared run lies inside that case's output section). The helpers' own bounds are asserted
   against the file's `comptime` constants, which a limit mutant cannot move: the fixture's offsets
   and counts come from `gdn_step_test.zig`'s existing byte map, and §7 item 7's counts are the
   same constants, so the build rejects a moved constant instead of a test killing it.

## 8. Fitness risks

- `line-length` (max 100) is the gate this task most nearly breaks: `zig fmt` does not wrap a long
  call, a trailing comment or `//!` prose, and every line above 100 in the scratch tree was found
  by `awk 'length>100'` and rewritten -- the fixture arrays named in §4 exist to keep the calls
  under it, and the long calls are one argument per line. Measured `line_length_max` stays 100
  (the tree's pre-existing offenders, none of them mine).
- `function-length` (max 70): `recurrent_step` is 46 lines of body; the longest function in the tree
  stays the pre-existing 65. Measured `fn_lines_max` 65.
- `assertion-density` (min 2.0): the op carries 6 asserts over 1 function and the two golden helpers
  5 over 2 functions; asserts inside `test` bodies are not counted. Measured 466 asserts / 224
  functions = 2.0223, up from 455 / 221 = 2.0. No restated assert was written to reach it, and
  `vacuous_asserts` measured 0 with the gate's own check.
- `explicit-int-sizes` (`usize_count`, a `warn` on `no_increase`): it rises 41 to 44. All three new
  `usize` tokens are in `bits_differing`'s and `operands_into`'s parameter lists, matching the
  41 this file already carries; the new op file holds none. This is the one advisory row the change
  moves, and it is deliberate -- the helpers index the file's byte map, whose offsets are `usize`.
- `registered-files` / `referenced-files`: the new file is rooted once, through `src/ops.zig`, and
  registered there in the area test block. Measured `unregistered_files` 0, `unreferenced_files` 0,
  `layer_violations` 0 (the new file imports only `std`).
- `tests-never-shrink`: `tests` 379 to 387 (+6 op tests, +2 golden tests).
- `tests` gate: the appended golden tests are in the module `build.zig` builds with `ops`
  available; without step 4 the file's `@import("ops")` fails to compile, which is why step 1 and
  step 4 come before step 3's paste in the check order.
- The mutation pass did **not** run in the scratch tree (no git base there, so `mutation_ok` is
  `null` in that run); the kill inputs are named in §7 instead, and no mutation count is claimed.
- `fuzz_edges` tracks and is not predicted (it moved 792 to 815 in the scratch run, which is noise).

```fitness-prediction
{"files": 49, "functions": 289, "tests": 387, "loc": 20426, "fn_lines_max": 65, "line_length_max": 100, "asserts": 466, "assert_density": 2.0223, "vacuous_asserts": 0, "usize_count": 44, "layer_violations": 0, "unregistered_files": 0, "unreferenced_files": 0, "parse_errors": 0, "allocation_sites": 3, "fuzz_tests": 6}
```

## 9. Out of scope

- No change to `tests/golden/gen/gdn_step.c`, `tests/golden/ops/gdn_step.bin`,
  `tests/golden/ops/README.md`, or any other golden file or generator: the golden is the input.
- Do not edit the six existing tests of `tests/golden/gdn_step_test.zig`, their `gdn_ulp_max`
  bound, or their printed diagnostics. Appending is the whole edit (§6 step 3).
- No ULP-bound comparison for the new tests. Bit-for-bit is measured to hold (Appendix D.3); a
  tolerance would be the weaker guard, and a bound copied from `gdn_ulp_max` is the classic
  self-satisfied limit.
- No fused path (`GGML_OP_GATED_DELTA_NET`), no `permute`/`reshape` nodes, no L2 norm of `q` and
  `k`, no convolution of `v`, no softplus/sigmoid gates: the task is the five operands in and the
  output plus the updated state out.
- No model wiring, no `src/model/` change, no `src/cli/` change, no `src/main.zig` change, no
  `Parameters` struct, no allocator parameter, no batching over tokens, no SIMD, no multi-head
  parallelism.
- No second op file and no new area. Do not add `src/ops/gdn.zig` or split the op into helpers.
- No whole-tree mutation run, and no new file under `factory/` other than the implementer's own
  round report.

## Appendix A: src/ops/delta_net.zig, the whole file as the scratch tree holds it (375 lines)

Measured with `zig fmt` already applied; paste it unchanged. `wc -l` of these bytes is 375 and `zig ast-check` accepts them.

```zig
//! The recurrent step of the DeltaNet linear attention: one token of the gated delta rule, the
//! graph `build_delta_net_autoregressive` builds node for node at
//! `src/models/delta-net-base.cpp:289-371` -- the same graph `tests/golden/gen/gdn_step.c` ran to
//! record `tests/golden/ops/gdn_step.bin`. One value head holds a `head_size` by `head_size` block
//! of state; a step decays that block by `exp(g)`, prices the correction `d` the new value needs
//! against its own key vector, adds the rank-one update `k * d` back into the block, and reads the
//! output `o` off the block after it. The block is the state the next token reads, so the step
//! writes it in place and allocates nothing: no tensor of the recorded graph survives the call,
//! and no cell of the block is written twice.
//!
//! The fold of the key heads is the model's own tiling, `src/models/qwen4exp.cpp:960-964`: value
//! head `h` reads key head `h % key_heads`, where `key_heads` is the number of `head_size`-element
//! vectors the caller's `q` holds. It is derived from that operand rather than handed over as a
//! count, because the count the model reads out of `qwen4exp.ssm.group_count` names the same
//! number: `tests/golden/ops/README.md` records the mapping as "value head h of the file reads key
//! head h mod 2", and the generator checks the repeat against it element for element.
//!
//! The arithmetic is the recorded graph's, and it is not the obvious f32 form. Both sums are
//! `ggml_sum_rows` over a whole dimension, which accumulates in `ggml_float`, and `ggml_float` is
//! `double` (`ggml/src/ggml-cpu/vec.h:15`, `ggml_vec_sum_f32` at :1495-1505): a sum narrows to f32
//! once, at the end. An f32 accumulator is a different answer -- over the two recorded cases it
//! moves 645 and 20 918 of the 99 072 recorded values -- so both sums here hold `f64`. `exp(g)` is
//! taken in f64 and narrowed once for the same reason: the graph's `ggml_exp`
//! (`delta-net-base.cpp:339`) is `expf`, and over the whole set of gates the generator can draw
//! (`g` is `-x/256` for `x` in `0..1023`) the f32 exponential Zig lowers `@exp` to differs from
//! that `expf` on 102 of the 1024 values, while the f64 `exp` narrowed to f32 agrees with it on
//! every one of them. A head's decay is therefore one f32 value, and every cell of its block is
//! multiplied by that same value, as the recorded `mul(s, exp(g))` (`:340`) multiplies its tensor.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// One token of the gated delta rule, over every value head at once, in place, no allocation.
///
/// `state` is the state before the step and, when the call returns, the state the next token
/// reads. It holds one `head_size` by `head_size` block per value head, head by head, and a cell
/// of a block sits at `row + column * head_size`: `column` is the dimension the output reads
/// (`o[column]`) and `row` is the dimension both sums run over -- the layout
/// `tests/golden/gdn_step_test.zig` measured of the recorded bytes, which is what
/// `ggml_sum_rows` (`ggml/src/ggml-cpu/ops.cpp:1479-1488`) reduces.
///
/// `q` and `k` hold `head_size` elements per key head, `v` holds `head_size` per value head, and
/// `g` and `beta` hold one gate each per value head: the shapes the views at
/// `src/models/qwen4exp.cpp:931,937,943,885,902` lay out for one token. Value head `h` reads key
/// head `h % (q.len / head_size)`, the tiling of `src/models/qwen4exp.cpp:960-964`.
///
/// `out` receives one f32 per element of `v`, in the same head-major order, and every one of them
/// is read from the state after the update, never before it: `:365-366` sums the block that
/// `:359-361` wrote.
///
/// `head_size` is the model's `qwen4exp.ssm.state_size`; it arrives as an argument because this
/// area sits below `model`, so the metadata field that holds it is the caller's to read. It is
/// guarded rather than asserted because the division and the fold below take it, so a 0 has to be
/// answered before any length is derived from it, and `q.len` shorter than one vector is answered
/// for the same reason: the fold has no divisor then. The remaining lengths are asserted, as
/// `conv1d` asserts its own: they are the tensor shapes the caller read out of the file.
pub fn recurrent_step(
    out: []f32,
    state: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g: []const f32,
    beta: []const f32,
    head_size: u32,
) !void {
    if (head_size == 0) return error.HeadSizeInvalid; // the division below takes it
    const head_elements: u64 = @intCast(head_size); // one head's worth of elements
    const key_heads: u64 = @divTrunc(@as(u64, q.len), head_elements); // whole vectors of `q`
    if (key_heads == 0) return error.NoKeyValueHeads; // the fold below takes it
    const value_heads: u64 = g.len; // one gate pair per value head
    assert(@as(u64, q.len) % head_elements == 0); // `q` holds whole key vectors
    assert(@as(u64, k.len) == q.len); // one key vector of `k` per key head, as for `q`
    assert(@as(u64, beta.len) == value_heads); // one beta per gate
    assert(@as(u64, v.len) == value_heads * head_elements); // one value per element of a head
    assert(@as(u64, out.len) == v.len); // one output value per value
    assert(@as(u64, state.len) == @as(u64, v.len) * head_elements); // a block per value head
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_size))); // delta-net-base.cpp:319

    for (0..value_heads) |head| {
        const block: u64 = head_elements * head_elements; // one head's cells
        const state_base: u64 = head * block; // its block, and no other head's
        const key_base: u64 = (head % key_heads) * head_elements; // the fold of the README
        const v_base: u64 = head * head_elements; // its `v`, and its place in `out`
        const decay: f32 = @floatCast(@exp(@as(f64, g[head]))); // :339, one f32 per head
        const b: f32 = beta[head]; // :350

        // One column at a time, because a column is the unit `d` prices: the decay, the update and
        // the output of a column read and write only that column's cells, so the two passes of the
        // recorded graph (`mul(s, exp(g))` at :340 and `add(s, mul(k, d))` at :359-361) fit into
        // one pass here with no cell written before its `dot` was taken, and no scratch cell.
        for (0..head_size) |column| {
            const column_elements: u64 = @intCast(column);
            const first: u64 = state_base + column_elements * head_elements; // the column's first
            var dot: f64 = 0; // sum_rows(mul(mul(s, exp(g)), k)) of :344-345
            for (0..head_size) |row| {
                const row_elements: u64 = @intCast(row);
                dot += @as(f64, state[first + row_elements] * decay * k[key_base + row_elements]);
            }
            const need: f32 = v[v_base + column_elements] - @as(f32, @floatCast(dot)); // :349
            const d: f32 = need * b; // :350
            var sum: f64 = 0; // sum_rows(mul(s, q)) of :365-366, over the block :361 wrote
            for (0..head_size) |row| {
                const row_elements: u64 = @intCast(row);
                const decayed: f32 = state[first + row_elements] * decay; // :340, the same f32
                const updated: f32 = decayed + k[key_base + row_elements] * d; // :359-361
                state[first + row_elements] = updated; // the state the next token reads
                sum += @as(f64, updated * (q[key_base + row_elements] * scale)); // :321, :366
            }
            out[v_base + column_elements] = @floatCast(sum); // the f64 sum narrows once, :366
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no sum of the fixtures below can produce: every value they hold is a small integer or a
/// product of one with `1/sqrt(2)`, so a slot still carrying this pattern (a quiet NaN) was never
/// written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the fixture every one-head case shares. `head_two` elements per head, so one
/// value head's block is two columns of two cells; `q_north` sends only row 0 of a column to `o`
/// and `k_east` sends only row 1 to the dot, so each of the four cells has its own effect.
const head_two: u32 = 2; // the fixture's `head_size`, in elements
const q_north: [2]f32 = .{ 1, 0 }; // scaled by `1/sqrt(2)` before it reaches `o`
const k_east: [2]f32 = .{ 0, 1 }; // the key vector the dot runs over
const v_pair: [2]f32 = .{ 5, -3 }; // the new value of each of the two columns
const beta_none: [1]f32 = .{0}; // one value head, and none of the update added
const gate_zero: [1]f32 = .{0}; // `exp(0)` is 1 exactly, so the decay moves nothing
const gate_minus_one: [1]f32 = .{-1}; // `exp(-1)` narrowed to one f32

test "beta of zero leaves the state decayed and adds nothing to it" {
    // The block is 1, 2, 3, 4: column 0 holds rows 1 and 2, column 1 rows 3 and 4. The gate is -1,
    // so the whole block is multiplied by `exp(-1)`, and `beta` of 0 prices an update of none.
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &gate_minus_one,
        &beta_none,
        head_two,
    );
    // The decay of a head is one f32 value and every cell of its block is multiplied by that same
    // value: these four bit patterns are 1, 2, 3 and 4 times that value.
    try expectEqual(@as(u32, 0x3EBC_5AB2), @as(u32, @bitCast(state[0]))); // 1 * exp(-1)
    try expectEqual(@as(u32, 0x3F3C_5AB2), @as(u32, @bitCast(state[1]))); // 2 * exp(-1)
    try expectEqual(@as(u32, 0x3F8D_4406), @as(u32, @bitCast(state[2]))); // 3 * exp(-1)
    try expectEqual(@as(u32, 0x3FBC_5AB2), @as(u32, @bitCast(state[3]))); // 4 * exp(-1)
    try expect(@as(u32, 0x3F80_0000) != @as(u32, @bitCast(state[0]))); // it came with 1
    // `o` is the sum over the decayed block of the scaled `q`, and `q` is 1, 0, so only row 0 of
    // each column reaches it: the two columns' decayed first cells, at `1/sqrt(2)`.
    try expectEqual(@as(u32, 0x3E85_2FC4), @as(u32, @bitCast(out[0]))); // (1 * exp(-1)) * scale
    try expectEqual(@as(u32, 0x3F47_C7A7), @as(u32, @bitCast(out[1]))); // (3 * exp(-1)) * scale
}

test "g of zero with beta of zero leaves the state exactly as it came" {
    // The same block and the same operands with the gate at 0: `exp(0)` is 1 exactly, so the decay
    // moves nothing, and `beta` of 0 adds nothing. Every cell keeps its own bit pattern.
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &gate_zero,
        &beta_none,
        head_two,
    );
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(state[0]))); // 1, unchanged
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(state[1]))); // 2, unchanged
    try expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(state[2]))); // 3, unchanged
    try expectEqual(@as(u32, 0x4080_0000), @as(u32, @bitCast(state[3]))); // 4, unchanged
    // An unchanged state is not a zero answer: `o` is still the sum over the block.
    try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(out[0]))); // 1 * (1/sqrt(2))
    try expectEqual(@as(u32, 0x4007_C3B6), @as(u32, @bitCast(out[1]))); // 3 * (1/sqrt(2))
}

test "a zero state and beta of zero answer zero and stay zero" {
    // A block of zeros with a gate of -2 and a beta of 0: the decay multiplies zeros and the
    // update adds none, so the state stays zero and `o`, read from the state after the update, is
    // zero as well.
    var state: [4]f32 = @splat(0);
    var out: [2]f32 = @splat(unwritten);
    const q_both: [2]f32 = .{ 1, -1 };
    const k_both: [2]f32 = .{ 1, -1 };
    const gate_minus_two: [1]f32 = .{-2};
    try recurrent_step(
        out[0..],
        state[0..],
        &q_both,
        &k_both,
        &v_pair,
        &gate_minus_two,
        &beta_none,
        head_two,
    );
    for (state) |cell| {
        // Zero, and positive zero at that: `-0.0` is a different bit pattern, and the sum of these
        // zeros has no reason to carry a sign.
        try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(cell)));
    }
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
}

test "value head h reads key head h mod key_heads" {
    // Four value heads of two by two, every block the same bytes, and two key heads in `q`: key
    // head 0 is the vector 1, 0 and key head 1 the vector 0, 1. The gates are 0 and the betas 0,
    // so the blocks are untouched and `o` says which key vector each head was dotted with.
    var state: [16]f32 = .{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    var out: [8]f32 = @splat(unwritten);
    const q_two_heads: [4]f32 = .{ 1, 0, 0, 1 };
    const k_all_rows: [4]f32 = .{ 1, 1, 1, 1 }; // every row of the dot, for both key heads
    const v_four: [8]f32 = .{ 5, 6, 5, 6, 7, 8, 7, 8 };
    const gates_four: [4]f32 = @splat(0);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_two_heads,
        &k_all_rows,
        &v_four,
        &gates_four,
        &gates_four,
        head_two,
    );
    // Heads 0 and 2 read key head 0, and heads 1 and 3 read key head 1, so each pair answers the
    // same thing bit for bit. A fold that divided instead of taking the remainder would pair head
    // 0 with head 1 and break the first of these.
    try expectEqual(@as(u32, @bitCast(out[0])), @as(u32, @bitCast(out[4]))); // head 0 and head 2
    try expectEqual(@as(u32, @bitCast(out[1])), @as(u32, @bitCast(out[5])));
    try expectEqual(@as(u32, @bitCast(out[2])), @as(u32, @bitCast(out[6]))); // head 1 and head 3
    try expectEqual(@as(u32, @bitCast(out[3])), @as(u32, @bitCast(out[7])));
    try expect(@as(u32, @bitCast(out[0])) != @as(u32, @bitCast(out[2]))); // the two key heads
    try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(out[0]))); // 1 * (1/sqrt(2))
    try expectEqual(@as(u32, 0x3FB5_04F3), @as(u32, @bitCast(out[2]))); // 2 * (1/sqrt(2))
    // The blocks were decayed by 1 and updated by none of `d`, so all sixteen cells are the bytes
    // they came with: which key head a value head reads never reaches the shape of the block.
    const came: [4]f32 = .{ 1, 2, 3, 4 };
    for (state, 0..) |cell, index| {
        try expectEqual(@as(u32, @bitCast(came[index % 4])), @as(u32, @bitCast(cell)));
    }
}

test "the update feeds the output, so o is read from the state after the step" {
    // Column 0 of the block is the rows 2 and 2, `k` is 1, 0 and `v` is 4, 0, so the dot prices 2
    // and `d` is (4 - 2) * 1 = 2: row 0 of that column gains `1 * 2` and row 1 nothing. The output
    // of the column is then the sum over the block the update wrote.
    var state: [4]f32 = .{ 2, 2, 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    const q_row_zero: [2]f32 = .{ 1, 0 };
    const k_row_zero: [2]f32 = .{ 1, 0 };
    const v_four_zero: [2]f32 = .{ 4, 0 };
    const beta_full: [1]f32 = .{1};
    try recurrent_step(
        out[0..],
        state[0..],
        &q_row_zero,
        &k_row_zero,
        &v_four_zero,
        &gate_zero,
        &beta_full,
        head_two,
    );
    try expectEqual(@as(f32, 4), state[0]); // 2 + 1 * 2, the rank-one update's own cell
    try expectEqual(@as(f32, 2), state[1]); // 2 + 0 * 2, `k`'s zero row adds nothing
    try expectEqual(@as(f32, 0), state[2]); // column 1: `v` is 0 there, so `d` is 0
    // 4 * (1/sqrt(2)), the sum over the block after the update -- and not the 2 * (1/sqrt(2)) the
    // block would give before it, whose bit pattern is the one below.
    try expectEqual(@as(u32, 0x4035_04F3), @as(u32, @bitCast(out[0])));
    try expect(@as(u32, 0x3FB5_04F3) != @as(u32, @bitCast(out[0]))); // the pre-update sum
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // the untouched column
}

test "a head size of 0 and a q with no whole vector are refused, and 1 answers" {
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    const zero_gates: [1]f32 = .{0};
    const no_vectors: [0]f32 = .{}; // no key vector at all, for `q` or for `k`
    const one_element: [1]f32 = .{1}; // one element, one short of the fixture's whole vector
    try expectError(error.HeadSizeInvalid, recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &zero_gates,
        &beta_none,
        0,
    ));
    // The same call with no `q` at all: the head size is fine and the fold has no divisor, so the
    // other guard answers it.
    try expectError(error.NoKeyValueHeads, recurrent_step(
        out[0..],
        state[0..],
        &no_vectors,
        &no_vectors,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ));
    // Both at once answers the earlier guard's error, which is what pins their order.
    try expectError(error.HeadSizeInvalid, recurrent_step(
        out[0..],
        state[0..],
        &no_vectors,
        &no_vectors,
        &v_pair,
        &zero_gates,
        &beta_none,
        0,
    ));
    // One element short of a whole key vector is the same refusal, not a partial vector: at
    // `head_size` 2 a `q` of one element prices no key head.
    try expectError(error.NoKeyValueHeads, recurrent_step(
        out[0..],
        state[0..],
        &one_element,
        &one_element,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ));
    // A refusal writes nothing: `out` still holds the pattern no sum can produce.
    for (out) |value| {
        try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }
    // The smallest legal shape, one element per head: the dot is 2 * 1, `d` is (5 - 2) * 0.5 = 1.5,
    // the cell becomes 2 * 1 + 1 * 1.5 = 3.5, and `o` is that cell at `1/sqrt(1)`, which is 1.
    var one_state: [1]f32 = .{2};
    var one_out: [1]f32 = @splat(unwritten);
    const one_value: [1]f32 = .{5};
    const half: [1]f32 = .{0.5};
    try recurrent_step(
        one_out[0..],
        one_state[0..],
        &one_element,
        &one_element,
        &one_value,
        &zero_gates,
        &half,
        1,
    );
    try expectEqual(@as(f32, 3.5), one_state[0]);
    try expectEqual(@as(f32, 3.5), one_out[0]);
    // An exhaustive switch: it compiles because `HeadSizeInvalid` and `NoKeyValueHeads` are the
    // only two members of the op's inferred error set, which is what the four refusals above and
    // this call agree on.
    recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ) catch |err| switch (err) {
        error.HeadSizeInvalid => {},
        error.NoKeyValueHeads => {},
    };
}
```

## Appendix B: the two edits to tests/golden/gdn_step_test.zig

Both blocks are the bytes the scratch tree holds after the change, taken with `sed -n` over that file, not retyped. The file goes from 600 to 724 lines.

### Appendix B.1: the import line, inserted after the base file's line 19 (`const sample = @import("sample.zig");`) (1 line)

```zig
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`
```

### Appendix B.2: the block appended after the base file's last line, line 600 -- the changed file's bytes 602..724 (123 lines)

The base's line 600 is the closing `}` of its last test; the block below starts with the blank line after it. `Check_after - wc -l (base) = 724 - 600 = 124 = 1 + 123`.

```zig

/// What no output of the op can produce: the operands of both cases are drawn values and small
/// integers, so a slot of `o` still carrying this pattern (a quiet NaN) was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the `case_index`th case's operands in the element order the op takes them,
/// written into the slices the caller owns: `q` and `k` of `key_elements` each, `v` of
/// `v_elements`, `g` and `beta` of `value_heads` each, and `state` of `state_elements`, the
/// starting state the input section holds.
fn operands_into(
    case_index: usize,
    q: []f32,
    k: []f32,
    v: []f32,
    g: []f32,
    beta: []f32,
    state: []f32,
) void {
    assert(q.len == key_elements and k.len == key_elements); // the byte map's two key operands
    assert(v.len == v_elements); // `v` follows them
    assert(g.len == value_heads and beta.len == value_heads); // the aux section's two gates
    assert(state.len == state_elements); // and the starting state after `v`
    for (0..key_elements) |index| {
        q[index] = input_at(case_index, index);
        k[index] = input_at(case_index, key_elements + index);
    }
    for (0..v_elements) |index| {
        v[index] = input_at(case_index, 2 * key_elements + index);
    }
    for (0..state_elements) |index| {
        state[index] = input_at(case_index, state_at + index);
    }
    for (0..value_heads) |head| {
        g[head] = aux_at(case_index, head); // `g` first in the aux section, then `beta`
        beta[head] = aux_at(case_index, value_heads + head);
    }
}

/// Test helper: how many of the `values.len` f32 values `values` hold differ, in bits, from the
/// `values.len` values the `case_index`th case's output section holds from element `first` on.
fn bits_differing(case_index: usize, first: usize, values: []const f32) u32 {
    assert(first + values.len <= output_elements); // inside that case's output section
    var apart: u32 = 0;
    for (values, 0..) |value, index| {
        const golden: u32 = @bitCast(output_at(case_index, first + index));
        if (golden != @as(u32, @bitCast(value))) apart += 1;
    }
    return apart;
}

test "the op of src/ops writes both cases' o and state bit for bit" {
    var q: [key_elements]f32 = undefined;
    var k: [key_elements]f32 = undefined;
    var v: [v_elements]f32 = undefined;
    var g: [value_heads]f32 = undefined;
    var beta: [value_heads]f32 = undefined;
    var state: [state_elements]f32 = undefined;
    var out: [v_elements]f32 = undefined;
    for (0..cases.len) |case_index| {
        operands_into(case_index, &q, &k, &v, &g, &beta, &state);
        // The fixture the fold is judged on: the two recorded key vectors of each operand differ,
        // so a step that read the other one cannot answer the same thing.
        assert(!std.mem.eql(f32, q[0..head_size], q[head_size..]));
        assert(!std.mem.eql(f32, k[0..head_size], k[head_size..]));
        assert(g[0] != g[1] and beta[0] != beta[1]); // six distinct gates, one pair per head
        @memset(&out, unwritten); // no output slot arrives with a value the op could answer
        const state_before: [state_elements]f32 = state;
        try ops.recurrent_step(out[0..], state[0..], &q, &k, &v, &g, &beta, head_size);
        var untouched: u32 = 0;
        for (out) |value| {
            if (@as(u32, @bitCast(value)) == 0xFFFF_FFFF) untouched += 1;
        }
        try expectEqual(@as(u32, 0), untouched); // every one of the 768 output slots was written
        // Not one of the 99 072 recorded values is a bit away from what the op answered: `o`
        // element by element, then the whole state section the op left in place.
        try expectEqual(@as(u32, 0), bits_differing(case_index, 0, &out));
        try expectEqual(@as(u32, 0), bits_differing(case_index, state_out_at, &state));
        // The step moved the state it was handed -- both cases carry non-zero gates, so the decay
        // alone moves every cell of a drawn block -- and it moved it in place, in the same buffer.
        if (case_index == 1) {
            var changed: u32 = 0;
            for (state, 0..) |cell, index| {
                if (@as(u32, @bitCast(cell)) != @as(u32, @bitCast(state_before[index]))) {
                    changed += 1;
                }
            }
            try expectEqual(@as(u32, state_elements), changed); // every cell decayed
        }
    }
}

test "the op reads its value head's own key head, and the swapped pair moves every output" {
    var q: [key_elements]f32 = undefined;
    var k: [key_elements]f32 = undefined;
    var v: [v_elements]f32 = undefined;
    var g: [value_heads]f32 = undefined;
    var beta: [value_heads]f32 = undefined;
    var state: [state_elements]f32 = undefined;
    var out: [v_elements]f32 = undefined;
    for (0..cases.len) |case_index| {
        operands_into(case_index, &q, &k, &v, &g, &beta, &state);
        // The same two key vectors, in the other order: the op derives `key_heads` from `q.len`,
        // so a swapped pair arrives as an operand of the same shape and value head `h` reaches
        // recorded key head `(h + 1) % 2`.
        const q_recorded: [key_elements]f32 = q;
        const k_recorded: [key_elements]f32 = k;
        for (0..key_heads) |head| {
            const other = (head + 1) % key_heads;
            const other_elements = other * head_size; // the swapped head's first element
            const q_head = q[head * head_size ..][0..head_size]; // this head's `q` vector
            const k_head = k[head * head_size ..][0..head_size]; // and its `k` vector
            @memcpy(q_head, q_recorded[other_elements..][0..head_size]);
            @memcpy(k_head, k_recorded[other_elements..][0..head_size]);
        }
        assert(std.mem.eql(f32, q[0..head_size], q_recorded[head_size..])); // the swap happened
        @memset(&out, unwritten);
        try ops.recurrent_step(out[0..], state[0..], &q, &k, &v, &g, &beta, head_size);
        // Every output value of both cases moves, and so does every cell of both state sections:
        // the fold is not a detail the answer rounds away.
        try expectEqual(@as(u32, v_elements), bits_differing(case_index, 0, &out));
        try expectEqual(@as(u32, state_elements), bits_differing(case_index, state_out_at, &state));
    }
}
```

## Appendix C: the wiring, `src/ops.zig` and `build.zig`

Both blocks are the bytes the scratch tree holds after the change, so the file contents are pasted,
not described. Neither file is otherwise touched, and `build.zig` keeps its 105 lines.

### Appendix C.1: src/ops.zig, the whole file after the change (49 lines)

Three lines added: the module import, the re-export, and the area test-block line. No other line of the file moves.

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

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

pub const matvec = matvec_module.matvec;
pub const mrope = rope_module.mrope;
pub const MropeParameters = rope_module.Parameters;
pub const route = router_module.route;
pub const conv1d = conv1d_module.conv1d;
pub const recurrent_step = delta_net_module.recurrent_step;

test {
    _ = @import("ops/rms_norm.zig");
    _ = @import("ops/swiglu.zig");
    _ = @import("ops/matvec.zig");
    _ = @import("ops/rope.zig");
    _ = @import("ops/router.zig");
    _ = @import("ops/conv1d.zig");
    _ = @import("ops/delta_net.zig");
}
```

### Appendix C.2: build.zig, the four last rows of the golden-module table after the change (4 lines)

The base file holds three `.takes_ops = false` rows, so the row to change is the one named by its root, and it is this one line: the base row is
`        .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = false },`
and it sits at `build.zig:87` of the base tree. Only the flag changes; `wc -l build.zig` stays 105.

```zig
        .{ .root = "tests/golden/mrope_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/router_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/conv1d_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = true },
```

## Appendix D: what was measured, and where

Everything below was printed by a command in the planning session. The scratch tree is a copy of the task base with Appendices A, B and C applied; it is not the worktree, and nothing outside it was built.

### Appendix D.1: `exp` and the scale, over every gate the generator can draw

`tests/golden/gen/gdn_step.c` draws a gate as `-((float) (rng_u64() & 0x3ffull) / 256.0f)`, so the set of gates is exactly `g = -(k/256)` for `k = 0..1023` -- 1 024 values, enumerated here, not sampled. Two programs print the bits: a C one (`expf` and `(float) exp((double) g)`) and a Zig one (`@exp(g)` with `g: f32`, and `@floatCast(@exp(@as(f64, g)))`). `diff` counts per pair:

```text
samples=1024
zig_f32_exp_vs_glibc_expf=100
zig_f64_exp_narrowed_vs_glibc_expf=0
zig_f32_exp_vs_(float)exp(double)=100
zig_f64_exp_narrowed_vs_(float)exp(double)=0
glibc_expf_vs_(float)exp(double)=0
scale C:   1.0f / sqrt((float) 128) and 1.0f / sqrtf((float) 128) -> scale 3db504f3 3db504f3
scale Zig: 1.0 / @sqrt(@as(f32, 128))                        -> scale 3db504f3
```

So the f32 of `@exp` on a f64 argument is the f32 `expf` gives, on every value the golden can hold, and the scale is the same f32 on both sides. §4 takes the f64 argument for that reason.

### Appendix D.2: the recorded bytes, two arithmetic variants

The scratch prototype read `tests/golden/ops/gdn_step.bin` and ran both cases twice: `mode 64` is this plan's arithmetic (f64 accumulators for the two row sums, narrowing once, and the f64 `exp`), `mode 32` is the same op in plain f32 (`@exp` on the f32 gate, f32 accumulators). `worst` is the largest ulp distance and `at` its element index in the 99 072-value output section.

```text
case 0 mode 64: differing 0 of 99072, worst 0 ulps at 0
case 0 mode 32: differing 645 of 99072, worst 8 ulps at 202
case 1 mode 64: differing 0 of 99072, worst 0 ulps at 0
case 1 mode 32: differing 20918 of 99072, worst 4096 ulps at 80049
```

Zero of 99 072 values differ, in both cases, so §7 items 7 and 8 compare bits and no ULP bound is written. The `mode 32` rows are the same numbers T-082's own re-derivation tests print (Check 5 of §6), which is the independent confirmation that f32 `exp` and f32 accumulation are what the recorded graph does not use.

### Appendix D.3: the checks and the fitness pass, on the scratch tree with the appendices applied

```text
wc -l src/ops/delta_net.zig          -> 375
wc -l src/ops.zig                    -> 49
wc -l tests/golden/gdn_step_test.zig -> 724
wc -l build.zig                      -> 105
grep -c 'takes_ops = true' build.zig -> 7
grep -c 'takes_ops = false' build.zig -> 3
grep -c '^test ' src/ops/delta_net.zig -> 6
grep -c '^test ' tests/golden/gdn_step_test.zig -> 14
zig fmt --check src build.zig -> exit 0
```

`zig build test` exits 0, and the log it writes still carries exactly the two T-082 diagnostics of §6 step 5 -- the new tests add failures to nothing and change those numbers in nothing. `FITNESS_FUZZ_LIMIT=300 fitness/run.sh <scratch> <out>` exits 0 with every gate `pass` except the advisory `explicit-int-sizes`, and the analyzer reports `vacuous_asserts 0`, `layer_violations 0`, `unregistered_files 0`, `unreferenced_files 0`, `parse_errors 0`. The rows that move:

```text
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0223214285714284 | >= 2 | 2 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 387 | no_decrease - | 379 | yes | pass |
| explicit-int-sizes | usize_count | 44 | no_increase - | 41 | no | warn |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| size | loc | 20426 | track - | 19923 | no | pass |
```

The mutation rows came back empty in that run (`mutation_ok` is `null` in its json): the scratch copy has no git base for the pass to diff against, so this plan claims no mutant count. §7 names the input that kills each weakening instead.
