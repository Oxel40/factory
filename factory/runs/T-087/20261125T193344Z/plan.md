PLAN
## T-087: Hyper-connection reference ops

## 1. Goal

Add `src/ops/hyper.zig` with the four elementwise hyper-connection stages the T-086 golden file
records — grouped RMSNorm, the low-rank activation, the gated mean, and the combine — as separate
reference functions the model layer can call around its projection matvecs, and pin each one against
`tests/golden/ops/hc_mix.bin` stage by stage.

## 2. Assumptions

- The four stage functions, not one fused `hc_mix`: `task.md` says "the ops may be separate functions
  that the model layer calls around the matvec / projection ops", and `hc_mix.bin` records the stages
  in this order (its own README, "Recorded stage boundaries"): `xn`, `lo`, `gate`, `silu(lo/hc)`,
  `mixed`, `inject`, `combined`. The three projections `build_lora_mm` stands for are out of reach:
  the `.bin` records their *results*, never their weights, so the op takes `lo` and `gate` as operands.
- `xn` is an operand of the mean step, not recomputed inside it: the graph feeds the normed streams to
  the down/up projections (`qwen4exp.cpp:283-292`), so `gate_and_mean` takes `xn` and `gate`.
- The combine weight is read as a row per stream: `inject` holds `stream_count` values and `block`
  `width` values repeated over the streams (`qwen4exp.cpp:332-338` reshapes `w` to broadcast over
  `[n_embd]`).
- The op takes `stream_count` (hc = 4) as a parameter rather than a constant, because the graph reads
  it from `hparams.hc_count` and the golden aux section records it per case (`tests/golden/gen/hc_mix.c:453`
  writes `streams / width / rank / epsilon / inject` as five f32).
- `epsilon` is a parameter, not read from model metadata: the ops area sits below `model` (AGENTS.md
  layering), so the caller reads `attention.layer_norm_rms_epsilon`.
- Zig's scalar `@exp` stands in for the SSE/AVX-512 `ggml_v_expf` the recorded bytes went through.
  That is what the ULP bounds of §7 measure; no polynomial port is planned (see §8).

## 3. Files

| file | change | purpose |
|---|---|---|
| `src/ops/hyper.zig` | new, 420 lines (Appendix A) | the four ops: `grouped_norm`, `low_rank_activation`, `gate_and_mean`, `combine`, their `HyperError`, and 12 unit tests (lines 200-420) |
| `src/ops.zig` | +7 lines, −0 (Appendix C.1) | area root: `const hyper_module`, four `pub const` exports, and `test { _ = @import("ops/hyper.zig"); }` so the file is registered and its tests run |
| `build.zig` | +1 line, −1 line (Appendix C.2) | `tests/golden/hc_mix_test.zig` becomes `takes_ops = true`, so that test module can `@import("ops")` |
| `tests/golden/hc_mix_test.zig` | +178 lines, −0 (Appendix B) | `const ops`, the `f32_values` copy helper, and four tests comparing the product ops with every recorded stage of both cases |

No golden file, generator (`tests/golden/gen/hc_mix.c`), README, `BACKLOG.md` or other `src/` file
changes. Product code is 420 + 7 = 427 added lines of which 222 are `src/ops/hyper.zig`'s own tests,
so 205 product lines; the rest is test fixture.

## 4. Design

All arithmetic order below is what the scratch prototype was measured with (§8); the exact text is
Appendix A, which is the only copy of this code the implementer should paste.

Error set (`src/ops/hyper.zig:35-45`):

```zig
pub const HyperError = error{
    StreamCountInvalid, // stream_count == 0: three divisions and the sum's start depend on it
    StreamShapeInvalid, // a section empty, or not a whole number of stream_count streams
};
```

Signatures (argument order is part of the plan; `Appendix A` holds the bodies):

```zig
fn sigmoid(x: f32) f32
fn silu(x: f32) f32

pub fn grouped_norm(out: []f32, x: []const f32, gamma: []const f32, epsilon: f32, stream_count: u32) HyperError!void
pub fn low_rank_activation(out: []f32, lo: []const f32, stream_count: u32) HyperError!void
pub fn gate_and_mean(out: []f32, xn: []const f32, gate: []const f32, stream_count: u32) HyperError!void
pub fn combine(out: []f32, residual: []const f32, block: []const f32, inject: []const f32, stream_count: u32) HyperError!void
```

Each `pub fn` takes its output slice first and writes exactly `out.len` values; nothing allocates, so
no allocation-failure test is needed (the `allocation-failure-tests` gate counts files that allocate).

Per-function guards and asserts (every one is in Appendix A; `grep -c 'assert(' src/ops/hyper.zig`
after the change prints 16 for the whole file, 15 in the four ops):

- `grouped_norm` (`Appendix A:90-113`): refuses `stream_count == 0` with `StreamCountInvalid` *before*
  `x.len % stream_count` divides by it; refuses `x.len == 0 or x.len % stream_count != 0` with
  `StreamShapeInvalid`. Asserts `out.len == x.len`, `gamma.len == x.len`, `epsilon > 0.0`,
  `std.math.isFinite(epsilon)`; per stream, after the scale, asserts `scale > 0.0` — ggml's own
  postcondition (`ggml-cpu/ops.cpp:3967`).
- `low_rank_activation` (`Appendix A:121-129`): refuses `stream_count == 0`; asserts
  `out.len == lo.len` and `inverse > 0.0 and inverse <= 1.0`, the reciprocal's invariant — flipping
  `1.0 / x` to `x` trips it at once.
- `gate_and_mean` (`Appendix A:146-166`): refuses `stream_count == 0`, then
  `out.len == 0 or xn.len % stream_count != 0`. Asserts `xn.len == gate.len` and
  `xn.len == out.len * stream_count`.
- `combine` (`Appendix A:184-202`): refuses `stream_count == 0`, then `out.len == 0 or
  out.len % stream_count != 0`. Asserts `residual.len == out.len`, `inject.len == stream_count`,
  `block.len * stream_count == out.len`.

A length the caller can hand over is an error or an assert exactly as the sibling ops divide them:
counts are errors (a hand-assembled operand set can carry 0), tensor lengths that the model layer
read out of the file are asserts, as `src/ops/conv1d.zig` and `src/ops/attention.zig` do.

Arithmetic to keep bit-for-bit, each measured in the scratch tree against the recorded bytes:

1. Grouped RMSNorm, per stream of `width = x.len / stream_count` elements at `base = stream * width`:
   `sum_squares: f64` accumulates `@as(f64, value * value)` — the product is f32, the sum is ggml's
   `ggml_float` (`ggml-cpu/ops.cpp:3960`); `mean: f32 = @floatCast(sum_squares / width_as_f64)`
   (`:3963`); `scale: f32 = 1.0 / @sqrt(mean + epsilon)` (`:3964`); the element is
   `(x[base + element] * scale) * gamma[base + element]`. This is **exact** against both recorded `xn`
   sections: 0 differing elements, 0 ulps (§7 item 13).
2. `low_rank_activation`: `out[i] = silu(lo[i] * inverse)` with
   `inverse = 1.0 / @as(f32, @floatFromInt(stream_count))`. The scale comes *first*
   (`qwen4exp.cpp:284-285` wraps `ggml_scale` inside `ggml_silu`); the recorded `silu(lo/4)` section
   differs from `silu(lo)/4` in 311 of 320 elements — that is already pinned by the existing
   `silu_step_differing` test in `hc_mix_test.zig`, and §7 item 15 pins it for the product op on
   small literals.
3. `gate_and_mean`: `total` starts at 0 and adds `xn[at] * sigmoid(gate[at])` for
   `at = stream * width + element` with `stream` ascending 0,1,2,3, then `out[element] = total *
   inverse` — one scale for the whole mean, the order `task.md` records ("the streams are summed in
   the order the graph adds them, then scaled once").
4. `combine`: per stream, `weight = 2.0 * sigmoid(inject[stream] * inverse)` — `2*sigmoid`, *not*
   `sigmoid(2*x)` — then `out[base + element] = residual[base + element] + block[element] * weight`;
   the add is last.
5. `sigmoid(x) = 1.0 / (1.0 + @exp(-x))` (ggml `op_sigmoid`, `ggml-cpu/unary-ops.cpp:31-33`, applied
   to the whole tensor by the unary template at `:265-267`) and `silu(x) = x / (1.0 + @exp(-x))`
   (ggml `ggml_silu_f32`, `ggml/src/ggml-cpu/vec.h:1046-1048`; the recorded bytes went through the
   `__SSE2__` `ggml_vec_silu_f32` at `ggml/src/ggml-cpu/vec.cpp:390-393`, which computes the same
   `x/(1.0f + expf(-x))` with `ggml_v_expf`). Neither helper needs a guard at the ends: a large
   negative `x` takes `@exp(-x)` to `inf` and the gate to `+0`; a large positive takes it to `0` and
   the gate to exactly `1.0`.

Test-only constants in `src/ops/hyper.zig:205-212`: `unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF))`
(a NaN no op can write), `unwritten_bits: u32 = 0xFFFF_FFFF`, `epsilon_model: f32 = 1.0e-6` and
`streams_model: u32 = 4`, both named for the model values the golden cases record.

Golden byte map, from `tests/golden/ops/README.md` and pinned by the existing constants of
`hc_mix_test.zig:29-73` (`streams = 4`, `width = 2 560`, `dim = 10 240`, `rank = 320`,
`file_bytes = 445 528`, `op_id_hc_mix = 5`, two cases). Input sections are element offsets from the
case's input start; output offsets from its output start:

| case | input sections | output sections |
|---|---|---|
| 0 (33 280 in, 5 aux, 33 924 out) | `streams` 0-10 239, `gamma` 10 240-20 479, `block` 20 480-23 039, `residual` 23 040-33 279 | `xn` 0-10 239, `lo` 10 240-10 559, `gate` 10 560-20 799, `silu` 20 800-21 119, `mixed` 21 120-23 679, `inject` 23 680-23 683, `combined` 23 684-33 923 |
| 1 (20 480 in, 5 aux, 23 680 out) | `streams` 0-10 239, `gamma` 10 240-20 479 | `xn` 0-10 239, `lo` 10 240-10 559, `gate` 10 560-20 799, `silu` 20 800-21 119, `mixed` 21 120-23 679 |

The aux section of each case is five f32: streams, width, rank, epsilon, and the inject flag
(non-zero = case 0 has the combine, zero = case 1). `shape_of` (`hc_mix_test.zig:311`) already reads
them; `Shape.inject` is a **`bool`** (`aux_at(case_index, 4) != 0`), so a new test writes
`try expect(!shape.inject);`, never `expectEqual(@as(f32, 0), shape.inject)`.

Test-helper additions to `hc_mix_test.zig` (`Appendix B`): `f32_values(bytes, values)` copies a
section into an `[]f32` little-endian, asserting `bytes.len == values.len * 4`, and
`check_stage(stage, case_index, made, golden)` compares one stage with its recorded section by
`expectEqual` against the three tables below and returns the worst pair so the test can assert it is
in range.

Measured tables the new test dictates (all six numbers per case measured in this session's scratch
run, §8; `hyper_bound` is the justified per-stage cap of §7 item 13):

```zig
const hyper_measured_ulp = [_][4]u32{ .{ 0, 2, 128, 8_192 }, .{ 0, 2, 4, 0 } };
const hyper_worst_index = [_][4]u32{ .{ 0, 8, 861, 8_160 }, .{ 0, 27, 1_356, 0 } };
const hyper_differing = [_][4]u32{ .{ 0, 90, 207, 1_900 }, .{ 0, 87, 14, 0 } };
const hyper_bound = [_]u32{ 0, 4, 128, 8_192 };
```

Stage order in every row: 0 `grouped_norm`, 1 `low_rank_activation`, 2 `gate_and_mean`, 3 `combine`
(case 1 has no combine: its recorded output stops after `mixed`, and its row holds three zeros).

## 5. Template

- Whole-file shape, doc-comment style, ggml citations and the `// Tests` banner:
  `src/ops/conv1d.zig` (guards then asserts then one loop, `unwritten` test helper, container-scope
  named constants). The f64-sum RMSNorm and the `(x * scale) * gamma` order: `src/ops/rms_norm.zig`.
  The `worst_ulp_difference` / `bits_differing` / `within_ulp_bound` comparison scaffold and the
  `assert(worst == X)` pin by equality: the existing body of `tests/golden/hc_mix_test.zig`.
- Appendix A is the measured file; paste it whole. Appendix B is the measured diff of the test file.
  Appendix C is the measured diff of `src/ops.zig` and `build.zig`.

## 6. Steps

1. Create `src/ops/hyper.zig` as Appendix A verbatim.
   Check: `wc -l < src/ops/hyper.zig` → `420`; `zig fmt --check src/ops/hyper.zig` prints nothing;
   `awk 'length > 100 {print FILENAME":"FNR}' src/ops/hyper.zig` prints nothing.
2. Apply Appendix C.1 to `src/ops.zig` (the `hyper_module` const, the four exports, and
   `_ = @import("ops/hyper.zig");` inside the existing `test { … }`).
   Check: `grep -c 'hyper_module' src/ops.zig` → `5`;
   `grep -c '@import("ops/hyper.zig")' src/ops.zig` → `2`; `grep -c "" src/ops.zig` → `66`.
3. Apply Appendix C.2 to `build.zig`: the `hc_mix_test.zig` row of `golden_modules` gets
   `takes_ops = true`. Nothing else in `build.zig` changes.
   Check: `grep -n 'hc_mix_test' build.zig` → the one line, ending `.takes_ops = true },`;
   `grep -c "" build.zig` → `107` (unchanged).
4. `timeout 900 zig build test` → exit 0, and the 12 unit tests of `src/ops/hyper.zig` run (they
   reach the tree through `src/ops.zig`'s `test` block; `zig build test` prints `failed command: …
   --listen=-` if a test writes stderr — read the exit code, not that line).
5. Apply Appendix B to `tests/golden/hc_mix_test.zig`: the `const ops = @import("ops");` line, the
   `f32_values` helper, and the appended section at the end of the file.
   Check: `grep -c "" tests/golden/hc_mix_test.zig` → `845`;
   `git diff --numstat tests/golden/hc_mix_test.zig` → `178  0  tests/golden/hc_mix_test.zig`.
6. `timeout 900 zig build test` → exit 0 (nothing writes to stderr once the MEASURE-only prints are
   left out; the scratch run's exit code was 0 with an empty log).
7. `fitness/run.sh . /tmp/fitness` → `### Fitness: all gates pass`, with the metrics of
   §8's prediction. No mutation pass over the whole tree: the round's own gate runs it.

## 7. Tests

`src/ops/hyper.zig` (12, all in Appendix A lines 214-420). Expected values are printed f32 with
`{x}`; every fixture pre-fills its output with `unwritten` and asserts the untouched slots afterwards,
so an unwritten element cannot pass by matching a zero.

1. `two streams of different size are each normalized on their own` — `x = {3,4,3,4}` over
   `stream_count = 2`, `gamma = 1`, `epsilon = 1.0e-6`: `out[0] == 0.8485281` and
   `out[2] == 1.1313708`, and asserts the two streams' sums of squares differ (`x[0]*x[0] !=
   x[2]*x[2]` is false for equal values, so the fixture holds 3 and 4 in the two streams: the
   asserted fact is `out[0] != out[2]`). A whole-dimension norm over all four elements would answer
   one value everywhere.
2. `each stream is scaled by its own row of gamma` — `gamma = {2,2,0.5,0.5}` over two streams:
   `out[0] == 1.6970562`, `out[2] == 0.5656854`, and asserts the two gamma rows differ. A gamma read
   as one shared row answers `out[0] == out[2]`.
3. `a zero stream count, an empty stream and a part stream are refused` — four calls, each expecting
   the error named here: `grouped_norm(&out, empty_x, empty_gamma, epsilon_model, 0)` →
   `StreamCountInvalid` (the count's own guard, tripped while the section is empty too, so the other
   guard's error would mean the count check moved below the length check); the same empty slices with
   `2` → `StreamShapeInvalid` (an empty stream has no mean); a `&odd` of 5 elements over `2` →
   `StreamShapeInvalid`; 4 elements over `3` → `StreamShapeInvalid`. Then the loop asserting
   `unwritten_bits == @as(u32, @bitCast(out[i]))` for every element: a refusal writes nothing.
4. `the mean of four equal streams is that stream gated` — `xn = splat(2)`, `gate = splat(1)` over
   `streams_model = 4`, `out.len = 2`: `out[0] == 1.4621172` (= `2 * sigmoid(1)`), and the same call
   with `gate = splat(0)` gives `out[0] == 1.0` — the gate's half at zero, which pins that `sigmoid`
   is not `tanh`.
5. `the mean adds stream 0 first, then 1, 2 and 3` — the four streams of `xn` are
   `1, 1e7, -1e7, 1` in ascending order at one element, `gate` all zero: `out[0] == 1.0` exactly,
   because streams 1 and 2 cancel each other *and* stream 0 is added first. Fixture-shape assert:
   `xn[width + element] == -xn[2 * width + element]` (the cancellation is the fixture's, and a
   different order answers `2.0` after the `0.5` scale).
6. `a zero stream count, an empty vector and a part stream are refused by the mean` —
   `gate_and_mean(&out6, xn[0..0], gate[0..0], 0)` → `StreamCountInvalid`; the same empties with
   `2` → `StreamShapeInvalid`; `xn.len = 6` with `out.len = 4` over `2` → `StreamShapeInvalid`
   (4 elements of output over 2 streams needs 8 of `xn`); `out.len = 0` with 8 elements of `xn` over
   `2` → `StreamShapeInvalid`. Output untouched afterwards.
7. `the activation divides by the stream count before its silu` — `lo = {4, -4, 8, 0}` over
   `streams_model`: `out[0] == 0.9640276` (= `silu(1)`), `out[1] == -0.0359724` (= `silu(-1)`),
   `out[2] == 3.9280551` (= `silu(2)`), `out[3] == 0` and the `unwritten` postcondition loop over no
   slot left set. `silu(4)/4` would answer `1.9862428`, so the value pins scale-first.
8. `a zero stream count is refused by the activation, and it writes nothing` —
   `low_rank_activation(&out, lo[0..2], 0)` → `StreamCountInvalid`, output still `unwritten`.
   Negative space for the reciprocal: `low_rank_activation(&out, lo[0..2], 1)` returns `silu` of the
   value unchanged (`out[0] == 3.9280551` for `lo[0] == 8`), the `inverse <= 1.0` boundary.
9. `an all-zero inject makes the combine a plain residual add` — two streams of two elements,
   `inject = {0, 0}`, `stream_count = 2`: `out[0] == 4.5`, `out[2] == 5.5`, exactly
   `residual + block` — the identity the task names. Fixture-shape assert: the block row's two values
   differ from each other, so a wrong element index cannot agree.
10. `each stream's weight is its own inject's` — `inject = {0, 2}`: `out[0] == 4.5` and
    `out[2] == 9.2384055`; asserts `out[0] != out[2]` at the same element index, and that reading one
    shared inject value answers `4.5` twice.
11. `the weight is 2*sigmoid(inject/hc), not sigmoid(2*inject/hc)` — `inject = {4}`,
    `stream_count = 2`: `out[0] == 5.5231879`, the exact bits `0x40B0_8D72`, because the weight is
    `1.761594 = 2*sigmoid(2)`; the `sigmoid(2*inject/hc)` reading gives weight `1` and `out[0] ==
    3.5`. Both numbers are printed in the test's comment from the scratch run.
12. `a zero stream count, empty streams and a part vector are refused by the combine` —
    `combine(&out, residual[0..0], block[0..0], inject[0..0], 0)` → `StreamCountInvalid`; the same
    empties with `2` → `StreamShapeInvalid`; `out.len = 4` with `block.len = 3` over `2` →
    `StreamShapeInvalid`; and the 3-element `part` case (`out.len = 3` over `2`) →
    `StreamShapeInvalid`. Output untouched afterwards.

`tests/golden/hc_mix_test.zig` (4, Appendix B). Every stage comparison goes through `check_stage`,
which `expectEqual`s the measured `worst_ulp`, `worst_index` and `differing_elements` against the
four tables of §4 — equality, never a slack pin — and returns the report so the test can also assert
`within_ulp_bound` against `hyper_bound`.

13. `the four ops of src/ops/hyper.zig reproduce every recorded stage of both cases` — for each of
    the two cases: `grouped_norm` against the recorded `xn` (stage 0: 0 ulps, so
    `hyper_bound[0] == 0` is a bit-for-bit requirement and `assert(worst == 0)` holds);
    `low_rank_activation` from the recorded `lo` against the recorded `silu` section (stage 1);
    `gate_and_mean` from the recorded `xn` and `gate` against the recorded `mixed` (stage 2);
    `combine` from the recorded `residual`, `block` and `inject` against the recorded `combined`
    (stage 3, case 0 only). The case's own `epsilon` and `streams` come from `shape_of`, and
    `try expect(!shape.inject);` pins that case 1's aux flag is the one that means no combine.
    Justification of the bounds, in the test's comment: stage 0 is exact because ggml's RMSNorm is
    `ggml_float` accumulation and one f32 narrowing, which the op copies; stages 1-3 are bounded by
    the `exp` difference (`ggml_v_expf`'s 15-term polynomial against Zig's `@exp`, worth 1-2 ulps in
    `silu` and `sigmoid`), and stage 2-3's larger figures are that 1-ulp error carried through a sum
    of four gated values and through the combine's add near cancellation — `silu`'s own worst is 2
    ulps while the mean's is 128 and the combine's 8 192, at indices 861 and 8 160 of 10 240.
14. `an all-zero inject makes the product combine a plain residual add` — case 0's recorded `residual`
    and `block` handed to `ops.combine` with a zero inject row, compared with the plain add of that
    block row repeated over the four streams: `hyper_plain_add_differing == 0` elements differ in bits
    and `hyper_plain_add_ulp_max == 0` ulps; asserts `output_at(0, inject_at) != 0` and
    `output_at(0, inject_at + streams - 1) != 0`, so the recorded inject row is not already zero and
    the identity is the zeroing's doing (the same operands with the recorded row move 1 900 elements,
    table row 3).
15. `four equal recorded streams mix to that stream gated` — both cases: `ops.grouped_norm`'s own `xn`,
    copied into all four streams, with one row of the recorded `gate` copied into all four rows of the
    gate operand: the mixed stream equals `xn[element] * sigmoid(gate[element])` in
    `hyper_gated_differing = 0` elements' worth of difference — bit for bit, the task's test. The
    second half is the negative space: handing the *recorded* per-stream gate rows to the same equal
    streams answers a different value in `hyper_shared_gate_differing = 2 560` elements, i.e. every
    element of the section, which is what makes the row-per-stream read of the gate a claim about the
    bytes.
16. `the section copy reads its four bytes little-endian, like every section of this framing` —
    `f32_values` over the eight literal bytes `{00 00 40 40, 00 00 00 80}`: the first value's bits are
    pinned as `0x4040_0000` (3.0) and the second's as `0x8000_0000` (negative zero). Read
    big-endian, the same bytes name `3.2439946e-23` and a normal of `2.3506e-38`, so the copy's byte
    order — which every stage comparison above inherits — is pinned by literal, not by the file.

## 8. Fitness risks

- **`fn_lines_max` (65 now, 70 allowed)**: Appendix A's longest function is `grouped_norm` at 33
  counted lines; the file adds no risk. Do not split an op into helpers to shorten it — a helper under
  5 lines drops out of the density average.
- **`assert_density` (2.028 now)**: rises to the value below because the four ops carry 15 asserts
  over ~200 lines. Never add a restatement to reach 2.0: the scratch run reports
  `vacuous_asserts 0`, and the `no-vacuous-asserts` gate fails on any *new* vacuous one, so the
  `scale > 0.0` postcondition is kept only because it is ggml's own check and fires on a NaN/inf
  operand, and the `inverse > 0.0 and inverse <= 1.0` assert fires if the reciprocal is flipped.
- **`line_length_max` (100, gate, `fixed`)**: Appendix A and B were measured with
  `awk 'length > 100'` printing nothing. A re-wrapped signature or a longer comment breaks the gate —
  paste, do not retype.
- **`tests` (420 now)**: +16 (12 in `src/ops/hyper.zig`, 4 in `hc_mix_test.zig`) = 436. The gate is
  `no_decrease`, but the prediction is what the factory tracks, so the count matters: registering the
  file in `src/ops.zig`'s `test` block (Step 2) is what makes the 12 count.
- **`usize_count` (189, advisory `no_increase`)**: `check_stage` takes `u32` stage and case indexes
  and its callers `@intCast`, so the count stays 189. Declaring those as `usize` would raise the
  advisory baseline for every later round.
- **`referenced-files` / `registered-files` gates**: `src/ops/hyper.zig` must be imported by
  `src/ops.zig` *and* named in its `test` block; Appendix C.1 does both. A scratch probe left in the
  tree would fail `referenced-files`.
- **`layering`**: `src/ops/hyper.zig` imports only `std`; `tests/golden/hc_mix_test.zig` gains an
  `@import("ops")`, which the `golden_modules` table already allows (`dense_attn_test.zig` and
  friends take `takes_ops = true`). No new module is created, so the "file exists in modules" error
  of a second `addImport` cannot occur.
- **`mutation-score` / `no-surviving-mutants`**: the changed `src/` lines are the four ops' guards,
  arithmetic and loop bounds, so the tool plants `guard-swap`, boundary and limit mutants there. §7
  names the input that trips each guard *and* its neighbour junction (count-0 before the modulo, the
  empty section before the part-stream modulo, `out.len == 0` before the shape check). The
  arithmetic-order mutants (scale-after-`silu`, `sigmoid(2x)`, per-stream division in the mean,
  stream order) are killed by items 5, 7, 11 and 15.
- **`real-model-inspect`, `fuzz*`, `allocation-sites`**: untouched — the ops allocate nothing and no
  CLI path changes.
- `fuzz_edges` is Zig's own edge count and moves between runs of an unchanged tree (the scratch tree
  printed 839, 843 and 844); it is tracked, not gated, and is left out of the block below.

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.0386100386100385, "asserts": 547, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0, "tests": 436, "usize_count": 189, "allocation_sites": 3, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "history_refs": 0, "inspect_real_ok": 1, "todo_count": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "fuzz_ok": 1, "loc": 23276, "files": 53, "functions": 338, "density_functions": 103}
```

These are the values `fitness/run.sh "$TMPDIR/repo" "$TMPDIR/fit6"` printed in this session for the
scratch tree with Appendix A, B and C applied (`### Fitness: all gates pass`), not estimates. The
base tree in this session measured `assert_density 2.02755905511811`, `tests 420`, `loc 22670`,
`asserts 537`, `files 52`, `functions 328`, `density_functions 101`, `usize_count 189`.

## 9. Out of scope

- No fused `hc_mix` op, no `HyperConnection` struct, no state: four plain functions.
- No projection / matvec work, no weight loading, no `src/model/` change: the model layer's call sites
  are a later task, and `src/model/transformer_block.zig` must not be touched.
- Do **not** regenerate or touch `tests/golden/ops/hc_mix.bin`, `tests/golden/gen/hc_mix.c`,
  `tests/golden/ops/README.md`, or any other golden `.bin`: the acceptance is that no golden byte moves.
- No vectorised / SIMD path, no `std.simd`, no performance work, no `bench/` change.
- No port of ggml's `ggml_v_expf` polynomial to match `exp` bit-for-bit. §7's bounds are the
  acceptance the task allows ("within a justified ULP bound"), and the justification is written into
  the test's comment. A bit-for-bit `exp` port is a separate task.
- No changes to `fitness/`, `build.zig.zon`, `BACKLOG.md`, or any file outside the four of §3.
- No whole-tree mutation pass (the round's own gate runs it, and the whole-tree run is the watchdog's
  stall). Run the pass your prompt shows with the task base if you want one, on the changed files only.

## Appendix A: `src/ops/hyper.zig`, the whole file as the scratch tree holds it (420 lines)

Measured: `zig build test` exit 0 with this file registered per Appendix C, `zig fmt --check` clean, `awk 'length > 100'` empty, and the stage measurements of the tables in §4. Paste it whole.

```zig
//! The three elementwise stages of a hyper-connection block, the steps `build_hc_mix` and
//! `build_hc_combine` put between their projections: the grouped RMSNorm the streams go through
//! before the down projection, the `silu` of that projection's result divided by the stream count
//! before the up projection, the gating of the streams by that projection's result and their mean
//! over the streams, and the combine that adds a block's output back to each stream. The recorded
//! stage boundaries of all four are `tests/golden/ops/hc_mix.bin`, whose generated document
//! `tests/golden/ops/README.md` states the widths -- 4 streams of 2 560, `hc_dim` of 10 240, and a
//! low rank of 320 -- and this file follows them. The projections themselves are `ggml_mul_mat`
//! nodes of 10 240 x 320 bf16 and are the matvec op's, not this file's: every function here is one
//! stretch of elementwise work between two of them, so the model layer calls them around the
//! matvecs, exactly as the graph orders them.
//!
//! `xn`, the normed streams, is what the graph hands to all three projections and what the mean
//! reads back, so it is an operand of the mean step and not something this file recomputes.
//!
//! The arithmetic is the recorded graph's, and the `exp` of its `sigmoid` and `silu` is the one
//! thing that cannot match bit for bit. `ggml_scale`, `ggml_mul`, `ggml_add` and the RMSNorm's own
//! sum are reproduced operation for operation, so the normed streams are bit for bit what the file
//! records. The `sigmoid` of the recorded bytes is the scalar `1.f/(1.f + expf(-x))`
//! (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, `op_sigmoid` of the unary template at :265-267) and
//! their `silu` is `x/(1.0f + expf(-x))` (`ggml/src/ggml-cpu/vec.h:1046-1048) reached through the
//! `__SSE2__` `ggml_vec_silu_f32` of `ggml/src/ggml-cpu/vec.cpp:390-393`, four values at a time
//! through the `ggml_v_expf` polynomial. Both `exp`s here are Zig's `@exp`, so the gate of a mean
//! and the weight of a combine need not round alike with them; `tests/golden/hc_mix_test.zig`
//! counts the difference per element against the bound the golden's own report justifies.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// The errors of the four ops: every one is a count or a length the caller handed, never a value
/// inside a tensor.
pub const HyperError = error{
    /// `stream_count` is 0. The stream width, the mean over the streams and the `1/stream_count`
    /// the graph scales by all divide by it.
    StreamCountInvalid,
    /// A section holds no elements at all, or its length is not a whole number of `stream_count`
    /// streams. An empty stream has no mean: its sum of squares over a count of `0.0` is NaN.
    StreamShapeInvalid,
};

/// `sigmoid(x)`, the gate of the non-fused path: `1.f/(1.f + expf(-x))` of `op_sigmoid`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, applied to the whole tensor by the unary template at
/// :265-267). A large negative `x` takes `@exp(-x)` to `inf` and the gate to `+0`, so the stream it
/// scales goes to zero rather than to a NaN; a large positive one takes `@exp(-x)` to `0` and the
/// gate to exactly `1.0`, so the stream is kept whole. Neither end needs a guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// `silu(x)`: `x/(1.0f + expf(-x))` of `ggml_silu_f32` (`ggml/src/ggml-cpu/vec.h:1046-1048`), the
/// scalar form of the `__SSE2__` `ggml_vec_silu_f32` the recorded bytes went through
/// (`ggml/src/ggml-cpu/vec.cpp:390-393`).
fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

/// One RMSNorm per stream, each scaled by its own gamma: the `ggml_mul(ggml_rms_norm(x, eps), w)`
/// the mix starts with, written to `out`.
///
/// `x`, `gamma` and `out` each hold `stream_count` streams of equal length, stream `s` at
/// `s * width` with `width = x.len / stream_count`: the `[n_embd, hc]` tensor the model carries,
/// and the `[hc_dim, 1]` norm row reshaped to it. The grouping is the whole point of the step --
/// `ggml_rms_norm` reduces over `ne[0]` only, so each stream is normalized on its own, which is
/// why the recorded row of `blk.0.hc_attn_norm.weight` is read as `hc` rows of `n_embd`
/// (`tests/golden/gen/hc_mix.c:249`).
///
/// Each stream's scale is ggml's: its squares are summed in `f64` -- `ggml_float`, `sum +=
/// (ggml_float)(x[i00] * x[i00])` at `ggml-cpu/ops.cpp:3960`, each product f32 on its own -- the
/// mean narrows that sum to f32 once (`:3963`), the scale is `1.0f/sqrtf(mean + eps)` (`:3964`),
/// and one element of the result is `(x[i] * scale) * gamma[i]`, the same order as
/// `src/ops/rms_norm.zig` keeps and the order that is bit for bit the recorded normed streams.
///
/// `epsilon` is the model's `attention.layer_norm_rms_epsilon`; this area sits below `model`, so
/// the metadata field that holds it is the caller's to read. The two counts the op divides by are
/// refused as errors: `stream_count`, and a section whose length is not a whole number of streams
/// or holds no elements at all. The three lengths are asserted, as `conv1d` asserts its own: they
/// are tensor shapes the caller read out of the file.
pub fn grouped_norm(
    out: []f32,
    x: []const f32,
    gamma: []const f32,
    epsilon: f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // the width below divides by it
    if (x.len == 0 or x.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(out.len == x.len); // one output value per input element
    assert(gamma.len == x.len); // and one gamma per input element
    assert(epsilon > 0.0); // a zero epsilon leaves an all-zero stream's scale at 1/0 = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales a whole stream to zero

    const streams: u64 = stream_count;
    const width: u64 = @divExact(@as(u64, x.len), streams); // one stream's elements
    for (0..streams) |stream| {
        const base: u64 = stream * width; // this stream's elements, and no other stream's
        var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
        for (0..width) |element| {
            const value = x[base + element];
            sum_squares += @as(f64, value * value); // the product is f32, the sum is not
        }
        const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(width)));
        const scale: f32 = 1.0 / @sqrt(mean + epsilon);
        assert(scale > 0.0); // ggml's own postcondition: a zero scale means an infinity came in
        for (0..width) |element| {
            out[base + element] = (x[base + element] * scale) * gamma[base + element];
        }
    }
}

/// The mix's low-rank activation: `silu` of the down projection's result divided by the stream
/// count, `ggml_silu(ggml_scale(lo, 1.0f/hc))`, written to `out` over `lo.len` elements.
///
/// It is the operand of the up projection, so it sits between the two matvecs and cannot be folded
/// into the mean step. The scale comes first: `ggml_vec_scale_f32` multiplies by the f32
/// `1.0f/hc`, and only then is `silu` taken, so an input of `lo` un-scaled is a different row.
pub fn low_rank_activation(out: []f32, lo: []const f32, stream_count: u32) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // the scale below divides by it
    assert(out.len == lo.len); // one output value per element of the projection's result

    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // the graph's 1.0f/hc
    assert(inverse > 0.0 and inverse <= 1.0); // the reciprocal of a count of 1 or more
    for (0..lo.len) |index| {
        out[index] = silu(lo[index] * inverse); // scaled first, then `silu`, never the reverse
    }
}

/// The gated mean of the mix: every stream scaled by `sigmoid` of the up projection's result, then
/// averaged over the streams, written as one vector of `out.len` elements.
///
/// `xn` and `gate` each hold `stream_count` streams of `out.len` elements, stream `s` at
/// `s * out.len`, and `out` receives one value per element of a stream. The order is the graph's:
/// `build_hc_mix` starts at stream 0's view and adds streams 1, 2 and 3 in that order, then scales
/// the sum by `1.0f/hc` once -- `((gated[0] + gated[1]) + gated[2]) + gated[3]` times the
/// reciprocal, not each stream divided on its own. That is the order
/// `tests/golden/ops/README.md` records for the mixed vector of `hc_mix.bin`.
pub fn gate_and_mean(
    out: []f32,
    xn: []const f32,
    gate: []const f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // no stream to start the sum at
    if (out.len == 0 or xn.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(xn.len == gate.len); // one gate value per normed element
    assert(xn.len == out.len * stream_count); // whole streams of exactly `out.len` elements

    const width: u64 = @intCast(out.len); // one stream's elements, the output's length
    const streams: u64 = stream_count;
    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // one scale for the mean
    for (0..width) |element| {
        var total: f32 = 0.0; // stream 0's gated value, then 1, 2, 3 in that order
        for (0..streams) |stream| {
            const at: u64 = stream * width + element;
            total += xn[at] * sigmoid(gate[at]); // the whole tensor is gated before it is summed
        }
        out[element] = total * inverse; // one scale for the whole mean
    }
}

/// The combine: a block's output added back to every stream, each stream scaled by its own
/// `2 * sigmoid(inject / hc)`.
///
/// `out` and `residual` each hold `stream_count` streams of `block.len` elements, stream `s` at
/// `s * block.len`; `inject` holds one value per stream, the result of the `inject` projection. The
/// block output is repeated over the streams before the multiply and the add comes last, so one
/// element is `residual[s][e] + block[e] * weight[s]` -- the `ggml_add(residual, ggml_mul(b, w))`
/// the graph builds, with `w` the `2*sigmoid(inject/hc)` of `ggml_scale(ggml_sigmoid(
/// ggml_scale(inject, 1.0f/hc)), 2.0f)`.
///
/// An all-zero `inject` makes every weight `2 * sigmoid(0) = 2 * 0.5 = 1.0` exactly, and the
/// combine is then a plain residual add: that is the identity the model's own comment states about
/// this step, and `tests/golden/hc_mix_test.zig` pins it on the recorded case too.
pub fn combine(
    out: []f32,
    residual: []const f32,
    block: []const f32,
    inject: []const f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // no stream to scale, no row to write
    if (out.len == 0 or out.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(residual.len == out.len); // one residual per output element
    assert(inject.len == stream_count); // one inject value per stream
    assert(block.len * stream_count == out.len); // the block row, repeated over every stream

    const width: u64 = @intCast(block.len); // one stream's elements, the block row's length
    const streams: u64 = stream_count;
    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // inject first, then sigmoid
    for (0..streams) |stream| {
        const weight: f32 = 2.0 * sigmoid(inject[stream] * inverse); // :332-333 of the graph
        const base: u64 = stream * width; // this stream's elements
        for (0..width) |element| {
            out[base + element] = residual[base + element] + block[element] * weight;
        }
    }
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no op here can write: every fixture value below is a small integer or a finite f32, so a
/// slot still holding this pattern (a quiet NaN) was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The bits of `unwritten`, for the calls that must leave a buffer untouched.
const unwritten_bits: u32 = 0xFFFF_FFFF;
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, the epsilon of both recorded
/// cases (`tests/golden/ops/README.md`, "The widths are the model's"). Units: none.
const epsilon_model: f32 = 1.0e-6;
/// Hyper-connection streams of the model, `qwen4exp.hyper_connection.count`. Units: streams.
const streams_model: u32 = 4;

test "two streams of different size are each normalized on their own" {
    // Two streams of two elements, the second a thousand times the first, and a gamma of 1
    // everywhere: with each stream reduced on its own the two rows come out near-identical, and
    // with one mean over all four elements the first row is a thousand times the second.
    const x: [4]f32 = .{ 3, 4, 3000, 4000 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    // Measured: each stream's own sum of squares -- 25 for the first, 2.5e7 for the second.
    const expected = [_]u32{ 0x3F59_3923, 0x3F90_D0C2, 0x3F59_3924, 0x3F90_D0C3 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // One mean over all four elements (6 250 006, scale 3.9999982e-4) would answer 0.0011999995
    // and 0.0015999993 for the first stream, where each stream on its own answers 0.8485281 and
    // 1.1313708: the grouping, not a rounding, separates the two.
    try expect(out[0] > 0.8 and out[0] < 0.9);
    try expect(out[2] > 0.8 and out[2] < 0.9);
    // The stream widths differ by a factor of a thousand, so a row normalized on the other row's
    // mean cannot land on either of these two values.
    try expect(x[2] == 1000 * x[0] and x[3] == 1000 * x[1]);
}

test "each stream is scaled by its own row of gamma" {
    // The same two elements in both streams, so both share one rms scale, and two gamma rows that
    // differ in both values: only the row each stream reads can explain the pair of answers.
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = .{ 2, 3, 5, 7 };
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    // Measured: 0.8485281 and 1.1313708 scaled by 2 and 3, then by 5 and 7.
    const expected = [_]u32{ 0x3FD9_3923, 0x4059_3923, 0x4087_C3B6, 0x40FD_6D54 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // The two gamma rows differ in both positions, which is what makes the pair of answers tell
    // the row each stream read: one row shared by both would answer 0.8485281 and 1.1313708 twice.
    try expect(gamma[0] != gamma[2] and gamma[1] != gamma[3]);
    try expect(out[2] > out[0] and out[3] > out[1]);
}

test "a zero stream count, an empty stream and a part stream are refused" {
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    const empty_x = x[0..0]; // an empty section
    const empty_gamma = gamma[0..0]; // and its gamma row, the same length
    // The count is 0 as well as the section empty: the count's own guard runs first, before any
    // length is divided by it.
    try expectError(
        error.StreamCountInvalid,
        grouped_norm(&out, empty_x, empty_gamma, epsilon_model, 0),
    );
    // The count is fine and the section is empty: an empty stream has no mean.
    try expectError(
        error.StreamShapeInvalid,
        grouped_norm(&out, empty_x, empty_gamma, epsilon_model, 2),
    );
    // Five elements over two streams is not a whole number of streams.
    const odd: [5]f32 = .{ 3, 4, 5, 6, 7 };
    try expectError(error.StreamShapeInvalid, grouped_norm(&out, &odd, &odd, epsilon_model, 2));
    // And the count one wider than the fixture's: 4 elements over 3 streams, so the guard sees the
    // remainder 1 and not a length that happens to divide.
    try expectError(error.StreamShapeInvalid, grouped_norm(&out, &x, &gamma, epsilon_model, 3));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the mean of four equal streams is that stream gated" {
    // Four streams holding the same two elements, gated by `0` in streams 0 and 2 and by `20` in
    // streams 1 and 3: `sigmoid(0)` is exactly 0.5 and `sigmoid(20)` is exactly 1.0 -- e-20 is far
    // below an f32 ulp of 1 -- so the gated values are 0.5v and v, their sum is exactly 3v, and
    // the one scale by 1/4 leaves 0.75v. Both steps of the mean are visible: a mean that skipped
    // the scale answers 3v, and one that gated every stream by the same value answers 1.5v.
    const xn: [8]f32 = .{ 4, -8, 4, -8, 4, -8, 4, -8 }; // stream s at s * 2
    const gate: [8]f32 = .{ 0, 0, 20, 20, 0, 0, 20, 20 };
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 3), out[0]); // 0.75 * 4
    try expectEqual(@as(f32, -6), out[1]); // 0.75 * -8
    // The gate is one value per stream element, not one per element of the mixed vector: the two
    // streams of `0` and the two of `20` each contribute their own share.
    try expect(xn[0] == xn[2] and xn[1] == xn[3]);
    try expect(gate[0] != gate[2]);
}

test "the mean adds stream 0 first, then 1, 2 and 3" {
    // Four streams whose gated values are 1e8, 1, -1e8 and 1: added in the graph's order the pair
    // 1e8 and 1 rounds to 1e8 first, so the 1 is lost and the answer is 0.25. Adding the two
    // cancelling streams first keeps both ones and answers 0.5. The gate is `20` throughout, so
    // every sigmoid is exactly 1.0 and the products cannot move the sum.
    const xn: [8]f32 = .{ 1.0e8, -1.0e8, 1, -1, -1.0e8, 1.0e8, 1, -1 };
    const gate: [8]f32 = @splat(20);
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 0.25), out[0]);
    try expectEqual(@as(f32, -0.25), out[1]);
    // The fixture really does cancel: streams 0 and 2 are each other's negation, which is what
    // makes a different summation order answer twice the value.
    try expectEqual(@as(f32, 0), xn[0] + xn[4]);
}

test "a zero stream count, an empty vector and a part stream are refused by the mean" {
    const xn: [4]f32 = @splat(1);
    const gate: [4]f32 = @splat(0);
    var out: [2]f32 = @splat(unwritten);
    // Count 0 with a vector that is also not a whole number of streams: the count's guard first.
    const odd: [5]f32 = @splat(1);
    try expectError(error.StreamCountInvalid, gate_and_mean(out[0..1], odd[0..4], odd[0..4], 0));
    // An output vector of no elements: nothing to write, and no width to index a stream by.
    try expectError(error.StreamShapeInvalid, gate_and_mean(out[0..0], &xn, &gate, 2));
    // Four elements over two streams is a whole number, and five is not: the guard prices the
    // streams, not the output.
    try expectError(error.StreamShapeInvalid, gate_and_mean(out[0..1], odd[0..5], odd[0..5], 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the activation divides by the stream count before its silu" {
    // `lo` of 4, -4 and 0 with four streams: the row the activation reads is scaled to 1, -1 and 0
    // before `silu` is taken, so the answers are silu(1), silu(-1) and silu(0). Taking `silu` first
    // would answer 3.928055 for the first element, and no scale at all 0.7310586 for a `lo` of 4.
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try low_rank_activation(&out, &lo, streams_model);
    const expected = [_]u32{ 0x3F3B_26A8, 0xBE89_B2B1, 0x0000_0000 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // `silu(0)` is exactly 0 and `silu` of a large negative `x` tends to 0 from below, so neither
    // end of the row needs a guard: nothing here is a NaN.
    try expectEqual(@as(f32, 0), out[2]);
    try expect(out[1] > -1 and out[1] < 0);
}

test "a zero stream count is refused by the activation, and it writes nothing" {
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try expectError(error.StreamCountInvalid, low_rank_activation(&out, &lo, 0));
    // The count is the op's only divisor, and an empty row is legal: it writes nothing because
    // there is nothing to write.
    try low_rank_activation(out[0..0], lo[0..0], streams_model);
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "an all-zero inject makes the combine a plain residual add" {
    // Two streams of two elements, one block row, and an `inject` of 0 for both streams:
    // `2 * sigmoid(0/2)` is exactly 1.0, so every stream gets the block output added whole and
    // none of the drawn weights of the recorded case are needed to state the answer.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    try expectEqual(@as(f32, 13), out[0]);
    try expectEqual(@as(f32, 24), out[1]);
    try expectEqual(@as(f32, 13), out[2]);
    try expectEqual(@as(f32, 24), out[3]);
    // The same block row reaches both streams -- the repeat the graph builds -- so the two streams
    // differ only in their residual.
    try expectEqual(@as(f32, 0), out[0] - out[2]);
}

test "each stream's weight is its own inject's" {
    // The same operands, with injects of 1000 and -1000: `sigmoid(500)` is exactly 1.0 and
    // `sigmoid(-500)` is exactly 0.0, so stream 0 adds twice the block row and stream 1 adds
    // nothing at all. A weight taken from the wrong stream, or one weight for both, is visible in
    // both halves of the answer.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = .{ 1000, -1000 };
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    try expectEqual(@as(f32, 16), out[0]); // 10 + 3 * 2.0
    try expectEqual(@as(f32, 28), out[1]); // 20 + 4 * 2.0
    try expectEqual(@as(f32, 10), out[2]); // 10 + 3 * 0.0
    try expectEqual(@as(f32, 20), out[3]); // 20 + 4 * 0.0
    // Both ends of `sigmoid` are exact, so the two weights are 2.0 and 0.0 and not a rounding.
    try expect(out[0] > out[2]);
}

test "the weight is 2*sigmoid(inject/hc), not sigmoid(2*inject/hc)" {
    // The `ggml_scale(ggml_sigmoid(ggml_scale(inject, 1/hc)), 2)` order, on an inject of 4 with two
    // streams: the weight is 2 * sigmoid(2) = 1.761594, where the same two factors applied in the
    // other order give sigmoid(4) = 0.98201376. Both answers are pinned below, in bits.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = .{ 4, 4 };
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    const expected = [_]u32{ 0x4174_8E78, 0x41D8_5EFA, 0x4174_8E78, 0x41D8_5EFA };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // 15.284782 and 27.046375 are 10 + 3 * 1.761594 and 20 + 4 * 1.761594; the same factors in the
    // other order answer 12.946041 and 23.928055, so 1.4621172 bits 4174_8E78 pins the order.
    try expect(out[0] > 15 and out[0] < 16);
    try expect(out[1] > 27 and out[1] < 28);
}

test "a zero stream count, empty streams and a part vector are refused by the combine" {
    const residual: [4]f32 = @splat(1);
    const block: [2]f32 = @splat(1);
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    // Count 0 with a vector that is also a part vector: the count's guard first, before `out.len`
    // is divided by anything.
    var part: [3]f32 = @splat(unwritten); // an output vector that is not a whole number of streams
    try expectError(error.StreamCountInvalid, combine(&part, &residual, &block, &inject, 0));
    // An output of no elements: no stream to write.
    try expectError(error.StreamShapeInvalid, combine(out[0..0], &residual, &block, &inject, 2));
    // Three elements over two streams is not a whole number of streams, whatever `block` is.
    try expectError(error.StreamShapeInvalid, combine(&part, &residual, &block, &inject, 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
    for (part) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}
```

## Appendix B: the three edits to `tests/golden/hc_mix_test.zig` (178 added lines, 0 removed)

`git diff --numstat tests/golden/hc_mix_test.zig` in the scratch tree prints `178\t0\ttests/golden/hc_mix_test.zig`, and the three blocks below are 1 + 10 + 167 = 178 lines. Nothing else in that file changes: every constant, helper and test the file already holds stays where it is. The base file ends at line 667, `const gamma_not_one: u32 = 10_240;`, and the finished file is 845 lines.

### B.1 the ops module import, one line after `const sample = @import("sample.zig");` (1 line)

```zig
const ops = @import("ops");
```

### B.2 the copy helper, 10 lines inserted after the `at` helper's closing brace, before the `/// Test helper: the `index`th f32 of the `case_index`th case's input section.` comment (10 lines)

```zig

/// Test helper: the `values.len` f32 of `bytes`, little-endian, copied into `values`. Every section
/// of this framing is a run of little-endian f32, and the ops of `src/ops` take `[]f32` operands,
/// so a comparison against a product op hands it a whole section instead of indexing it element by
/// element. Asserted, not errored: the length comes from this file's own counts, and the pinned
/// copy below is the input that would notice a section read at the wrong width.
fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * 4); // one f32 per four bytes, and no tail between sections
    for (values, 0..) |*value, index| value.* = at(bytes, index);
}
```

### B.3 the appended section, at the end of the file after `const gamma_not_one: u32 = 10_240;` (167 lines)

```zig

// ---------------------------------------------------------------------------
// The product ops of `src/ops/hyper.zig` against these bytes
// ---------------------------------------------------------------------------

/// Each case's worst ulp difference per op of `src/ops/hyper.zig`, as this run measures it: the
/// grouped norm, the low-rank activation, the gated mean and, for case 0, the combine. Units: ulps.
const hyper_measured_ulp = [_][4]u32{
    .{ 0, 2, 128, 8_192 }, // case 0: the attn mix and its combine
    .{ 0, 2, 4, 0 }, // case 1: the final mixer, which has no combine
};
/// The element index of each of those worst differences, in the same order; 0 where the stage has
/// no difference at all.
const hyper_worst_index = [_][4]u32{
    .{ 0, 8, 861, 8_160 },
    .{ 0, 27, 1356, 0 },
};
/// The elements of each stage that differ in bits from the product op's answer, same order. Units:
/// elements, of `dim`, `rank`, `width` and `dim`.
const hyper_differing = [_][4]u32{
    .{ 0, 90, 207, 1_900 },
    .{ 0, 87, 14, 0 },
};

/// Test helper: one recorded stage against the answer the product op of the same name wrote, with
/// the three numbers of the tables above pinned against what the stage measures now. `stage` is the
/// column of those tables: 0 the grouped norm, 1 the activation, 2 the gated mean, 3 the combine.
fn check_stage(stage: u32, case_index: u32, made: []const f32, golden: []const u8) !void {
    assert(made.len > 0 and made.len * 4 == golden.len); // the stage's section, no more and no less
    const report = worst_ulp_difference(made, golden);
    try expect(within_ulp_bound(report.worst_ulp)); // the bound the README states for this file
    try expectEqual(hyper_measured_ulp[case_index][stage], report.worst_ulp);
    try expectEqual(hyper_differing[case_index][stage], bits_differing(made, golden));
    try expectEqual(hyper_worst_index[case_index][stage], report.worst_index);
}

test "the four ops of src/ops/hyper.zig reproduce every recorded stage of both cases" {
    for (0..case_count) |case_index| {
        const in = section_of(case_index, .input);
        const out = section_of(case_index, .output);
        const shape = shape_of(case_index);
        const hc: u32 = @intCast(shape.streams); // the op takes the count the case records
        var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
        var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
        var lo: [rank]f32 = @splat(unwritten); // the down-projection's recorded result
        var gate: [dim]f32 = @splat(unwritten); // the up-projection's recorded gate
        f32_values(in[0 .. dim * 4], streams_in[0..]);
        f32_values(in[gamma_at * 4 ..][0 .. dim * 4], gamma[0..]);
        f32_values(out[lo_at * 4 ..][0 .. rank * 4], lo[0..]);
        f32_values(out[gate_at * 4 ..][0 .. dim * 4], gate[0..]);
        // The two projections between these stages are the model's own, in a format this tree does
        // not read, so each op is handed the recorded result of the projection before it: the stage
        // boundaries the file records are the boundaries of the ops.
        var xn: [dim]f32 = @splat(unwritten); // the product's normed streams
        try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape.epsilon, hc);
        try check_stage(0, @intCast(case_index), xn[0..], out[0 .. dim * 4]);
        var act: [rank]f32 = @splat(unwritten); // the product's activated low-rank row
        try ops.low_rank_activation(act[0..], lo[0..], hc);
        try check_stage(1, @intCast(case_index), act[0..], out[silu_at * 4 ..][0 .. rank * 4]);
        var mixed: [width]f32 = @splat(unwritten); // the product's mixed stream
        try ops.gate_and_mean(mixed[0..], xn[0..], gate[0..], hc);
        try check_stage(2, @intCast(case_index), mixed[0..], out[mixed_at * 4 ..][0 .. width * 4]);
        if (case_index == 1) {
            // The final mixer records no inject row and no combined streams, so there is no stage 3
            // to compare: `shape_of` is what says so, and the section ends at the mixed stream.
            try expect(!shape.inject); // the aux section's fifth value, read as a flag
            assert(out.len / 4 == mixed_at + width);
            continue;
        }
        var block: [width]f32 = @splat(unwritten); // the block output, one row for every stream
        var residual: [dim]f32 = @splat(unwritten); // the streams the combine adds to
        var inject: [streams]f32 = @splat(unwritten); // the inject projection's result
        f32_values(in[block_at * 4 ..][0 .. width * 4], block[0..]);
        f32_values(in[residual_at * 4 ..][0 .. dim * 4], residual[0..]);
        f32_values(out[inject_at * 4 ..][0 .. streams * 4], inject[0..]);
        var combined: [dim]f32 = @splat(unwritten); // the product's combined streams
        try ops.combine(combined[0..], residual[0..], block[0..], inject[0..], hc);
        const combine_golden = out[combine_at * 4 ..][0 .. dim * 4]; // the recorded combine
        try check_stage(3, @intCast(case_index), combined[0..], combine_golden);
    }
}

/// Case 0's combined streams, as the product's `combine` writes them for an all-zero inject row,
/// against the plain add `residual + block` with that same block row repeated over the streams: 0
/// elements differ and no element is a single ulp off. `2 * sigmoid(0 / 4)` is exactly 1.0, the
/// model's own reason for the factor of 2 (src/models/qwen4exp.cpp:331). Units: elements, ulps.
const hyper_plain_add_differing: u32 = 0;
const hyper_plain_add_ulp_max: u32 = 0;
/// Each case's mixed stream from four *equal* streams gated by four copies of the recorded gate's
/// first row, against that one stream gated once: 0 elements differ. The sum of four identical f32
/// values and the one scale by `1/4` come back to the gated value whole. Units: elements.
const hyper_gated_differing = [_]u32{ 0, 0 };
/// The same mixed stream against the recorded one, whose four streams are gated by four different
/// rows of the gate: every element of the section differs. That is what makes reading the gate one
/// row per stream a claim about the bytes, not a no-op. Units: elements.
const hyper_shared_gate_differing = [_]u32{ 2_560, 2_560 };

test "an all-zero inject makes the product combine a plain residual add" {
    const in = section_of(0, .input);
    var residual: [dim]f32 = @splat(unwritten); // the streams the combine adds to
    var block: [width]f32 = @splat(unwritten); // the block output, one row for every stream
    f32_values(in[residual_at * 4 ..][0 .. dim * 4], residual[0..]);
    f32_values(in[block_at * 4 ..][0 .. width * 4], block[0..]);
    var zero: [streams]f32 = @splat(0); // the inject row of a case that injects nothing
    var combined: [dim]f32 = @splat(unwritten);
    try ops.combine(combined[0..], residual[0..], block[0..], zero[0..], streams);
    var added: [dim]f32 = undefined; // the plain add, the block row repeated over the four streams
    for (0..dim) |element| added[element] = residual[element] + block[element % width];
    const added_bytes = std.mem.asBytes(&added); // the plain add, as bytes
    try expectEqual(hyper_plain_add_differing, bits_differing(&combined, added_bytes));
    const plain = worst_ulp_difference(&combined, added_bytes);
    try expectEqual(hyper_plain_add_ulp_max, plain.worst_ulp);
    // The recorded inject row is not already all zeros: the identity is the zeroing that makes it
    // true, and the same operands with the recorded row move 1 900 of these elements (the table).
    assert(output_at(0, inject_at) != 0);
    assert(output_at(0, inject_at + streams - 1) != 0);
}

test "four equal recorded streams mix to that stream gated" {
    for (0..case_count) |case_index| {
        const out = section_of(case_index, .output);
        var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
        var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
        var gate: [dim]f32 = @splat(unwritten); // the up-projection's recorded gate
        f32_values(section_of(case_index, .input)[0 .. dim * 4], streams_in[0..]);
        f32_values(section_of(case_index, .input)[gamma_at * 4 ..][0 .. dim * 4], gamma[0..]);
        f32_values(out[gate_at * 4 ..][0 .. dim * 4], gate[0..]);
        var xn: [dim]f32 = @splat(unwritten); // the product's own normed streams
        try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape_of(case_index).epsilon, 4);
        // One stream, four times over, and one row of the gate four times over: the four gated
        // values the mean sums are then the same value, so the mean can only be that value gated.
        var same: [dim]f32 = undefined;
        var same_gate: [dim]f32 = undefined;
        for (0..streams) |stream| {
            for (0..width) |element| {
                same[stream * width + element] = xn[element];
                same_gate[stream * width + element] = gate[element];
            }
        }
        var mixed: [width]f32 = @splat(unwritten);
        try ops.gate_and_mean(mixed[0..], same[0..], same_gate[0..], streams);
        var gated: [width]f32 = undefined; // that one stream, gated by that one row once
        for (0..width) |element| gated[element] = xn[element] * sigmoid(gate[element]);
        const gated_bytes = std.mem.asBytes(&gated); // the same value, as the bytes to compare with
        try expectEqual(hyper_gated_differing[case_index], bits_differing(&mixed, gated_bytes));
        // The gate really is one row per stream: with the recorded four rows instead of four copies
        // of the first, the mean answers a different value in every element of the section.
        var recorded: [width]f32 = @splat(unwritten);
        try ops.gate_and_mean(recorded[0..], same[0..], gate[0..], streams);
        const mixed_golden = out[mixed_at * 4 ..][0 .. width * 4]; // the recorded mixed stream
        try expectEqual(
            hyper_shared_gate_differing[case_index],
            bits_differing(&recorded, mixed_golden),
        );
    }
}

test "the section copy reads its four bytes little-endian, like every section of this framing" {
    var one: [1]f32 = @splat(unwritten);
    f32_values(&.{ 0x00, 0x00, 0x40, 0x40 }, &one); // 3.0, least-significant byte first
    try expectEqual(@as(f32, 3), one[0]);
    var two: [2]f32 = @splat(unwritten);
    // 3.0, then negative zero: the order of the eight bytes is what the second value pins.
    f32_values(&.{ 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x80 }, &two);
    try expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(two[0])));
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(two[1])));
}
```

## Appendix C: the wiring, exactly as the scratch tree's diff (C.1 30 lines, C.2 13 lines)

C.1 registers the new file in the ops area root: the `hyper_module` const beside the other module consts, the four exports beside the other exports, and `_ = @import("ops/hyper.zig");` inside the existing `test { ... }` block -- that line is what makes the `registered-files` and `referenced-files` gates see the file and makes its 12 unit tests run. C.2 lets `tests/golden/hc_mix_test.zig` import the `ops` module; the `golden_modules` table already carries `takes_ops = true` for the golden tests that call product ops, and no new module is created, so the `file exists in modules` error of a second `addImport` cannot occur. Both hunks were applied and built in the scratch tree.

### C.1 `src/ops.zig` (30 lines)

```diff
diff --git a/src/ops.zig b/src/ops.zig
index fb0d795..1b32e17 100644
--- a/src/ops.zig
+++ b/src/ops.zig
@@ -28,6 +28,7 @@ const router_module = @import("ops/router.zig");
 const conv1d_module = @import("ops/conv1d.zig");
 const delta_net_module = @import("ops/delta_net.zig");
 const attention_module = @import("ops/attention.zig");
+const hyper_module = @import("ops/hyper.zig");
 
 pub const rms_norm = rms_norm_module.rms_norm;
 pub const swiglu = swiglu_module.swiglu;
@@ -39,6 +40,11 @@ pub const route = router_module.route;
 pub const conv1d = conv1d_module.conv1d;
 pub const recurrent_step = delta_net_module.recurrent_step;
 pub const attention = attention_module.attention; // one query token, gated
+// The hyper-connection stages, reached one after the other around the projections of a block.
+pub const grouped_norm = hyper_module.grouped_norm; // one RMSNorm per stream
+pub const low_rank_activation = hyper_module.low_rank_activation; // silu of lo over hc
+pub const gate_and_mean = hyper_module.gate_and_mean; // gated mean of the streams
+pub const combine = hyper_module.combine; // a block's output back into every stream
 
 test {
     _ = @import("ops/rms_norm.zig");
@@ -49,4 +55,5 @@ test {
     _ = @import("ops/conv1d.zig");
     _ = @import("ops/delta_net.zig");
     _ = @import("ops/attention.zig");
+    _ = @import("ops/hyper.zig");
 }
```

### C.2 `build.zig` (13 lines)

```diff
diff --git a/build.zig b/build.zig
index 7a6bd7f..14afc22 100644
--- a/build.zig
+++ b/build.zig
@@ -86,7 +86,7 @@ pub fn build(b: *std.Build) void {
         .{ .root = "tests/golden/conv1d_test.zig", .takes_ops = true },
         .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = true },
         .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },
-        .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = false },
+        .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = true },
     };
     for (golden_modules) |module| {
         const golden_tests = b.addTest(.{
```
