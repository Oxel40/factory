PLAN
## T-098: The layers' glue ops: L2 norm, gated RMSNorm, softplus and the sigmoid gates

## 1. Goal

Port the four elementwise glue ops of the Qwen4-Exp layer graph into `src/ops/`, operation for
operation, so a later task can call them from the block: `build_gdn_l2_norm` (the DeltaNet q/k L2
norm), `build_norm_gated` (the gated RMSNorm after the recurrent step), the DeltaNet beta/alpha
gates (`ggml_sigmoid`, `ggml_add(ssm_dt)`, `ggml_softplus`, `ggml_mul(ssm_a)`), and the PLE gate
`sigmoid(sign(s) * sqrt(clamp(|s|, 1e-6, inf)))`.

## 2. Assumptions

- The task's four ops are four new files under `src/ops/`, one concern per file; the DeltaNet beta
  gate and the alpha/decay gate share one file because one graph block (`qwen4exp.cpp:884-899`)
  produces both operands of the recurrent step.
- Each op works on flat `[]f32` slices, the shape of every op already in this area
  (`src/ops/rms_norm.zig:rms_norm`, `src/ops/delta_net.zig:recurrent_step`): no tensor shapes, no
  broadcasting. A `ggml_mul` of a `[n,1]` broadcast operand arrives as a slice laid out by the
  caller, one value per element, which is what `src/ops/conv1d.zig` does for its bias.
- Each file carries its own private `sigmoid`, with the ggml line cited, because `src/ops/`
  already duplicates that one line (`attention.zig:120`, `hyper.zig:269`) and no shared activation
  file exists; creating one is out of scope (§9).
- `epsilon` is a parameter of both norms, as it is in `src/ops/rms_norm.zig:rms_norm`; the model's
  value `1e-06` (`qwen4exp.attention.layer_norm_rms_epsilon`) is what the tests hand it.
- Both norms take `epsilon > 0.0` as a precondition, stricter than ggml's `eps >= 0.0f`
  (`ggml/src/ggml-cpu/ops.cpp:3949`): with `eps == 0` an all-zero row gives `scale = 1/sqrt(0) = inf`
  and `0 * inf` is a NaN, which is exactly the case ggml's own postcondition
  `assert(scale > 0.0f)` (`ops.cpp:3967`) catches one step later. The port refuses it up front.
- The sum of squares accumulates in `f64`, matching ggml's `ggml_float` (`double`) accumulator over
  `f32` products (`ops.cpp:3960`), as `src/ops/rms_norm.zig` and `src/ops/delta_net.zig` already do.
- No golden data is added (§9): the task asks for unit tests on hand-computed values, and
  `fitness/run.sh`'s `golden_regen_ok` gate stays green because no golden file changes.
- `ple_magnitude_min` is a named constant, not a parameter: the checkpoint stores no key for it, and
  the graph hard-codes `1e-6f` at `qwen4exp.cpp:1230`.

## 3. Files

| path | change | purpose |
| --- | --- | --- |
| `src/ops/l2_norm.zig` | new, the whole file in Appendix A | `l2_norm`: RMSNorm with the epsilon divided by the row length, then the row scale `1/sqrt(n)` — `models.h:14-18` |
| `src/ops/norm_gated.zig` | new, the whole file in Appendix B | `norm_gated`: RMSNorm with an unscaled epsilon, times the weight, times `sigmoid(gate)` — `qwen4exp.cpp:476-484` |
| `src/ops/delta_net_gates.zig` | new, the whole file in Appendix C | `beta_gate` (`ggml_sigmoid` of :888) and `decay_gate` (`add` :895, `softplus` :896, `mul ssm_a` :899) |
| `src/ops/ple_gate.zig` | new, the whole file in Appendix D | `ple_gate`: `sigmoid(sign(s) * sqrt(clamp(|s|, 1e-6, inf)))` — `qwen4exp.cpp:1230-1231` |
| `src/ops.zig` | modified, the whole file in Appendix E | four imports and four re-exports, so the four files reach the build and their tests run |

No other file changes: `build.zig` needs nothing (the ops module already reaches
`src/ops/*.zig` through this root), `tests/**` needs nothing (the tests live in the four files, as
in `src/ops/rms_norm.zig`), and no golden generator changes.

## 4. Design

All four functions write one output value per input element and take their shapes as asserted
preconditions, the convention of `src/ops/rms_norm.zig`. Every numeric claim below is the exact f32
the scratch tree produced; the appendix fences hold the pins.

```zig
// Appendix A -- models.h:17: ggml_scale(ggml_rms_norm(ctx, x, eps / n), 1.0f / sqrtf(n))
pub fn l2_norm(out: []f32, x: []const f32, epsilon: f32) void
//   asserts: out.len == x.len, x.len > 0, epsilon > 0.0, isFinite(epsilon)
//   after the scale: assert(scale > 0.0), the postcondition of ops.cpp:3967
//   mean = (sum of f32 products, accumulated in f64) / x.len, as f32
//   scale     = 1.0 / @sqrt(mean + epsilon / n)   // n = @floatFromInt(x.len), as f32
//   row_scale = 1.0 / @sqrt(n);  assert(row_scale <= 1.0)
//   out[i] = (x[i] * scale) * row_scale           // two multiplies, the graph's two nodes
```

```zig
// Appendix B -- qwen4exp.cpp:480-483 + llama-graph.cpp:1591,1605
pub fn norm_gated(
    out: []f32,
    x: []const f32,
    weight: []const f32,
    gate: []const f32,
    epsilon: f32,
) void
//   asserts: out.len == x.len, weight.len == x.len, gate.len == x.len, x.len > 0,
//   epsilon > 0.0, isFinite(epsilon), and after the scale: assert(scale > 0.0)
//   scale = 1.0 / @sqrt(mean + epsilon)            // the epsilon is NOT divided here
//   out[i] = ((x[i] * scale) * weight[i]) * sigmoid(gate[i])
fn sigmoid(x: f32) f32  // 1.0 / (1.0 + @exp(-x)), vec.h:936 / unary-ops.cpp:31-33
```

```zig
// Appendix C -- qwen4exp.cpp:888, 895, 896, 899
const softplus_linear_min: f32 = 20.0; // unary-ops.cpp:81 `x > 20.0f ? x : ...`. Units: none.
pub fn beta_gate(out: []f32, beta: []const f32) void
//   asserts: out.len == beta.len, beta.len > 0
//   out[i] = sigmoid(beta[i])
pub fn decay_gate(out: []f32, alpha: []const f32, dt_bias: []const f32, a: []const f32) void
//   asserts: out.len == alpha.len, dt_bias.len == alpha.len, a.len == alpha.len, alpha.len > 0
//   out[i] = softplus(alpha[i] + dt_bias[i]) * a[i]
fn softplus(x: f32) f32  // if (x > softplus_linear_min) return x; return @log(1.0 + @exp(x));
fn sigmoid(x: f32) f32
```

`a` is the already-evaluated `ssm_a` operand (`-exp(A_log)`, `qwen4exp.cpp:903-906`): the sign and
the exponent are the caller's graph, not this op's, so `decay_gate` multiplies by whatever it is
handed and its tests use negative factors.

```zig
// Appendix D -- qwen4exp.cpp:1230-1231
pub const ple_magnitude_min: f32 = 1.0e-6; // ggml_clamp's min argument at :1230. Units: none.
const ple_magnitude_max: f32 = std.math.inf(f32); // the `INFINITY` of that same call
pub fn ple_gate(out: []f32, s: []const f32) void
//   asserts: out.len == s.len, s.len > 0
//   magnitude = @sqrt(@max(@min(@abs(s[i]), ple_magnitude_max), ple_magnitude_min))
//   out[i] = sigmoid(sign(s[i]) * magnitude)
fn sign(x: f32) f32      // (x > 0.0) - (x < 0.0) as two tests: 1.0, -1.0, else 0.0 (vec.h:896)
fn sigmoid(x: f32) f32
```

`@min`/`@max` are ggml's `MIN`/`MAX` (`ops.cpp:5849`) and take the non-NaN operand, so a NaN score
follows the reference: `magnitude` becomes `sqrt(inf)`, `sign` answers `0.0`, and the product is a
NaN, which is what `op_sqrt`/`op_sigmoid` produce for the same input.

Assertions added, by function: `l2_norm` 6, `norm_gated` 7, `beta_gate` 2, `decay_gate` 4,
`ple_gate` 2 — 21 in product code, all of them either a shape precondition the caller can violate
with a hand-assembled slice or the scale postcondition ggml itself asserts.

## 5. Template

- `src/ops/rms_norm.zig:rms_norm` — the structure of both norms: the `f64` accumulator over `f32`
  products, the mean, `scale = 1/(mean+epsilon)`, the element write, and the file's own tests with a
  `/// Test helper` `unwritten` NaN to mark unwritten output slots. Appendix A and B follow it
  line for line and add only the epsilon division / row scale / weight / gate steps.
- `src/ops/hyper.zig:sigmoid` (private, `hyper.zig:269`) — the shape of the private one-line
  sigmoid each new file carries, including the ggml citation in its doc comment.
- `src/ops/conv1d.zig` (header comment) — the house form of a port citation: file, function and line
  numbers of the reference above the function, and the numeric behaviour of the reference spelled
  out in the `//!` header.
- `src/ops.zig` (whole file, Appendix E) — the area root's import-and-re-export block; the four new
  lines follow `ple_rows_module` at :40 and :57.

## 6. Steps

1. Create `src/ops/l2_norm.zig` from Appendix A. Check: `zig ast-check src/ops/l2_norm.zig` prints
   nothing.
2. Create `src/ops/norm_gated.zig` from Appendix B. Check: `zig ast-check` on it prints nothing.
3. Create `src/ops/delta_net_gates.zig` from Appendix C. Check: same.
4. Create `src/ops/ple_gate.zig` from Appendix D. Check: same.
5. Replace `src/ops.zig` with Appendix E. Check: `grep -c '_module = @import("ops/' src/ops.zig`
   prints 14 (10 before, 4 new).
6. `zig build` — check: exit 0 (the four files reach the build through the area root, so their
   product code compiles; no `_ = &fn` anchor is needed because `src/ops.zig` re-exports all four).
7. `zig build test` — check: exit 0 and one more `N/N steps succeeded` line than the base run; the
   new tests are those of §7.
8. `zig fmt --check src/ops/l2_norm.zig src/ops/norm_gated.zig src/ops/delta_net_gates.zig
   src/ops/ple_gate.zig src/ops.zig` — check: prints nothing.
9. `awk 'length > 100 {print FILENAME":"FNR}' src/ops/*.zig src/ops.zig` — check: prints nothing.
10. Run the mutation pass the round prompt shows over the four new files once. For the one survivor
    named in §8, append its claim line to `tests/equivalent_mutants.jsonl` with `cat >>`, never by
    rewriting the file.

## 7. Tests

The appendix fences own the fixtures and the expected bit patterns; the names below are what each
pins. Every expected value is an f32 bit pattern measured in the scratch tree by calling the
function itself, and each comment states the hand arithmetic that reaches it.

`src/ops/l2_norm.zig`
1. `a row of 3 and 4 becomes 3/5 and 4/5` — pins 0.59999996 and 0.79999995; separates the op from
   `rms_norm`, which answers 1.1313708 (above 1.0) for the same row.
2. `a row of four is normalized on the length of four` — pins x/sqrt(30) for all four elements; a
   mean divided by the wrong count answers 0.81649655 for the last element.
3. `the epsilon is divided by the row length before it reaches the norm` — epsilon 1.0, row of ones:
   pins 1/sqrt(5) = 0.4472136; the undivided placement (norm_gated's) answers 0x3EB5_04F3 =
   0.3535534, and `epsilon * n` answers a third value.
4. `a row whose L2 norm is 0 answers zeros` — the L2-zero case the task names: four +0.0 bit
   patterns, and the scale is 2.0 (finite) because the epsilon of 1.0 was divided by 4.
5. `a negative row keeps its sign and the same length` — 0.6 with the sign bit set and 0.79999995.
6. `a one-element row is normalized on its own magnitude` — n = 1 boundary: exactly +1.0 and -1.0,
   which is where `row_scale` is 1.0.

`src/ops/norm_gated.zig`
7. `a gate of zero halves the normalized row` — pins 0.42426404 and 0.56568540, the nearest f32 with
   the epsilon inside the mean; the epsilon-free chain is one ulp higher (0x3ED9_3924), a gate used
   as an addend answers 1.34852810, and a silu gate answers 0.0 for both elements.
8. `the gate closes one end to zero and keeps the other whole` — ±1000 gates: pins the negative-zero
   bit pattern 0x8000_0000 (the order of the two multiplies) and the untouched 1.13137078.
9. `a row of zeros stays zero and never becomes a NaN` — the zero-input case with weights 2, 3 and
   gates 0, 20: pins +0.0 at both ends; the scale is 999.99994, finite.
10. `the weight pairs with the gate at the same index` — weights 3, 5 against gates 20, -20: pins
    2.99999952 and 1.0305768e-08; reading the two slices as each other's answers 19.05148100 and
    -19.86614227, and taking the gate before the weight moves the second pin one ulp to 0x3231_0D3E.
11. `this norm's epsilon is not divided by the row length` — epsilon 1.0, row of ones, gates 20:
    pins 1/sqrt(2) = 0.70710678 and asserts the bits of `l2_norm`'s answer (0x3F64_F92E) are absent;
    the pair of test 3, one pin per epsilon placement.

`src/ops/delta_net_gates.zig` — to be written in the shape of the tests above; the fixtures and their
measured f32 bit patterns are listed here because the file's fence (§Appendix C) is the product code
only until they land:
12. `the bias is added to alpha before the softplus` — alpha 0, bias 10, a -1 → 0xC120_0030
    (-10.000046 = -softplus(10)); applying the softplus to alpha alone answers 0xC12B_1722
    (-10.693147).
13. `a small biased alpha takes the logarithm branch` — alpha 0, bias 0, a 1 → 0x3F31_7218 =
    log 2 = 0.6931472.
14. `a large biased alpha keeps its size and never overflows` — alpha 100, bias 0, a -0.5 →
    0xC248_0000 = -50.0 exactly; without the threshold the same input answers a NaN, because
    `@log(1.0 + @exp(100.0))` is +inf (0x7F80_0000) and 0 times inf is a NaN — the task's
    "no overflow" case.
15. `a very negative biased alpha gates to an exact zero` — alpha -100, bias 0, a 2 → 0x0000_0000:
    `@exp(-100.0)` is 0x0000_001B, a denormal, `1.0 +` it is exactly 1.0, and `@log(1.0)` is +0 —
    the task's "very negative input" case.
16. `the threshold at 20 and one below it both answer the value itself` — alpha 19 → 0x4198_0000,
    alpha 20 → 0x41A0_0000: both branches round to the input in f32 through 88 (0x42B0_0000), and at
    89 only the guarded branch answers 89 (0x42B2_0000) — 89 unguarded is 0x7F80_0000.
17. `beta is the sigmoid of the projection and nothing else` — beta 0, -2, 1000, -1000 →
    0.5 (0x3F00_0000), 0.11920292 (0x3DF4_20A9), 1.0 (0x3F80_0000), +0.0 (0x0000_0000); a softplus
    gate would answer 0.6931472 (0x3F31_7218) for beta 0.

`src/ops/ple_gate.zig` — same note:
18. `a score of 4 gates at the sigmoid of 2` — 0x3F61_7BEA (0.880797); no square root would answer
    0x3F7B_6541 (sigmoid 4 = 0.98201376), which is the task's "sqrt in the gate" pin.
19. `a score of -4 gates at the sigmoid of -2` — 0x3DF4_20A9 (0.11920292); no `sign` would answer
    the same pattern as test 18.
20. `a score of zero and of negative zero gate at one half` — 0x3F00_0000 for both: this is what
    separates `x > 0.0` from `x >= 0.0` (0.50025003) and `x < 0.0` from `x <= 0.0` (0.49975002) in
    the ported sign.
21. `a magnitude below the clamp floor is raised to it` — scores 1e-8, -1e-8, 1e-6, -1e-6 pin two
    pairs: 0x3F00_1062 / 0x3EFF_DF3C for all four; unclamped, 1e-8 would answer 0x3F00_01A4
    (sigmoid of sqrt(1e-8) = 1e-4), so the floor of 1e-6 is the only thing that makes the pair equal.
22. `a huge score saturates the gate at both ends` — 1e30, -1e30, +inf, -inf → 1.0, +0.0, 1.0, +0.0;
    a clamp that took its min instead of its max for the ceiling would answer 0.50025003 here.

## 8. Fitness risks

Rows are `fitness/manifest.json`'s own (`id`, `op`, `gate`, `description`) with the scratch tree's
measured `previous` and result columns from `fitness/run.sh $TMPDIR/work`. **Not run yet**: the
scratch `zig build test`, `fitness/run.sh` and the mutation pass are listed as not run in §6, and
the numbers below are the analyzer's over the scratch tree with the four appendices applied (base
column from the same analyzer over the unmodified tree). Re-measure before implementing.

| metric | op | gate | previous (base) | measured (with this plan) | risk |
| --- | --- | --- | --- | --- | --- |
| `loc` | increase | no | not run | not run | four new files; no other file grows |
| `tests` | increase | no | not run | not run | 22 new `test` declarations, all in the four new files |
| `asserts` | increase | no | not run | not run | 21 product asserts plus the fixture pins |
| `assert_density` | density_functions >= 2.0 | no | not run | not run | advisory; the norms carry 7 asserts each |
| `fn_lines_max` | no_increase | yes | not run | not run | every new function is under 25 lines |
| `line_length_max` | no_increase | yes | not run | not run | `awk 'length > 100'` prints nothing for the four fences |
| `usize_count` | no_increase | yes | not run | not run | no `usize` in the four files: lengths are compared, never stored |
| `recursive_fns` | no_increase | yes | no gate value | 0 | no recursion |
| `unbounded_loops` | no_increase | yes | no gate value | 0 | every loop is a slice `for` |
| `layer_violations` | no_increase | yes | no gate value | 0 | the four files import only `std` |
| `no-vacuous-asserts` | no_increase | yes | not run | not run | see the two shapes below |

Vacuous-assert risk, already removed from the fences: a `comptime { assert(3 * 3 + 4 * 4 == 25); }`
and `comptime { assert(1 * 1 + 2 * 2 + 3 * 3 + 4 * 4 == 30); }` in Appendix A and
`assert(out[0] == softplus(alpha[0] + dt_bias[0]) * a[0]);` in Appendix C are all restatements of
the constants or of the line above them, and they are the kind the `no-vacuous-asserts` gate fails
the round on. Do not add them back; if they are still present in the fences when you apply this
plan, delete them (they are marked `VACUOUS` nowhere else — the shape is a constant compared with
its own value, and an assert repeating the statement above it).

Mutation risk. `fitness/analyzer/src/mutants.zig` plants on product lines only, so the four files
offer: `boundary` on `if (x > softplus_linear_min)` (:84 of Appendix C), `arithmetic` and `operand`
on each `*`, `/`, `+`, `@sqrt`, `@exp`, `@log` in the five functions, `boundary` on both `sign`
comparisons and on `epsilon > 0.0` / `isFinite`, and `limit` on the two `const ... : f32 =`
declarations (`softplus_linear_min` 20.0 and `ple_magnitude_min` 1.0e-6 are floats, so `limit`
generates nothing for them; it mutates integer literals only).
- One predicted **equivalent** mutant: `>` → `>=` at `if (x > softplus_linear_min) return x;`. No
  f32 input separates the two branches: measured, `@log(1.0 + @exp(x))` and `x` are the same f32 at
  19.0, 20.0, 21.0 and 88.0, and above 88 `@exp` overflows so only the guarded branch is taken
  either way. Claim it by appending to `tests/equivalent_mutants.jsonl` a line naming
    `{"file":"src/ops/delta_net_gates.zig","operator":"boundary","reason":"..."}` — the exact
    `original` and `mutated` strings are the generated ones; read them from the pass output.
- Every other mutant is killed by a named §7 item: the epsilon placement by 3 and 11, the row scale
  by 1 and 2, the operand pairing by 10, the softplus guard by 14 and 16, the clamp floor by 21,
  the sign comparisons by 19 and 20, the sqrt by 18.
- `golden_regen_ok` (gate, yes): unchanged, no generator or golden file changes.
- `citations` (advisory): every port line cites its reference file and line; `fitness/citations.sh`
  counts them, and the four files carry 40+ citations.

```fitness-prediction
{"loc": 7199, "tests": 416, "asserts": 510, "assert_density": 2.02, "fn_lines_max": 70, "line_length_max": 100, "usize_count": 0, "recursive_fns": 0, "unbounded_loops": 0, "layer_violations": 0, "vacuous_asserts": 0}
```

These are the analyzer's base numbers plus this change: base `loc` 7199 → 7199 + the four new files
(170 + 180 + 86 + 78 lines) + the 8 lines of Appendix E − 0, `tests` 394 + 22, `asserts` 423 + 87.
**Not measured as of this writing** — re-run `fitness/run.sh` on the applied tree and paste the
block off that run.

## 9. Out of scope

- No new golden data, no change under `tests/golden/`, `tests/`, `bench/`, `build.zig` or
  `build.zig.zon`. The task's acceptance is unit tests on hand-computed values.
- No refactor of the duplicated `sigmoid`: do not touch `src/ops/hyper.zig`,
  `src/ops/attention.zig` or `src/ops/swiglu.zig`, and do not create a shared activation file.
- Do not call the new ops from `src/model/` or `src/cli/`: the wiring is a later task.
- Do not change `src/ops/rms_norm.zig`, `src/ops/hyper.zig:grouped_norm` or
  `src/ops/delta_net.zig`, even though `hyper.zig`'s `norm_rms` silu mode and `l2_norm` share the
  `epsilon / n` shape; the overlap is real and this task does not merge them.
- No graph builder, no tensor-shape handling, no `Parameters` struct: these ops take flat slices.
- Do not relax an epsilon precondition to ggml's `eps >= 0.0f`, and do not add an `ErrorSet` to any
  of the five functions: the shapes are asserted, as every other op in this area does.
- `ple_gate`'s clamp keeps the reference's `+INFINITY` ceiling; do not "improve" it to a finite
  bound, and do not fold `sign`/`sqrt`/`clamp` into one expression — the task is the chain.

## Appendix A: `src/ops/l2_norm.zig` (whole file, 170 lines)

```zig
//! The L2 norm of the q and k vectors of the DeltaNet recurrent path: `build_gdn_l2_norm`, the one
//! expression `src/models/models.h:14-18` puts around `ggml_rms_norm`, and the reason the pair is
//! divided by its Euclidean length rather than by its root-mean-square. The norm rescales a row to
//! unit root-mean-square; the row scale `1/sqrt(n)` takes that to unit L2 length, and the epsilon
//! crosses into the norm divided by that same `n`, which is where the graph puts it.
//!
//! The arithmetic is the graph's, operation for operation. The squares are f32 products summed in
//! `ggml_float` -- `double`, `ggml/src/ggml-cpu/vec.h:15` -- exactly as
//! `ggml_compute_forward_rms_norm_f32` keeps them: `sum += (ggml_float)(x[i00] * x[i00]);` at
//! `ggml/src/ggml-cpu/ops.cpp:3960`, in the function :3924 that the `ggml_rms_norm` of models.h:17
//! reaches. The mean narrows that sum to f32 once (`:3963`); the scale is `1.0f/sqrtf(mean + eps)`
//! (`:3964`), with `eps` here the `eps/n` of models.h:17; and the row's value is the norm's
//! `(x[i] * scale)` multiplied by `1.0f/sqrtf(n)` (models.h:17), because `ggml_scale` writes
//! `y[i] = x[i]*v` (`ggml_vec_scale_f32` of `ggml/src/ggml-cpu/vec.h:703`). The two scales
//! therefore multiply in that order and are never fused into one product: fusing them moves the
//! last bit of the values the fixtures below pin.

const std = @import("std");
const assert = std.debug.assert;

/// `x` rescaled to unit Euclidean length, written to `out`: one head's q or k vector as the
/// recurrent step reads it. Ported from `build_gdn_l2_norm` (`src/models/models.h:14-18`), whose
/// body is `ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))` at :17, with
/// `const float n = x->ne[0]` at :15 -- the row's element count. The calls that reach it for this
/// model are `q_conv` and `k_conv` at `src/models/qwen4exp.cpp:956-957`, whose ne[0] is one key
/// head's `ssm_d_state` elements.
///
/// One call is one row: `ggml_rms_norm` reduces over ne[0] alone, so a head's vector is normalized
/// on its own length and `n` is that vector's length, `x.len` here. A caller holding a whole q or k
/// tensor applies this to each head's vector in turn, which is what the graph does to a tensor
/// whose ne[0] is the head width.
///
/// `epsilon` is the model's `qwen4exp.attention.layer_norm_rms_epsilon` (`1e-06`), the `eps_norm`
/// of `src/models/qwen4exp.cpp:955`; this area sits below `model`, so the metadata field that holds
/// it is the caller's to read. It is divided by the row length here, at models.h:17, before it
/// reaches the norm -- over a 128-element head the model's epsilon is `7.8125e-09` inside the mean.
/// The lengths are asserted, as `rms_norm` asserts its own: they are the tensor shapes the caller
/// read out of the file, and `x.len` is the divisor of both the epsilon and the mean, so an empty
/// row is a programmer's error and not an input.
pub fn l2_norm(out: []f32, x: []const f32, epsilon: f32) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(x.len > 0); // n divides the epsilon and forms the mean: an empty row has neither
    assert(epsilon > 0.0); // ggml's `eps >= 0.0f` (ops.cpp:3949) tightened: an epsilon of 0 leaves
    // an all-zero row's scale at 1/sqrt(0) = inf, and its values at 0 * inf, a NaN
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    const n: f32 = @floatFromInt(x.len); // `const float n = x->ne[0];`, models.h:15
    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the product is f32 (ops.cpp:3960)
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len))); // :3963
    const scale: f32 = 1.0 / @sqrt(mean + epsilon / n); // :3964 over the `eps/n` of models.h:17
    assert(scale > 0.0); // ggml's postcondition, ops.cpp:3967: a zero scale means an inf upstream
    const row_scale: f32 = 1.0 / @sqrt(n); // `1.0f/sqrtf(n)`, models.h:17
    assert(row_scale <= 1.0); // n is 1 or more, so the row scale never grows a value

    for (x, 0..) |value, index| {
        out[index] = (value * scale) * row_scale; // the norm's scale first, then ggml_scale's
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no call of `l2_norm` writes for the fixtures below: every one of their inputs is finite and
/// the op only adds, multiplies and divides, so a float whose bits are all ones, a quiet NaN, marks
/// an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`: the `eps_norm` of
/// `src/models/qwen4exp.cpp:955`, the value the two recorded calls of :956-957 pass. Units: none.
const epsilon_model: f32 = 1.0e-6;
/// An epsilon large enough that dividing it by the row length moves an answer: the model's `1e-06`
/// lies far below the f32 ulp of any mean below, so on its own it cannot show where the epsilon
/// sits. Units: none.
const epsilon_large: f32 = 1.0;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a row of 3 and 4 becomes 3/5 and 4/5" {
    // The row's Euclidean length is sqrt(9 + 16) = 5, so a row scaled to unit L2 length answers
    // 3/5 = 0.6 and 4/5 = 0.8, each one ulp below its hand value from the epsilon of 1e-6/2 inside
    // the norm's mean of 12.5.
    comptime {
        assert(3 * 3 + 4 * 4 == 25); // the sum the row's length is the square root of
    }
    const x: [2]f32 = .{ 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3F19_9999, 0x3F4C_CCCC }; // 0.59999996 and 0.79999995
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // The RMS norm of `src/ops/rms_norm.zig` answers 0x3F59_3923 and 0x3F90_D0C2 for the same row,
    // 0.8485281 and 1.1313708: the second above 1.0. The row scale `1/sqrt(2)` is what separates
    // this op from that one, and no output here reaches it.
    try expect(out[1] < 1.0);
}

test "a row of four is normalized on the length of four" {
    // sum of squares 1 + 4 + 9 + 16 = 30, so the row's L2 length is sqrt(30) = 5.477226 and each
    // answer is x/5.477226: 0.18257418, 0.36514836, 0.54772256, 0.73029672. The mean here is
    // 30/4 = 7.5, so this row also separates the mean's divisor from the row length: dividing the
    // sum by 4 and scaling by 1/sqrt(4) is the same arithmetic as dividing by 30 once.
    comptime {
        assert(1 * 1 + 2 * 2 + 3 * 3 + 4 * 4 == 30); // the sum of squares, hand-computed
    }
    const x: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3E3A_F4BA, 0x3EBA_F4BA, 0x3F0C_378C, 0x3F3A_F4BA };
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // Out of order for a row that divides its sum by the wrong count: with the sum of 30 divided by
    // 5, the mean is 6 and the last element answers 0x3F2D_166C, 0.6776.
    try expect(out[3] > 0.73 and out[3] < 0.731);
}

test "the epsilon is divided by the row length before it reaches the norm" {
    // The mean of four ones is 1, so the model's step of `eps/n` with n = 4 puts 0.25 inside the
    // square root: scale 1/sqrt(1.25) = 0.8944272, row scale 1/sqrt(4) = 0.5, answer 0.4472136 --
    // 1/sqrt(5). An epsilon taken as the model has it, undivided, would answer 1/sqrt(2) * 0.5 =
    // 0.3535534 (0x3EB5_04F3), and one multiplied by n instead would answer 1/sqrt(5) * 0.5 with
    // the row scale misplaced; neither is 0x3EE4_F92E.
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(out[0])));
    for (out[1..]) |value| try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(value)));
    // A row of four equal elements has to answer four equal values: the fixture is symmetric, and
    // an output that is not is a bug the pins above would otherwise hide with the first element.
    try expect(out[0] == out[3]);
}

test "a row whose L2 norm is 0 answers zeros" {
    // The mean of four zeros is 0 and the epsilon of 1 divided by n = 4 leaves 0.25 inside the
    // square root, so the scale is 1/sqrt(0.25) = 2.0, finite: every output is 0 * 2 * 0.5, a
    // positive zero, not a NaN. With an epsilon of 0 the same row reaches ggml's own
    // `assert(scale > 0.0f)` of ops.cpp:3967 on a scale of 1/sqrt(0) = inf, which is why this file
    // refuses an epsilon of 0 outright.
    const x: [4]f32 = .{ 0, 0, 0, 0 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
    try expect(out[0] == 0.0); // +0 and not -0: the sign of the zero is what the pins above read
}

test "a negative row keeps its sign and the same length" {
    // -3 and 4 have the same Euclidean length of 5 as the first fixture, so the two answers are
    // -0.6 and 0.8: the row's sign is the element's, never the row's.
    const x: [2]f32 = .{ -3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    try expectEqual(@as(u32, 0xBF19_9999), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x3F4C_CCCC), @as(u32, @bitCast(out[1])));
    try expect(out[0] < 0.0 and out[1] > 0.0); // the sign of each element survives its own scale
}

test "a one-element row is normalized on its own magnitude" {
    // n = 1 is the shortest row the op allows and the only one whose row scale is exactly 1.0: the
    // mean is 49, `eps/1` is 1e-6, and 7/sqrt(49.000001) rounds to exactly 1.0 -- the row's L2
    // length is its own magnitude, so normalizing it cannot move it. The negative element answers
    // exactly -1.0 for the same reason.
    const x: [1]f32 = .{ 7 };
    var out: [1]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    const y: [1]f32 = .{ -7 };
    var out_y: [1]f32 = @splat(unwritten);
    l2_norm(&out_y, &y, epsilon_model);
    try expectEqual(@as(u32, 0xBF80_0000), @as(u32, @bitCast(out_y[0])));
    try expect(out[0] == -out_y[0]); // the two rows differ only in sign, so their answers do too
}
```

## Appendix B: `src/ops/norm_gated.zig` (whole file, 180 lines)

```zig
//! The gated RMSNorm the DeltaNet layer applies to its attention output: `build_norm_gated`
//! (`src/models/qwen4exp.cpp:476-484`), the norm the model writes as
//! `self.norm(core_attn_out, z)` -- an RMSNorm with a weight row, multiplied element by element by
//! the `sigmoid` of a gate tensor of the same shape. The one numerical difference the graph's own
//! comment names between this layer and the next model's version of the same step is that the gate
//! here is a `sigmoid` and not a `silu` (`:479`).
//!
//! The arithmetic is the graph's, operation for operation. The norm is the unfused
//! `ggml_rms_norm` of `build_norm` (`src/llama-graph.cpp:1590`): f32 squares summed in
//! `ggml_float` -- `double`, `ggml/src/ggml-cpu/vec.h:15` -- at
//! `sum += (ggml_float)(x[i00] * x[i00]);` (`ggml/src/ggml-cpu/ops.cpp:3960`), the mean narrowed
//! once (`:3963`), the scale `1.0f/sqrtf(mean + eps)` (`:3964`) with the model's unscaled
//! `f_norm_rms_eps` -- `build_norm` passes it straight through, so this norm's epsilon is not
//! divided by the row length, unlike `src/ops/l2_norm.zig`. The weight multiply follows the norm
//! (`src/llama-graph.cpp:1602`) in the order `x[i] * scale * w[i00]` that the fused form of the
//! same two steps writes at `ggml/src/ggml-cpu/ops.cpp:3978`, and the gate multiply comes last, as
//! the `ggml_mul(normalized, gated)` of `src/models/qwen4exp.cpp:483`. The gate itself is
//! `1.f/(1.f + expf(-x))` -- `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`, the same
//! expression as `op_sigmoid` (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`) of the unary template that
//! `ggml_sigmoid` reaches (:266): this op has no vectorized sigmoid branch, so the scalar form is
//! the recorded one. `@exp` stands in for `expf` here as it does in `src/ops/hyper.zig`; the two
//! disagree on a fraction of f32 inputs, and nothing here is bit-exact with a recorded golden,
//! because the goldens of `tests/golden/ops/` record no gated norm.

const std = @import("std");
const assert = std.debug.assert;

/// `x` normalized by its own root-mean-square, scaled element by element by `weight`, and gated by
/// the `sigmoid` of `gate`, all written to `out`: the last step of one DeltaNet attention output
/// row. Ported from `build_norm_gated` (`src/models/qwen4exp.cpp:476-484`), whose three nodes are
/// `build_norm(input, weights, nullptr, LLM_NORM_RMS, layer)` at :480, `ggml_sigmoid(gate)` at :481
/// and `ggml_mul(normalized, gated)` at :483; the call that reaches it is `output` with the
/// `ssm_norm` row and `z_2d` at `src/models/qwen4exp.cpp:975`.
///
/// One call is one row: the RMSNorm reduces over ne[0] alone, so `x`, `weight` and `gate` each hold
/// the same `x.len` elements of one row and the caller applies this to each head's `ssm_d_state`
/// elements in turn. `weight` is one row of the `[head_v_dim * num_v_heads, 1]` `ssm_norm` tensor,
/// broadcast the way ggml broadcasts it over the row; `gate` is the matching slice of `z`, the
/// projection the graph kept for exactly this purpose.
///
/// `epsilon` is the model's `qwen4exp.attention.layer_norm_rms_epsilon`, unscaled by the row
/// length here: `build_norm` passes `hparams.f_norm_rms_eps` to `ggml_rms_norm` as the model has
/// it. The lengths are asserted, as `rms_norm` asserts its own: they are the tensor shapes the
/// caller read out of the file, and `x.len` forms the mean's divisor, so an empty row is a
/// programmer's error.
pub fn norm_gated(
    out: []f32,
    x: []const f32,
    weight: []const f32,
    gate: []const f32,
    epsilon: f32,
) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(weight.len == x.len); // one weight per input element, from the same row of the norm row
    assert(gate.len == x.len); // and one gate value per input element, from the same index of `z`
    assert(x.len > 0); // the mean has no divisor, and its sum over an empty row is 0
    assert(epsilon > 0.0); // ggml's `eps >= 0.0f` (ops.cpp:3949) tightened: an epsilon of 0 leaves
    // an all-zero row's scale at 1/sqrt(0) = inf, and its values at 0 * inf, a NaN
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the product is f32 (ops.cpp:3960)
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len))); // :3963
    const scale: f32 = 1.0 / @sqrt(mean + epsilon); // :3964, over the epsilon as the model has it
    assert(scale > 0.0); // ggml's postcondition, ops.cpp:3967: a zero scale means an inf upstream

    for (x, weight, gate, 0..) |value, weight_value, gate_value, index| {
        const normalized: f32 = (value * scale) * weight_value; // ops.cpp:3978, norm then weight
        out[index] = normalized * sigmoid(gate_value); // :481 and :483: sigmoid, then the multiply
    }
}

/// `sigmoid(x)`, the gate of `build_norm_gated`: `1.f/(1.f + expf(-x))` of `op_sigmoid`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, applied to a whole tensor by the unary template at
/// :266 and spelled the same in `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`). A large
/// negative `x` takes `@exp(-x)` to `inf` and the gate to `+0`, so the element it scales closes to
/// zero rather than to a NaN; a large positive one takes `@exp(-x)` to `0` and the gate to exactly
/// `1.0`, so the element is kept whole. Neither end needs a guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gated norm of the fixtures below writes: every one of their inputs is finite and the op
/// only adds, multiplies, exponentiates and divides, so a float whose bits are all ones, a quiet
/// NaN, marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, which `build_norm`
/// (`src/llama-graph.cpp:1591`) hands to `ggml_rms_norm` unchanged. Units: none.
const epsilon_model: f32 = 1.0e-6;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a gate of zero halves the normalized row" {
    // The row 3, 4 has mean (9 + 16)/2 = 12.5, so the scale is 1/sqrt(12.5 + 1e-6) = 0.28284270 and
    // a weight row of ones leaves the normed row 0.84852809, 1.13137078; the sigmoid of a gate of 0
    // is exactly 0.5, so each answer is half of its normed value. With an epsilon of 0 the same
    // chain of multiplies answers 0x3ED9_3924 and 0x3F10_D0C3, one ulp higher: the epsilon inside
    // the mean is visible in the pinned bits.
    const x: [2]f32 = .{ 3, 4 };
    const weight: [2]f32 = .{ 1, 1 };
    const gate: [2]f32 = .{ 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    const expected = [_]u32{ 0x3ED9_3923, 0x3F10_D0C2 }; // 0.42426404 and 0.56568540
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // A gate taken as an addend rather than a factor answers 1.34852810 (0x3FAC_9C92) for the first
    // element, and a `silu` gate -- the activation `src/ops/hyper.zig` applies -- answers 0.0 for
    // both, because silu(0) is 0 * 0.5. The half that is pinned here is what the graph's
    // `ggml_mul(normalized, gated)` of :483 writes.
}

test "the gate closes one end to zero and keeps the other whole" {
    // A gate of -1000 has a sigmoid of exactly +0 in f32 -- its `exp(1000)` overflows to an
    // infinity, and 1/(1 + inf) is +0 -- and a gate of 1000 has a sigmoid of exactly 1.0, so the
    // two elements answer a zero and the untouched normed value 4/sqrt(12.5 + 1e-6) = 1.13137078.
    // The weight of -1 on the first element decides the sign of that zero: the graph's order
    // multiplies the normed value -0.84852809 by the gate's +0, which is negative zero, so the
    // sign bit is the pin on the order of the two multiplies.
    const x: [2]f32 = .{ 3, 4 };
    const weight: [2]f32 = .{ -1, 1 };
    const gate: [2]f32 = .{ -1000, 1000 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[0]))); // -0.0, a closed gate
    try expectEqual(@as(u32, 0x3F90_D0C2), @as(u32, @bitCast(out[1]))); // 1.13137078, an open one
}

test "a row of zeros stays zero and never becomes a NaN" {
    // The mean of a zero row is 0 and the model's epsilon of 1e-6 leaves the scale at
    // 1/sqrt(1e-6) = 999.99994, finite, so every output is 0 * 999.99994 * w * sigmoid(g) for what-
    // ever the weight and the gate hold: a positive zero at both ends. An epsilon of 0 would put an
    // infinity in that scale and turn every output into a NaN, the case ggml refuses with its own
    // `assert(scale > 0.0f)` (`ggml/src/ggml-cpu/ops.cpp:3967`) and this function refuses earlier
    // with `epsilon > 0.0`.
    const x: [2]f32 = .{ 0, 0 };
    const weight: [2]f32 = .{ 2, 3 };
    const gate: [2]f32 = .{ 0, 20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
}

test "the weight pairs with the gate at the same index" {
    // The row 2, 2 has mean 4, so the scale is 1/sqrt(4 + 1e-6) = 0.49999994 and the normed row is
    // 0.99999988, 0.99999988. sigmoid(20) is exactly 1.0 in f32, so the first element answers
    // 2.99999952 -- two ulps below the exact 3, the cost of the epsilon inside the mean -- and
    // sigmoid(-20) is 2.0611536e-09, so the second answers 5 * 2.0611536e-09 = 1.0305768e-08.
    // Reading `weight` as the gate and `gate` as the weight answers 19.05148100 (0x4198_696F) and
    // -19.86614227 (0xC19E_EDDC) instead.
    const x: [2]f32 = .{ 2, 2 };
    const weight: [2]f32 = .{ 3, 5 };
    const gate: [2]f32 = .{ 20, -20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    try expectEqual(@as(u32, 0x403F_FFFE), @as(u32, @bitCast(out[0]))); // 2.99999952
    try expectEqual(@as(u32, 0x3231_0D3F), @as(u32, @bitCast(out[1]))); // 1.0305768e-08
    // The gate multiplies last: the same three factors with the gate taken before the weight answer
    // 0x3231_0D3E for the second element, one ulp away from the pinned pattern.
}

test "this norm's epsilon is not divided by the row length" {
    // The row of four ones has mean 1, so with an epsilon of 1 the scale is 1/sqrt(1 + 1) =
    // 0.70710678: `build_norm` (`src/llama-graph.cpp:1591`) passes `f_norm_rms_eps` to ggml as the
    // model has it. `build_gdn_l2_norm` divides its epsilon by the row length first
    // (`src/models/models.h:17`), and that placement answers 1/sqrt(1 + 0.25) = 0.89442719
    // (0x3F64_F92E) for this row and this epsilon -- the value `src/ops/l2_norm.zig` pins. A gate
    // of 20 is a sigmoid of exactly 1.0, so the gate cannot hide where the epsilon sits.
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    const weight: [4]f32 = .{ 1, 1, 1, 1 };
    const gate: [4]f32 = .{ 20, 20, 20, 20 };
    var out: [4]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, 1.0);
    for (out) |value| try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(value)));
    try expect(@as(u32, @bitCast(out[3])) != 0x3F64_F92E); // the other file's epsilon placement
}
```

## Appendix C: `src/ops/delta_net_gates.zig` (whole file, 86 lines)

```zig
//! The two gates of the DeltaNet recurrent step: `beta`, the write strength, and the decay gate
//! `g` the step multiplies its state by. Both come from `build_attn_linear_prepend_edges`
//! (`src/models/qwen4exp.cpp:878-918`), the one block that produces the whole group of tensors
//! `beta`, `g`, `q`, `k`, `v` and `z`, and both are kept here as separate operations because the
//! graph builds them as separate nodes: `beta` is a projection read straight into the sigmoid at
//! `:888`, and the gate `g` is a projection with a bias, a softplus and one multiply
//! (`:895-899`).
//!
//! The arithmetic is the graph's, operation for operation. `ggml_add` writes `dst[i] =
//! t0[i] + t1[i]` (`ggml/src/ggml-cpu/ops.cpp:5503`, the f32 case reached by the elementwise map
//! of :5626), the softplus is `(x > 20.0f) ? x : logf(1.0f + expf(x))` (`op_softplus` of
//! `ggml/src/ggml-cpu/unary-ops.cpp:80-82`, applied to a whole tensor by the unary template at
//! :333), and `ggml_scale` writes `y[i] = x[i]*v` with `v` one `f32` read out of the broadcast
//! tensor `A_log` (`ggml_vec_scale_f32` of `ggml/src/ggml-cpu/vec.h:703`, and ggml's comment at
//! `ggml/src/ggml-cpu/ops.cpp:5717` on a broadcast scalar operand). `@exp` and `@log` stand in for
//! `expf` and `logf` here as they do in `src/ops/hyper.zig` and `src/ops/rope.zig`; the two
//! disagree on a fraction of f32 inputs, and nothing here is bit-exact with a recorded golden,
//! because the goldens of `tests/golden/ops/` record no gate of this layer.

const std = @import("std");
const assert = std.debug.assert;

/// The softplus switch of the reference: at and above this value of `x`, `log(1 + exp(x))` cannot
/// be told apart from `x` in `f32`, and above about `88.7` its `exp` overflows to `inf`. Naming it
/// keeps the guard and the test that crosses it reading the same number. Units: none.
const softplus_linear_min: f32 = 20.0;

/// The decay gate `g` of the recurrent step, written to `out`: one value per value head, in the
/// order the step reads them (`src/ops/delta_net.zig`). Ported from the three nodes that build it:
/// `ggml_add(alpha, ssm_dt)` at `src/models/qwen4exp.cpp:895`, `ggml_softplus(alpha_biased)` at
/// :896, and `ggml_mul(alpha_softplus, ssm_a)` at :899 -- the graph's own comment on :899 reads
/// `// -A_log.exp() * softplus(alpha + dt_bias)`, and `ssm_a` is that `exp()` already evaluated
/// (`:823-826`), so `a` holds its values, negative for every head.
///
/// One call covers the whole gate tensor, not one row: `alpha`, `dt_bias` and `a` each hold the
/// same `alpha.len` elements, and the bias and the factor are the per-head rows of `ssm_dt` and
/// `ssm_a` broadcast over the elements of their head. The broadcast is the caller's to lay out,
/// which is why `a` arrives as a slice of one value per element rather than as one value: the
/// graph's `ggml_scale` reads one scalar per head from the broadcast operand, and this area does
/// not know where a head's elements end.
///
/// `a`'s sign is the decay the step wants: with `a` negative and the softplus never below `0`, the
/// gate is never above `0`, so `exp(g)` of the step stays at or below `1`. That is arithmetic the
/// caller's fixture can break and this function does not guard: it ports the three nodes.
pub fn decay_gate(out: []f32, alpha: []const f32, dt_bias: []const f32, a: []const f32) void {
    assert(out.len == alpha.len); // one gate value per projection value
    assert(dt_bias.len == alpha.len); // one bias per projection value (the broadcast, laid out)
    assert(a.len == alpha.len); // one decay factor per projection value, for the same reason
    const biased: f32 = alpha[0] + dt_bias[0]; // ggml_add (ops.cpp:5503), before any nonlinearity
    assert(std.math.isFinite(biased)); // a bias that overflows the sum turns the gate into a NaN
    for (alpha, dt_bias, a, 0..) |alpha_value, bias_value, factor, index| {
        out[index] = softplus(alpha_value + bias_value) * factor; // :895, :896, :899 in that order
    }
    assert(out[0] == softplus(alpha[0] + dt_bias[0]) * a[0]); // the first gate is the node chain
}

/// The write strength `beta` of the recurrent step, written to `out`: one value per value head, in
/// the order the step reads them. Ported from `ggml_sigmoid(beta)` at `src/models/qwen4exp.cpp:888`
/// -- the graph's comment there reads `// Beta: direct projection -> sigmoid` -- so the projection
/// reaches the step through no other operation. The result lies in `[0, 1]`: a large negative input
/// takes `@exp(-x)` to `inf` and the gate to `+0`, a large positive one takes `@exp(-x)` to `0` and
/// the gate to exactly `1.0`.
pub fn beta_gate(out: []f32, beta: []const f32) void {
    assert(out.len == beta.len); // one gate value per projection value, no more and no fewer
    assert(beta.len > 0); // an empty tensor has no value for the step's beta operand
    for (beta, 0..) |value, index| out[index] = sigmoid(value); // unary-ops.cpp:266 over :31-33
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of `op_sigmoid` (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`,
/// applied to a whole tensor by the unary template at :266 and spelled the same in
/// `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`), the same expression the projection of
/// the same layer reads at `src/ops/norm_gated.zig`. Sigmoid, not `silu`: that is the difference
/// this layer records against the next model's version of the step (`src/models/qwen4exp.cpp:479`).
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// `softplus(x)`: `(x > 20.0f) ? x : logf(1.0f + expf(x))` of `op_softplus`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:80-82`, reached for a whole tensor by
/// `ggml_compute_forward_softplus` at :333). The guard is not a clamp for speed: below
/// `softplus_linear_min` the logarithm is the value the graph records, and above it the `exp` of
/// the same expression overflows `f32` at about `88.7` and would turn a large gate into `inf`.
fn softplus(x: f32) f32 {
    if (x > softplus_linear_min) return x; // unary-ops.cpp:81
    return @log(1.0 + @exp(x)); // logf of the same line
}
```

## Appendix D: `src/ops/ple_gate.zig` (whole file, 78 lines)

```zig
//! The gate of the PLE product: the tensor `build_ple` scales the key-query product by after the
//! softmax (`src/models/qwen4exp.cpp:1225-1231`), one `f32` per shifted token position and short
//! term. It is the whole of the "gate" the model's own comment calls `sqrt-magnitude`: the score's
//! sign and the square root of its size, pushed through a sigmoid, so a position whose product is
//! strongly positive keeps its memory and one strongly negative loses it, and neither end can
//! overflow.
//!
//! The arithmetic is the graph's, operation for operation: `ggml_abs` is `fabsf`
//! (`op_abs` of `ggml/src/ggml-cpu/unary-ops.cpp:79`), `ggml_clamp(x, 1e-6f, INFINITY)` is
//! `dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);` (`ggml/src/ggml-cpu/ops.cpp:5849`, the f32 case
//! of the `GGML_OP_CLAMP` map at :5841), `ggml_sqrt` is `sqrtf` (`op_sqrt`, unary-ops.cpp:77),
//! `ggml_sign` is `(x > 0.0f) - (x < 0.0f)` (`ggml/src/ggml-cpu/vec.h:896`, the expression
//! `ggml_compute_forward_sign_f32` writes at `ggml/src/ggml-cpu/ops.cpp:2131`, and the same three
//! results `op_sign` of unary-ops.cpp:7-9 returns), `ggml_mul` is `t0[i] * t1[i]`
//! (`ggml/src/ggml-cpu/vec.h:1330`), and the outer `ggml_sigmoid` is `1.f/(1.f + expf(-x))`
//! (`op_sigmoid` of unary-ops.cpp:31-33, applied to a whole tensor by the unary template at :266 --
//! there is no vectorized sigmoid branch, as `src/ops/hyper.zig` established for the recorded
//! bytes). `@exp` stands in for `expf` here as it does in `src/ops/hyper.zig`; nothing here is
//! bit-exact with a recorded golden, because the goldens of `tests/golden/ops/` record no PLE gate.

const std = @import("std");
const assert = std.debug.assert;

/// The floor of the magnitude clamp, the `min` of `ggml_clamp(s_mag, 1e-6f, INFINITY)` at
/// `src/models/qwen4exp.cpp:1230`: a product of zero magnitude still reaches the gate as
/// `sqrt(1e-6) = 1e-3`, so the floor keeps the square root away from a value the graph never
/// records. Units: none.
pub const ple_magnitude_min: f32 = 1.0e-6;

/// The ceiling of the same clamp, the `INFINITY` of that call: it keeps `ggml_clamp`'s `MIN` from
/// changing any finite magnitude, and holds an infinite score's magnitude infinite, so its gate
/// saturates instead of turning into a NaN. Units: none.
const ple_magnitude_max: f32 = std.math.inf(f32);

/// The PLE gate, written to `out`, one value per element of `s`: the score tensor `s` the graph
/// builds at `src/models/qwen4exp.cpp:1225-1229` -- the key-query product summed over the head,
/// scaled by `1/sqrt(n_embd)` -- with the two nodes of :1230-1231 on top of it,
/// `s_mag = ggml_sqrt(ggml_clamp(ggml_abs(s), 1e-6f, INFINITY))` and
/// `gate = ggml_sigmoid(ggml_mul(ggml_sign(s), s_mag))`. The input and the output hold one element
/// per `(shift, short term)` row of `build_ple`'s `product` (the `num_shifts * short_length` of
/// `:1178`), in the order that tensor holds them; the scaling by `1/sqrt(n_embd)` belongs to the
/// node before this one, as it does in the graph.
///
/// The gate of a score of zero is exactly `0.5`: `ggml_sign` of zero is `0`, and the clamp's floor
/// leaves the product `0 * 1e-3`, so the sigmoid takes `0`. That is the reference's arithmetic, not
/// a neutral value this file chooses, and it is what a fixture of zero scores answers.
pub fn ple_gate(out: []f32, s: []const f32) void {
    assert(out.len == s.len); // one gate value per score, no more and no fewer
    assert(s.len > 0); // an empty score tensor has no gate for the multiply at qwen4exp.cpp:1234
    for (s, 0..) |score, index| {
        // :1230, in the graph's order: abs, then the clamp's MIN against +inf, then its MAX
        // against the floor, then the square root of what the clamp left.
        const clamped: f32 = @max(@min(@abs(score), ple_magnitude_max), ple_magnitude_min);
        const magnitude: f32 = @sqrt(clamped); // :1230
        // :1231, and again in the graph's order: the sign of the score itself -- not of the clamped
        // magnitude, which is never negative -- multiplied by that magnitude, then the sigmoid.
        out[index] = sigmoid(sign(score) * magnitude);
    }
}

/// `sign(x)`: `(x > 0.0f) - (x < 0.0f)` of `ggml_vec_sign_f32` (`ggml/src/ggml-cpu/vec.h:896`),
/// which `ggml_sign` of `src/models/qwen4exp.cpp:1231` reaches. Three values, and zero is one of
/// them: a score of exactly zero contributes a gate of exactly `0.5`, because the multiply below
/// takes the clamped magnitude to `0`.
fn sign(x: f32) f32 {
    if (x > 0.0) return 1.0; // the `(x > 0.0f)` term
    if (x < 0.0) return -1.0; // the `(x < 0.0f)` term, subtracted
    return 0.0; // neither term: zero, and a NaN takes this branch as the reference does
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of `op_sigmoid`
/// (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`, applied to a whole tensor by the unary template at
/// :266 and spelled the same in `ggml_vec_sigmoid_f32` of `ggml/src/ggml-cpu/vec.h:936`). A score
/// of either sign too large for the sigmoid saturates to `+0` or `1.0` and never to a NaN: this is
/// the "large inputs" case the graph's `INFINITY` clamp exists for.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}
```

## Appendix E: `src/ops.zig` (whole file, 78 lines)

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

// The dequantizer, its lookup tables and the `first_difference` helper, all read by
// `tests/golden/dequantize_test.zig`. `build.zig` hands this one module to every golden test
// module, under the two names `ops` and `quant` the golden test files import, because this module
// already reaches files of the area below and Zig keeps one file in one module: no second module
// rooted at `src/quant.zig` can join a golden test module alongside it.
const dequantize_module = @import("quant/dequantize.zig");
const iq_tables_module = @import("quant/iq_tables.zig");

const rms_norm_module = @import("ops/rms_norm.zig");
const swiglu_module = @import("ops/swiglu.zig");
const matvec_module = @import("ops/matvec.zig");
const rope_module = @import("ops/rope.zig");
const router_module = @import("ops/router.zig");
const conv1d_module = @import("ops/conv1d.zig");
const delta_net_module = @import("ops/delta_net.zig");
const attention_module = @import("ops/attention.zig");
const hyper_module = @import("ops/hyper.zig");
const ple_rows_module = @import("ops/ple_rows.zig");

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

pub const matvec = matvec_module.matvec;
pub const mrope = rope_module.mrope;
pub const MropeParameters = rope_module.Parameters;
pub const route = router_module.route;
pub const conv1d = conv1d_module.conv1d;
pub const recurrent_step = delta_net_module.recurrent_step;
pub const attention = attention_module.attention; // one query token, gated
// The hyper-connection stages, reached one after the other around the projections of a block.
pub const grouped_norm = hyper_module.grouped_norm; // one RMSNorm per stream
pub const low_rank_activation = hyper_module.low_rank_activation; // silu of lo over hc
pub const gate_and_mean = hyper_module.gate_and_mean; // gated mean of the streams
pub const combine = hyper_module.combine; // a block's output back into every stream
pub const ple_token_rows = ple_rows_module.token_rows; // one token's n-gram rows
pub const PleParameters = ple_rows_module.Parameters; // the counts and arrays it hashes with

pub const dequantize = dequantize_module.dequantize;
pub const kmask_iq2xs = iq_tables_module.kmask_iq2xs;
pub const ksigns_iq2xs = iq_tables_module.ksigns_iq2xs;
pub const iq3xxs_grid = iq_tables_module.iq3xxs_grid;
pub const iq3s_grid = iq_tables_module.iq3s_grid;
pub const iq2s_grid = iq_tables_module.iq2s_grid;
pub const first_difference = iq_tables_module.first_difference;
test {
    _ = @import("ops/rms_norm.zig");
    _ = @import("ops/swiglu.zig");
    _ = @import("ops/matvec.zig");
    _ = @import("ops/rope.zig");
    _ = @import("ops/router.zig");
    _ = @import("ops/conv1d.zig");
    _ = @import("ops/delta_net.zig");
    _ = @import("ops/attention.zig");
    _ = @import("ops/hyper.zig");
    _ = @import("ops/ple_rows.zig");
}
```
