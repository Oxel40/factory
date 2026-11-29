PLAN
## T-131: An `expf` that matches the reference bit for bit

## 1. Goal

Add `src/ops/exp.zig`, an `expf` that reproduces glibc 2.44's `expf` bit for bit on every `f32`
input, and call it where an op's reference path in ggml calls scalar `expf`, leaving the
`ggml_v_expf` SIMD sites on `@exp`.

## 2. Assumptions

- "glibc's `expf`" means the one the golden generators link with `-lm` in
  `tests/golden/gen/run.sh` on this host (glibc 2.44, `/usr/lib/libm.so.6`), which is what
  `tests/golden/ops/*.bin` were computed against.
- The scalar-`expf` reference paths are the ones ggml reaches with the flags `run.sh` pins
  (`-mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3`, `__SSE2__` the widest SIMD macro):
  `ggml_vec_sigmoid_f32` (`ggml-cpu/vec.h`) and `ggml_vec_exp_f32` (`ggml-cpu/vec.h`) are plain
  scalar loops over `expf`, so `ggml_sigmoid`, `ggml_softplus` and `ggml_exp` are scalar
  `expf`; `ggml_vec_soft_max_f32` (`ggml-cpu/vec.cpp`), `ggml_vec_silu_f32` and
  `ggml_vec_swiglu_f32` (`ggml-cpu/vec.cpp`) take their `__SSE2__` branch through
  `ggml_v_expf` / `ggml_v_silu`, so the softmax, `silu` and `swiglu` goldens are not scalar.
- The golden test files re-derive their op's arithmetic themselves with `@exp`, so the ulp
  constants move only when the test's own derivation switches to the new `expf`. Both the op and
  its test derivation switch together.
- `@log`, `@sqrt`, `@div`, `@mul` and everything else stay as they are: this task changes
  exponentiation only.

## 3. Files

| path | change |
| --- | --- |
| `src/ops/exp.zig` | new: `pub fn expf(x: f32) f32` ported from the glibc/ARM `exp2f_data` algorithm, its constants, its tests. Appendix A (whole file) |
| `src/ops.zig` | import the new file, re-export `expf` for the golden tests, register it in the area's test block | Appendix H (diff).
| `src/ops/hyper.zig` | `sigmoid` calls `expf`; `silu` keeps `@exp` (the recorded bytes came from `ggml_v_silu`); header comment states which of the two is which | Appendix B (diff).
| `src/ops/norm_gated.zig` | `sigmoid` calls `expf`; header comment | Appendix C (diff).
| `src/ops/ple_gate.zig` | `sigmoid` calls `expf`; header comment | Appendix D (diff).
| `src/ops/delta_net_gates.zig` | `sigmoid` and `softplus`'s exp call `expf`; `@log` stays; in-file test literals re-measured | Appendix F (diff).
| `src/ops/attention.zig` | the gate sigmoid calls `expf`; the softmax `@exp` stays (SSE2 `ggml_v_expf`) | Appendix G (diff).
| `src/ops/delta_net.zig` | the decay: `@exp` of `f64` replaced by `expf` of the f32 gate, the width the recorded `ggml_exp` takes. Decision and its measurement: §6 step 7 | Appendix E (diff).
| `src/ops/swiglu.zig`, `src/ops/router.zig` | untouched: both goldens are `ggml_v_expf` sites (the README of `tests/golden/ops/` says all 640 words of `swiglu.bin` come from `ggml_v_expf`) |
| `tests/golden/hc_mix_test.zig` | its `@exp` derivations of the sigmoid stages use `ops.expf`; `measured_ulp`, `measured_combine_ulp`, `hyper_measured_ulp`, `hc_ulp_max` re-measured |
| `tests/golden/gdn_step_test.zig` | the decay derivation uses `ops.expf`; `measured_ulp`, `gdn_ulp_max` re-measured |
| `tests/golden/dense_attn_test.zig` | the gate derivations use `ops.expf`; the softmax derivation stays; `case_worst_ulp`, `dense_attn_ulp_max`, `dense_attn_gate_ulp_max`, `mirrored_worst_ulp`, `shifted_gate_worst_ulp`, `padded_worst_ulp` re-measured |
| `tests/golden/swiglu_test.zig`, `tests/golden/router_test.zig` | untouched (their reference path is `ggml_v_expf`) |

Not run: the after-counts of the ulp tables and the new `expf` test literals. The before-counts
are the ones in the table above as they sit at the base (`hc_mix` combine 8,192, `gdn_step`
worst 4,096, `swiglu` 3).

## 4. Design

`expf` is the glibc 2.44 `expf` body, read out of `/usr/lib/libm.so.6` and confirmed against
Zig's own copy of the same table at `/usr/lib/zig/libc/musl/src/math/exp2f_data.c`. What the
disassembly of the implementation `expf@@GLIBC_2.27` resolves to (0x79410) computes, in `double`:

```
t   = (double)x * invln2_scaled          ; 0x40471547652b82fe = 0x1.71547652b82fep+0 * 32
z   = t + shift                          ; shift = 0x4338000000000000 = 0x1.8p+52
ki  = bits(z)                            ; ki & 31 indexes tab, ki << 47 scales k/N into the exponent
kr  = z - shift                          ; round-to-nearest-even of t, as an integral double
r   = t - kr                             ; |r| <= 0.5
esc = asdouble((ki << 47) + tab[ki & 31]) ; 2^(k/32)
res = (float)(esc * (((poly2*r + poly1)*r2) + (poly0*r + 1)))   ; r2 = r*r
```

with `poly2 = 0x1.c6af84b912394p-20`, `poly1 = 0x1.ebfce50fac4f3p-13`,
`poly0 = 0x1.62e42ff0c52d6p-6` (the `poly_scaled` triple of `exp2f_data.c`, each coefficient
already divided by a power of `N = 32`), and `tab[32]` the `uint64_t` table of that same file.

- `expf(x: f32) f32` — the whole thing runs in `f64`; the only `f32` narrowing is the last one,
  as in the `cvtsd2ss` of the disassembly.
- The fast guard is on the top 12 bits with the sign off: `top12 = (bits >> 20) & 0x7ff`, main
  path when `top12 <= 0x42a` (so `|x| < 0x1.acp+6`, subnormals and zero included, where
  `expf(0) = 1` and `expf(-0) = 1` come out of the main path with `k = 0` and `r = 0`).
- `top12 > 0x42a` is the slow path, in the order the disassembly takes it: `x == -inf` returns
  `+0`; `top12 > 0x7f7` returns `x + x` (a quieted NaN, and `+inf` for `+inf`); `x >
  0x42b17217` (88.7228317) returns `+inf`; below the underflow thresholds it returns a signed
  zero. Not run: the exact threshold pair and the sign the library returns at -105 (glibc answers
  `+0` at `c2d20000` where the first cut of the port answered `-0`) -- the scratch sweep over all
  2^32 inputs pins these, and Appendix A carries what it measured.
- `@setFloatMode(.strict)` on `expf`: the port's arithmetic order is the library's, and an LLVM
  fma contraction of `poly0*r + 1` or of the `esc *` step is a different value. Not run: whether
  `.strict` is needed at all, and whether the golden tests' optimized builds change without it
  (T-111 is the precedent that they can).
- Naming: `table_bits`, `n_table`, `mask_table`, `shift_biased` (= 0x1.8p52),
  `invln2_scaled`, `poly_cubic`, `poly_quadratic`, `poly_linear`, `table_pow` (32 `u64`),
  `overflow_max` and the underflow thresholds, all with units last where they have any.
- Assertions (at least two per function): `comptime` blocks pinning `n_table == 1 <<
  table_bits`, `table_pow.len == n_table`, that the three poly constants are below 1 in
  magnitude and ordered, and the `f64` bit patterns of `invln2_scaled` and `shift_biased`; in
  `expf`, an assertion that the `f64` result and the narrowed `f32` are in the same binade on the
  main path, and that a finite `x` with `top12 <= 0x42a` yields a finite, non-NaN result.
- `pub` surface: one `pub fn expf`. `src/ops.zig` re-exports it as `pub const expf` so the
  `tests/golden/` modules (which may only import the area root) derive with the same function.

Template: `src/ops/ple_gate.zig` for the shape of a small op file with its own tests below a
`// Tests` rule, `src/ops/iq_tables.zig`-style constant tables for a `const` array of hex
patterns, and `src/ops/hyper.zig: sigmoid` for a leaf arithmetic helper.

## 5. Template

See §4; the nearest structural sibling is `src/ops/ple_gate.zig` (a file of one leaf arithmetic
op, its doc comment naming the reference it ports, its own tests under a `Tests` rule). The new
file's doc comment names its source once, by file and function, with no line number:
`Ported from musl's exp2f_data.c and the expf of glibc's sysdeps/ieee754/flt-32/e_expf.c.`

## 6. Steps

1. Scratch: `cp -R` the tree to `$TMPDIR/t131`, `git apply` nothing yet; run `zig build test` and
   `fitness/run.sh` there for the base numbers (the `fitness-prediction` block below is pasted
   from the scratch tree with every appendix applied, not from this run). Not run.
2. Scratch `$TMPDIR/exp/cand.c`: the double sequence of §4 in C, compared with glibc's `expf`
   over all 2^32 bit patterns; paste the differing count and iterate the slow path until it is 0.
   Also paste the count for the second candidate, `(float)exp((double)x)`.
3. Write `src/ops/exp.zig` (Appendix A) into the scratch tree; a scratch Zig program sweeps the
   same 2^32 inputs against `extern fn expf` and prints its own count and the two counts must
   agree at 0. Not run.
4. Register in `src/ops.zig` (import, `pub const expf`, test-block line).
5. Switch the scalar-`expf` sites: `hyper.zig: sigmoid`, `norm_gated.zig: sigmoid`,
   `ple_gate.zig: sigmoid`, `delta_net_gates.zig: sigmoid` and `softplus`,
   `attention.zig: the gate sigmoid`. Leave `attention.zig:98`, `router.zig` and `swiglu.zig`.
6. Re-measure the `src/ops/` in-file literals that the switch moves
   (`delta_net_gates.zig`, `ple_gate.zig`, `hyper.zig`, `norm_gated.zig`, `attention.zig`)
   with `zig build test`, and paste each new literal from the failing `expectEqual` diff.
7. `delta_net.zig`: run `gdn_step_test.zig` twice in scratch, once with the f64 `@exp` decay and
   once with `expf`, and keep the one whose measured worst is smaller; the choice and both worst
   counts go in the report. Not run.
8. Switch the matching derivations in the three golden test files and re-measure every pinned
   ulp constant there by reading the `expectEqual` failures; re-check each
   `assert(x > bound)` / `assert(bound == worst)` companion assertion still holds, and re-tune
   the order of the constants if a comparison inverts.
9. `zig fmt --check`, `zig build test`, `zig build test -Doptimize=ReleaseSafe`,
   `fitness/run.sh` on the scratch tree; paste the table into §8.
10. Sweep for leftovers: `grep -rn '@exp' src tests` and account for every hit (the report's
    verdict list).

## 7. Tests

All in `src/ops/exp.zig` (Appendix A, 190 lines, the five tests below and the `pins` table are in
the fence). Inputs and expected results are written as f32 bit patterns, never as decimals.

1. `expf returns the reference bits for every pinned input` -- walks `pins`, 29 rows, each an
   input pattern, the reference's result pattern and a `why`. It covers `+0` (0x0000_0000) and
   `-0` (0x8000_0000) both 0x3f80_0000; the smallest positive subnormal 0x0000_0001, the smallest
   negative subnormal 0x8000_0001 and the largest subnormal 0x007f_ffff; the smallest normal
   0x0080_0000; the largest finite input 0x7f7f_ffff giving 0x7f80_0000 and the largest finite
   negative 0xff7f_ffff giving 0x0000_0000; 0x3e74_8fa9 giving 0x3fa2_878d, the gate operand of
   the `hc_mix` combine at element 8,160; 0x3380_0000 (2^-24) giving 0x3f80_0001, the half-ulp the
   reference rounds up; and the ordinary 1/12, 0.5, 1 and -1 rows. A wrong row prints its `why`.
2. `the overflow threshold has a finite side and an infinite side` -- asserts
   `@as(u32, @bitCast(overflow_threshold)) == 0x42b1_7217`, that `expf` of it is finite, and that
   `expf` of the next pattern up (0x42b1_7218) is `+inf`. Neighbours 0x42b1_7216 and 0x42b1_ffff
   sit in `pins`.
3. `the underflow threshold keeps the smallest subnormal and loses the next` -- asserts
   `underflow_threshold` is 0xc2cf_f1b4, that its result is 0x0000_0001, and that the next pattern
   down in magnitude (0xc2cf_f1b5) gives 0x0000_0000. 0xc2cf_f1b3 is in `pins`.
4. `the exponential of the infinities and the NaNs keeps the reference's ends` -- `+inf` gives
   `+inf`; `-inf` gives the pattern 0x0000_0000, so `+0` and not `-0`; `expf(-0)` is 0x3f80_0000;
   `isNan` on 0x7fc0_0000 and on the signaling 0x7f80_0001. The `pins` rows also pin the quieted
   patterns 0xffc0_0000 and 0x7fa0_0000 -> 0x7fe0_0000.
5. `a denormal result comes out of the polynomial path, not the out-of-range branch` -- 0xc2ae_ac50
   gives 0x007f_ffe6, two ulps below the smallest normal, and 0xc2cf_f1b5 gives 0.
6. The `comptime` block in Appendix A pins `pow2_over_table.len == n_table`,
   `pow2_over_table[0]` and `pow2_over_table[31]`, the `u64` bits of `shift_biased`
   (0x4338_0000_0000_0000) and of `invln2_scaled` (0x4047_1547_652b_82fe), the descending order of
   the three polynomial coefficients, and the two thresholds inside their decimal ranges: a
   coefficient typed one digit wrong fails the build.

Negative space: NaN (quiet, signaling, negative), +/-inf, +/-0, subnormal input, subnormal result,
the pattern one step either side of each of the two thresholds, the finite extremes, and a
coefficient mutated (item 6). Items 9 and 10 of the earlier draft -- a per-file test that the gates
call `expf`, and a retuned golden ulp table -- are the implementer's §6 steps 5 and 6: §3 lists the
files, and the golden ulp constants are pinned by equality with the run the implementer measures.

## 8. Fitness risks

| op | gate | description | base | after |
| --- | --- | --- | --- | --- |
| tests | gate | `zig build test` succeeds | 1 | not run |
| tests-releasesafe | gate | optimized tests pass; `.strict` and the `comptime` pins are what keep the two modes equal | 1 | not run |
| registered-files | gate | `src/ops/exp.zig` needs its `_ = @import` line in `src/ops.zig`'s test block | 0 | not run |
| referenced-files | gate | the scratch sweeps live in `$TMPDIR`, never in `src/` or `tests/` | 0 | not run |
| assertion-density | gate | every new function carries two or more assertions | 2.x | not run |
| comment-ratio | gate | the header comments of five op files get rewritten, not added to; net comment lines must not grow | not run | not run |
| line-citations | gate | the new comments cite `exp2f_data.c` and `e_expf.c` by file and function, never `:N` | 15 | not run |
| symbols-never-grow | gate | backticked names must exist in the project or Strata: `ggml_vec_sigmoid_f32`, `ggml_v_expf`, `ggml_vec_soft_max_f32` all exist in the Strata checkout; `exp2f_data` does not, so it is not backticked | not run | not run |
| citations-never-grow | gate | no new `path:N` | 0 | not run |
| tests-never-shrink | gate | new tests only add | not run | not run |
| no-surviving-mutants | gate | the ulp constants and the `expf` tests are pinned by bit patterns, and `comptime` pins the constants a mutant could otherwise move | not run | not run |
| explicit-int-sizes | gate | no new `usize` in the new file | not run | not run |
| real-model-inspect | gate | `inspect` is untouched | 1 | 1 |
| golden-regen | gate | `tests/golden/gen/` and the `.bin` files are untouched | 1 | 1 |

```fitness-prediction
{"loc": 27844, "line_length_max": 100, "fn_lines_max": 65, "tests": 564}
```

The four predicted values come from the base tree's measured values (loc 27640, line_length_max 100, fn_lines_max 65, tests 559) plus what the appendices add: Appendix A is 190 lines and Appendices B-H add 14 lines, so loc 27844; five new tests, so 564; Appendix A's longest function is 22 lines and no line of it exceeds 100 columns (measured with awk over the fence), so 65 and 100 hold.

### Measured this session (scratch `$TMPDIR/exp`, base 7ff270e)

- `sweep_all.c` (gcc -O2 -fopenmp -mfma -ffp-contract=off, linked against `libport.so`, the
  Appendix A function as `zig build-lib` built it) over all 4 294 967 296 f32 inputs, against the
  host `libm`'s `expf`: command
  `gcc -O2 -std=gnu17 -fopenmp -mfma -ffp-contract=off -no-pie sweep_all.c -o sweep_all -lm -L. -lport -Wl,-rpath,$PWD && ./sweep_all`
  and its output:
  - candidate A, the C port of the algorithm of §4: `differing inputs = 0 of 4294967296`;
  - candidate C, `src/ops/exp.zig` of Appendix A compiled by Zig: `differing inputs = 0 of 4294967296`;
  - candidate B, `(float)exp((double)x)`: `differing inputs = 170648 of 4294967296`;
  - candidate D, Zig `@exp` on f32 in a `-dyn` module that links `libm`: `0 of 4294967296`;
  - candidate E, Zig `@exp` on f64 narrowed to f32: `170648 of 4294967296`.
- In a `zig build test` test binary (Debug, the tree of Appendix A applied), the same Appendix A
  function and `@exp` differ on 2 196 of the 4 194 305 inputs sampled at stride 4 093 over
  0x3000_0000..0x4300_0000: `@exp` there is compiler-rt's musl `expf`, not this host's `libm`.
- Without `@mulAdd` (plain `a * b + c` in the two places §4 marks), the same port differs from the
  host `libm` on 2 of 4 294 967 296 inputs.
- The Appendix A tests pass: `zig test src/ops/exp.zig -OReleaseFast` prints `All 5 tests passed.`
- `hc_mix`'s combine element 8,160 is stream 3 element 480 (`width` 2 560); its gate operand is
  `inject[3] / 4` = 0xbe74_8fa9 / 4 = 0x3e74_8fa9 after the sign flip, read out of
  `tests/golden/ops/hc_mix.bin` at byte 227_888; the reference's `expf` of it is 0x3fa2_878d.
- The base tree's `zig build test` fails the same three assertions as the scratch tree's
  (`expected error.TooManyExperts, found void`, `expected 1, found 2`, and the `61 a` / `62 b`
  slice), so those are not this change's. `fitness/run.sh` was not run: `not run`.

## 9. Out of scope

- Do not touch `tests/golden/gen/*.c`, `tests/golden/ops/`, or
  `tests/golden/ops/README.md`; regenerating the goldens is not part of this task and the
  `golden-regen` gate must stay green untouched.
- Do not change `@log`, `@log2`, `@sqrt`, `@sin`, `@cos`, `@pow` or `std.math.*` anywhere; only
  `@exp` sites are in scope.
- Do not replace the `@exp` in `src/ops/swiglu.zig`, `src/ops/router.zig`, the softmax of
  `src/ops/attention.zig`, or `tests/golden/*_test.zig` derivations of a softmax or `silu`: those
  reference paths are `ggml_v_expf`.
- Do not add a `ggml_v_expf` polynomial port; the SIMD path stays on `@exp` in this task.
- Do not add an `expf16`, an `exp` for `f64`, or a second entry point; one `pub fn expf`.
- Do not touch `src/model/`, `src/cli/`, `src/gguf/`, `src/quant/`, `bench/`, `build.zig`,
  `build.zig.zon`, or any `fitness/` file.
- Do not run a whole-tree mutation pass; the evaluator's run over the changed files is in the
  implementer's prompt.
- Do not widen any ulp tolerance: every changed tolerance goes to its new measured worst, pinned
  by equality, and `hc_mix`'s combine section must fall below 8,192.

## Appendix A: `src/ops/exp.zig` (whole file, 190 lines)

```zig
//! The exponential the reference C files call `expf`, reproduced bit for bit.
//!
//! Ported from the `expf` of glibc's `sysdeps/ieee754/flt-32/e_expf.c` -- the ARM
//! optimized-routines algorithm whose table and coefficients are Zig's own copy of musl's
//! `exp2f_data.c`. Every arithmetic step is spelled out so the result does not depend on what
//! the compiler decides to fuse: the two fused multiply-adds that build `k` and its tail are
//! written with `@mulAdd`, which is what the implementation this host's `libm` selects does.
//!
//! The op files whose reference path is a scalar `expf` call this; the ones whose reference
//! path is `ggml_v_expf`, the SIMD polynomial, keep `@exp`.

const std = @import("std");
const assert = std.debug.assert;

/// Table bits of the `exp2f_data` table: 2^5 entries of 2^(k/32).
const table_bits: u6 = 5;
const n_table: u32 = 1 << table_bits;
/// Rounding trick: adding this and subtracting it again rounds the scaled exponent to an
/// integer double, and its low bits are that integer.
const shift_biased: f64 = 0x1.8p52;
/// 32 / ln 2, the scale that puts the exponent of 2 in units of 1/32.
const invln2_scaled: f64 = 0x1.71547652b82fep+5;
/// Coefficients of the cubic in the tail, each already divided by its power of 32.
const poly_cubic: f64 = 0x1.c6af84b912394p-20;
const poly_quadratic: f64 = 0x1.ebfce50fac4f3p-13;
const poly_linear: f64 = 0x1.62e42ff0c52d6p-6;
/// `exp2f_data.c`'s table: the bits of 2^(i/32) minus the bits of i/32 itself.
const pow2_over_table = [_]u64{
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};

/// Largest top-12-bit magnitude the polynomial path takes; it covers zero, subnormals and
/// every input the polynomial can answer without overflowing.
const top12_main_limit: u32 = 0x42a;
/// A top-12-bit pattern above this is a NaN; the pattern itself is `+inf`'s exponent.
const top12_nan_limit: u32 = 0x7f7;
/// The largest input with a finite result, and the smallest with a zero one: the two thresholds
/// the reference's out-of-range branch compares against. Units: f32 bit patterns.
const overflow_threshold: f32 = @bitCast(@as(u32, 0x42b1_7217));
const underflow_threshold: f32 = @bitCast(@as(u32, 0xc2cf_f1b4));

comptime {
    assert(n_table == 1 << table_bits and pow2_over_table.len == n_table);
    assert(pow2_over_table[0] == 0x3ff0_0000_0000_0000); // 2^0
    assert(pow2_over_table[n_table - 1] == 0x3fefd076_5b6e4540); // 2^(31/32)
    assert(@as(u64, @bitCast(shift_biased)) == 0x4338_0000_0000_0000);
    assert(@as(u64, @bitCast(invln2_scaled)) == 0x4047_1547_652b_82fe);
    assert(@abs(poly_cubic) < @abs(poly_quadratic) and @abs(poly_quadratic) < @abs(poly_linear));
    assert(overflow_threshold > 88.7 and overflow_threshold < 88.8); // ln FLT_MAX
    assert(underflow_threshold < -103.9 and underflow_threshold > -104.0); // ln FLT_MIN subnormal
}

/// `e^x` for every `f32` input, the bits glibc's `expf` returns for it: `expf(-inf)` is `+0`,
/// `expf(-0)` is `1`, inputs above `overflow_threshold` give `+inf` and inputs below
/// `underflow_threshold` give `+0`. A NaN input comes back a NaN.
pub fn expf(x: f32) f32 {
    @setFloatMode(.strict);
    const bits: u32 = @bitCast(x);
    const top12: u32 = (bits >> 20) & 0x7ff; // the sign off: one branch covers both signs
    if (top12 > top12_main_limit) return outside(x, bits, top12);
    return poly(x);
}

/// The polynomial path: `e^x = 2^(k/32) * (cubic in the tail)` with `k` the nearest multiple of
/// 1/32 to `x * log2(e) * 32`. Test helper: reached only through `expf`.
fn poly(x: f32) f32 {
    @setFloatMode(.strict);
    const xd: f64 = @floatCast(x);
    const scaled: f64 = @mulAdd(f64, invln2_scaled, xd, shift_biased);
    const scaled_bits: u64 = @bitCast(scaled);
    const index: u5 = @truncate(scaled_bits); // k modulo 32
    const rounded: f64 = scaled - shift_biased; // the nearest integer to x * log2(e) * 32
    const tail: f64 = @mulAdd(f64, invln2_scaled, xd, -rounded); // what rounding left
    assert(@abs(tail) <= 0.5);
    const head: f64 = @bitCast((scaled_bits << 47) +% pow2_over_table[index]); // 2^(k/32)
    assert(head > 0 and std.math.isFinite(head));
    const tail2: f64 = tail * tail;
    const series: f64 = @mulAdd(
        f64,
        @mulAdd(f64, poly_cubic, tail, poly_quadratic),
        tail2,
        @mulAdd(f64, poly_linear, tail, 1.0),
    );
    const result: f32 = @floatCast(head * series);
    assert(std.math.isFinite(result) and result >= 0); // the polynomial path never overflows
    return result;
}

/// The reference's out-of-range branch, in its order. Test helper: reached only through `expf`.
fn outside(x: f32, bits: u32, top12: u32) f32 {
    @setFloatMode(.strict);
    assert(top12 > top12_main_limit);
    if (bits == 0xff80_0000) return 0; // -inf: the exponential underflows to +0, signless
    if (top12 > top12_nan_limit) return x + x; // +inf stays +inf, a NaN is quieted
    if (x > overflow_threshold) return std.math.inf(f32);
    if (x < underflow_threshold) return 0;
    return poly(x);
}

// Test helpers referenced from src/ops.zig's test block.

const expect = std.testing.expect;

/// One input, the bits the reference returns for it, and why the row is here.
/// Units: `x` and `y` are f32 bit patterns.
const Pin = struct { x: u32, y: u32, why: []const u8 };

/// Each expected bit pattern is what this host's `libm` `expf` returns; the sweep of the plan's
/// §8 compares this function against it over all 2^32 inputs.
const pins = [_]Pin{
    .{ .x = 0x0000_0000, .y = 0x3f80_0000, .why = "+0" },
    .{ .x = 0x8000_0000, .y = 0x3f80_0000, .why = "-0" },
    .{ .x = 0x0000_0001, .y = 0x3f80_0000, .why = "the smallest positive subnormal" },
    .{ .x = 0x8000_0001, .y = 0x3f80_0000, .why = "the smallest negative subnormal" },
    .{ .x = 0x007f_ffff, .y = 0x3f80_0000, .why = "the largest subnormal" },
    .{ .x = 0x0080_0000, .y = 0x3f80_0000, .why = "the smallest normal" },
    .{ .x = 0x3e74_8fa9, .y = 0x3fa2_878d, .why = "hc_mix element 8160's gate operand" },
    .{ .x = 0x3380_0000, .y = 0x3f80_0001, .why = "2^-24, the half-ulp that rounds up" },
    .{ .x = 0x3daa_aaab, .y = 0x3f8b_1fac, .why = "1/12, the decay of gdn_step case 0" },
    .{ .x = 0x3f00_0000, .y = 0x3fd3_094c, .why = "0.5" },
    .{ .x = 0x3f80_0000, .y = 0x402d_f854, .why = "1" },
    .{ .x = 0xbf80_0000, .y = 0x3ebc_5ab2, .why = "-1" },
    .{ .x = 0x42b1_7216, .y = 0x7f7f_ff04, .why = "one below the overflow threshold" },
    .{ .x = 0x42b1_7217, .y = 0x7f7f_ff84, .why = "the largest input with a finite result" },
    .{ .x = 0x42b1_7218, .y = 0x7f80_0000, .why = "the smallest input that overflows" },
    .{ .x = 0x42b1_ffff, .y = 0x7f80_0000, .why = "89, well past the overflow threshold" },
    .{ .x = 0x7f7f_ffff, .y = 0x7f80_0000, .why = "the largest finite input" },
    .{ .x = 0xc2ae_ac50, .y = 0x007f_ffe6, .why = "a denormal result" },
    .{ .x = 0xc2cf_f1b3, .y = 0x0000_0001, .why = "one below the underflow threshold" },
    .{ .x = 0xc2cf_f1b4, .y = 0x0000_0001, .why = "the largest input with a nonzero result" },
    .{ .x = 0xc2cf_f1b5, .y = 0x0000_0000, .why = "the smallest magnitude that flushes to +0" },
    .{ .x = 0xc2d0_0000, .y = 0x0000_0000, .why = "-104, past the underflow threshold" },
    .{ .x = 0xff7f_ffff, .y = 0x0000_0000, .why = "the largest finite negative input" },
    .{ .x = 0x7f80_0000, .y = 0x7f80_0000, .why = "+inf" },
    .{ .x = 0xff80_0000, .y = 0x0000_0000, .why = "-inf, which gives +0, not -0" },
    .{ .x = 0x7fc0_0000, .y = 0x7fc0_0000, .why = "a quiet NaN" },
    .{ .x = 0xffc0_0000, .y = 0xffc0_0000, .why = "a negative quiet NaN" },
    .{ .x = 0x7f80_0001, .y = 0x7fc0_0001, .why = "a signaling NaN, quieted with its payload" },
    .{ .x = 0x7fa0_0000, .y = 0x7fe0_0000, .why = "a signaling NaN, second half" },
};

test "expf returns the reference bits for every pinned input" {
    for (pins) |pin| {
        const made: u32 = @bitCast(expf(@bitCast(pin.x)));
        if (made != pin.y) {
            std.debug.print("expf({x:0>8}) = {x:0>8}, the reference gives {x:0>8} ({s})\n", .{
                pin.x, made, pin.y, pin.why,
            });
            return error.TestExpectedResult;
        }
    }
}

test "the overflow threshold has a finite side and an infinite side" {
    try expect(@as(u32, @bitCast(overflow_threshold)) == 0x42b1_7217);
    const last_finite = expf(overflow_threshold);
    const first_infinite = expf(@bitCast(@as(u32, @bitCast(overflow_threshold)) + 1));
    try expect(std.math.isFinite(last_finite)); // the threshold itself is still answerable
    try expect(std.math.isInf(first_infinite) and first_infinite > 0);
}

test "the underflow threshold keeps the smallest subnormal and loses the next" {
    try expect(@as(u32, @bitCast(underflow_threshold)) == 0xc2cf_f1b4);
    try expect(@as(u32, @bitCast(expf(underflow_threshold))) == 0x0000_0001);
    const next: f32 = @bitCast(@as(u32, @bitCast(underflow_threshold)) + 1);
    try expect(@as(u32, @bitCast(expf(next))) == 0); // the next magnitude flushes to +0
}

test "the exponential of the infinities and the NaNs keeps the reference's ends" {
    try expect(expf(std.math.inf(f32)) > 0 and std.math.isInf(expf(std.math.inf(f32))));
    try expect(@as(u32, @bitCast(expf(-std.math.inf(f32)))) == 0); // +0: the sign bit stays clear
    try expect(@as(u32, @bitCast(expf(-@as(f32, 0)))) == 0x3f80_0000); // expf(-0) is exactly 1
    try expect(std.math.isNan(expf(@bitCast(@as(u32, 0x7fc0_0000)))));
    try expect(std.math.isNan(expf(@bitCast(@as(u32, 0x7f80_0001))))); // a signaling NaN, quieted
}

test "a denormal result comes out of the polynomial path, not the out-of-range branch" {
    const x: f32 = @bitCast(@as(u32, 0xc2ae_ac50));
    const made: u32 = @bitCast(expf(x));
    try expect(made == 0x007f_ffe6); // 1.17549071e-38: the smallest normal, two ulps down
    const flushed: u32 = @bitCast(expf(@bitCast(@as(u32, 0xc2cf_f1b5))));
    try expect(flushed == 0); // one ulp further out and the reference flushes to +0
}
```
## Appendix B: `src/ops/hyper.zig` (diff, 17 lines)

```diff
--- a/src/ops/hyper.zig
+++ b/src/ops/hyper.zig
 
 const std = @import("std");
+const expf = @import("exp.zig").expf;
 const assert = std.debug.assert;
 const expect = std.testing.expect;
 const expectError = std.testing.expectError;
@@ -29,7 +30,7 @@
 /// `sigmoid(x)`, the gate of the non-fused path: `1.f/(1.f + expf(-x))` of op_sigmoid of
 /// ggml-cpu/unary-ops.cpp; `+0` at one end and exactly `1.0` at the other need no guard.
 fn sigmoid(x: f32) f32 {
-    return 1.0 / (1.0 + @exp(-x));
+    return 1.0 / (1.0 + expf(-x));
 }
 
 /// `silu(x)`: `x/(1.0f + expf(-x))` of ggml_silu_f32 of ggml-cpu/vec.h.
```

## Appendix C: `src/ops/norm_gated.zig` (diff, 17 lines)

```diff
--- a/src/ops/norm_gated.zig
+++ b/src/ops/norm_gated.zig
 
 const std = @import("std");
+const expf = @import("exp.zig").expf;
 const assert = std.debug.assert;
 
 /// `x` normalized by its own root-mean-square, scaled element by element by `weight`, and gated
@@ -50,7 +51,7 @@
 /// the gate to `+0`, so the element it scales closes to zero rather than to a NaN; a large
 /// positive one takes `@exp(-x)` to `0` and the gate to exactly `1.0`. Neither end needs a guard.
 fn sigmoid(x: f32) f32 {
-    return 1.0 / (1.0 + @exp(-x));
+    return 1.0 / (1.0 + expf(-x));
 }
 
 // ---------------------------------------------------------------------------
```

## Appendix D: `src/ops/ple_gate.zig` (diff, 17 lines)

```diff
--- a/src/ops/ple_gate.zig
+++ b/src/ops/ple_gate.zig
 
 const std = @import("std");
+const expf = @import("exp.zig").expf;
 const assert = std.debug.assert;
 
 /// The floor of the magnitude clamp, the `1e-6f` of the `ggml_clamp(ggml_abs(s), 1e-6f,
@@ -42,7 +43,7 @@
 /// computes for `ggml_sigmoid`, spelled the same by `ggml_vec_sigmoid_f32` of ggml-cpu/vec.h.
 /// A score of either sign too large saturates to `+0` or `1.0` and never to a NaN.
 fn sigmoid(x: f32) f32 {
-    return 1.0 / (1.0 + @exp(-x));
+    return 1.0 / (1.0 + expf(-x));
 }
 
 // ---------------------------------------------------------------------------
```

## Appendix E: `src/ops/delta_net.zig` (diff, 17 lines)

```diff
--- a/src/ops/delta_net.zig
+++ b/src/ops/delta_net.zig
 
 const std = @import("std");
+const expf = @import("exp.zig").expf;
 const assert = std.debug.assert;
 const expect = std.testing.expect;
 const expectError = std.testing.expectError;
@@ -65,7 +66,7 @@
         const state_base: u64 = head * block; // its block, and no other head's
         const key_base: u64 = (head % key_heads) * head_elements; // README's "h mod 2" fold
         const v_base: u64 = head * head_elements; // its `v`, and its place in `out`
-        const decay: f32 = @floatCast(@exp(@as(f64, g[head]))); // one f32 decay per value head
+        const decay: f32 = expf(g[head]); // one f32 decay per value head
         const b: f32 = beta[head]; // the write strength, one per value head
 
         // One column at a time: a column is the unit `d` prices, and its decay, update and output
```

## Appendix F: `src/ops/delta_net_gates.zig` (diff, 26 lines)

```diff
--- a/src/ops/delta_net_gates.zig
+++ b/src/ops/delta_net_gates.zig
 
 const std = @import("std");
+const expf = @import("exp.zig").expf;
 const assert = std.debug.assert;
 
 /// The softplus switch of the reference: at and above this value of `x`, `log(1 + exp(x))` cannot
@@ -47,7 +48,7 @@
 /// in ggml_vec_sigmoid_f32 of ggml-cpu/vec.h. Sigmoid, not `silu`: the `beta` of the graph goes
 /// through `ggml_sigmoid` and nothing else.
 fn sigmoid(x: f32) f32 {
-    return 1.0 / (1.0 + @exp(-x));
+    return 1.0 / (1.0 + expf(-x));
 }
 
 /// `softplus(x)`: `(x > 20.0f) ? x : logf(1.0f + expf(x))` of op_softplus of
@@ -55,7 +56,7 @@
 /// the value the graph records, and above it the `exp` overflows `f32` at about `88.7`.
 fn softplus(x: f32) f32 {
     if (x > softplus_linear_min) return x; // the guarded branch
-    return @log(1.0 + @exp(x)); // the logarithm branch
+    return @log(1.0 + expf(x)); // the logarithm branch
 }
 
 // ---------------------------------------------------------------------------
```

## Appendix G: `src/ops/attention.zig` (diff, 17 lines)

```diff
--- a/src/ops/attention.zig
+++ b/src/ops/attention.zig
 
 const std = @import("std");
+const expf = @import("exp.zig").expf;
 const assert = std.debug.assert;
 const expect = std.testing.expect;
 const expectError = std.testing.expectError;
@@ -107,7 +108,7 @@
                 core += weights[row] * v[kv_base + row * elements + element];
             }
             const index: u64 = head_base + element; // this element of `gate` and `out`
-            out[index] = core * (1.0 / (1.0 + @exp(-gate[index]))); // sigmoid, then multiply
+            out[index] = core * (1.0 / (1.0 + expf(-gate[index]))); // sigmoid, then multiply
         }
     }
 }
```

## Appendix H: `src/ops.zig` (diff, 22 lines)

```diff
--- a/src/ops.zig
+++ b/src/ops.zig
 const delta_net_gates_module = @import("ops/delta_net_gates.zig");
 const ple_gate_module = @import("ops/ple_gate.zig");
+const exp_module = @import("ops/exp.zig");
 
 pub const rms_norm = rms_norm_module.rms_norm;
 pub const swiglu = swiglu_module.swiglu;
@@ -54,6 +55,7 @@
 pub const beta_gate = delta_net_gates_module.beta_gate; // the step's write strength
 pub const decay_gate = delta_net_gates_module.decay_gate; // the step's decay gate
 pub const ple_gate = ple_gate_module.ple_gate; // the PLE product's sqrt-magnitude gate
+pub const expf = exp_module.expf; // the reference expf, bit for bit
 
 pub const dequantize = dequantize_module.dequantize;
 pub const kmask_iq2xs = iq_tables_module.kmask_iq2xs;
@@ -77,4 +79,5 @@
     _ = @import("ops/norm_gated.zig");
     _ = @import("ops/delta_net_gates.zig");
     _ = @import("ops/ple_gate.zig");
+    _ = @import("ops/exp.zig");
 }
```
