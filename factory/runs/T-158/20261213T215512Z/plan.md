PLAN


## 1. Goal

Find why block 1 of the M3 forward drifts from the ggml capture where block 0 is bit-exact, and
close the gap by using the reference's own vectorized exponential where the recorded graph uses
it. The cause is measured, not assumed.

## 2. Assumptions

- The M3 capture at `/home/erik/.local/share/factory/reference/m3/` is the reference data of this
  task; `app forward --check` cannot run here (the two 83.6 GB model files are absent from this
  machine's worktree), so every measurement below is the product's op run on a capture input node
  compared with the capture output node, the method the task's step 1 asks for.
- The recorded build is the x86-64 baseline of `fitness/holistic/m3/README.md`: SSE2 only, no FMA,
  `-ffp-contract=off`, so the recorded `silu`, `swiglu` and `soft_max` take the SSE2
  `ggml_v_expf`/`ggml_v_silu` polynomial and only their length-not-a-multiple-of-4 tail takes the
  scalar `expf`/`ggml_silu_f32`.
- The model's own attention here is the DeltaNet linear attention; `src/ops/attention.zig` is not
  on the recorded path, so its softmax is left alone (section 9).
- The exponential lives with the reference's other exponential in `src/ops/exp.zig` rather than in
  a new file: one concern, "the exponential the reference calls", no new file to register.

Cause, measured this session (scratch probe over the capture nodes, `zig run` of the product's own
op files): the product's `@exp` is not the recorded polynomial. With `@exp` the ops differ from the
capture on 186 of 640 (`ffn_swiglu-0`) up to 1851 of 6400 (`ffn_moe_swiglu-1`) elements; with the
port of `ggml_v_expf` every one of the eight elementwise cases below is bit-identical. The
alternative hypothesis -- that the reference's *libm* `expf` is what the recorded path uses -- is
refuted: `silu` through `src/ops/exp.zig`'s `expf` still differs on 817 of 10240 elements.

| product op on capture input | capture output node | differing with `@exp` | differing with `ggml_v_expf` |
| --- | --- | --- | --- |
| `hyper.silu` on `0005-conv_output_raw-0` | `0006-conv_output_silu-0` | 820 of 10240, max_abs 2.384185791015625e-7 | 0 |
| `hyper.silu` on `0060-conv_output_raw-1` | `0061-conv_output_silu-1` | 295 of 10240, max_abs 2.9802322387695312e-8 | 0 |
| `swiglu` on `0042`/`0043` | `0044-ffn_swiglu-0` | 186 of 640, max_abs 2.384185791015625e-7 | 0 |
| `swiglu` on `0096`/`0097` | `0098-ffn_swiglu-1` | 211 of 640, max_abs 2.9802322387695312e-8 | 0 |
| `swiglu` on `0035`/`0036` | `0037-ffn_moe_swiglu-0` | 1725 of 6400, max_abs 5.960464477539063e-8 | 0 |
| `swiglu` on `0090`/`0091` | `0092-ffn_moe_swiglu-1` | 1851 of 6400, max_abs 1.1920928955078125e-7 | 0 |
| `soft_max` of `router.zig` on `0029-ffn_moe_logits-0` | `0030-ffn_moe_probs-0` | 341 of 512, max_abs 3.725290298461914e-9 | 0 |
| `soft_max` of `router.zig` on `0084-ffn_moe_logits-1` | `0085-ffn_moe_probs-1` | 246 of 512, max_abs 3.725290298461914e-9 | 0 |

Two more measurements, recorded here because the probe ran them and they are not exp-shaped:
`hyper.combine` on `l_last-0` + `0078-linear_attn_out-1` + `0079-hc_inject-1` answers
`0080-hc_combine-1` bit for bit for block 0 (0 of 10240) and not for block 1 (10240 of 10240,
max_abs 2.4702472053468227e-1), and `delta_net.recurrent_step` on the captured predelta inputs
answers `0073-new_state-1` bit for bit (0 of 786432) but `0074-attn_output-1` on 2863 of 6144
elements, max_abs 9.313225746154785e-10. Neither is an exponential: the combine gap is 1e-1, which
no `exp` difference of 1 ulp explains, so the block-1 combine pairing in the probe (or a mix op
that needs an uncaptured weight) is the open question, not this change.

## 3. Files

- `src/ops/exp.zig` -- add `vec_expf`, the x86-64 baseline `ggml_v_expf` of ggml-cpu/vec.h one lane
  at a time, and its pins. Its header comment states which reference path takes which exponential.
- `src/ops/hyper.zig` -- `silu` takes `vec_expf`; header comment and the pinned literals of its
  `silu`/`low_rank_activation` tests follow.
- `src/ops/swiglu.zig` -- the gate's exponential is `vec_expf` (the recorded `ggml_vec_swiglu_f32`
  SSE2 branch); header comment and pinned literals follow.
- `src/ops/router.zig` -- `soft_max` takes `vec_expf` for the group of four the SSE2 branch runs
  and the scalar `expf` of `ggml_vec_soft_max_f32` for the remainder; header comment and the pinned
  literals of its probability tests follow.
- No `tests/` file changes: the cases this plan names go in the `test` blocks of the four op files,
  next to the code they pin, which is where the house puts op cases.

## 4. Design

```zig
// src/ops/exp.zig
/// The x86-64 baseline `ggml_v_expf` of ggml-cpu/vec.h, one f32 lane at a time.
pub fn vec_expf(x: f32) f32
```

Named constants, units last: `vec_range_scale` = 0x1.715476p+0 (1/ln 2, f32), `vec_round_bias` =
0x1.8p23 (2^24, f32), `vec_range_c1` = 0x1.62e4p-1 and `vec_range_c2` = 0x1.7f7d1cp-20 (the two
range-reduction halves of ln 2, f32), `vec_poly_3/2/1/0` = 0x1.0e4020p-7, 0x1.573e2ep-5,
0x1.555e66p-3, 0x1.fffdb6p-2, 0x1.ffffecp-1 (the polynomial coefficients, f32),
`vec_wide_limit` = 126.0 and `vec_huge_limit` = 192.0 (in units of the scaled argument n),
`vec_exp_bit` = 0x3F80_0000 (f32 1.0 as bits), `vec_pow2_bits` = 0x7F00_0000 (2^126 as bits),
`vec_sign_bit` = 0x8200_0000 (2^127 as bits, used as the sign of the wide branch). Each of the
seven polynomial coefficients and both range constants is a literal the reference spells, so a
mutant on any of them moves at least one pinned output (section 7).

`vec_expf` body, in the reference's order and with `@setFloatMode(.strict)` so nothing is contracted:
`z = x*vec_range_scale + vec_round_bias`; `n = z - vec_round_bias`; `b = x - n*vec_range_c1`;
`b = b - n*vec_range_c2`; `e = (bits(z) << 23)`; `k = bitsOf(e + vec_exp_bit)`; polynomial `j` in
`u = b*b`; the narrow answer `j*k + k`; for `|n| > vec_wide_limit` the scaled branch with
`s1 = bitsOf(vec_pow2_bits + sign)` and `s2 = bitsOf(e - sign)`, `s1*s1` above `vec_huge_limit`
and `(s2*j + s2)*s1` otherwise. Assertions: `assert(x == x or true)` is not written; instead
`assert(@as(u32, @bitCast(z)) >> 23 >= 127)` on the rounding step's exponent, and in the wide
branch `assert(magnitude <= 3.4e38)` is not writable, so the branch carries
`assert(e != 0)` (a finite `x` puts a non-zero exponent field in `z`) and
`assert(s1 > 0.0)`.

`silu` (`src/ops/hyper.zig`), the recorded `ggml_v_silu`: `x / (1.0 + vec_expf(0.0 - x))` -- the
subtraction is `0.0f - x`, not `-x`, because `_mm_sub_ps(_mm_setzero_ps(), x)` signs a zero input
and the recorded `-0` answer follows from it.
`swiglu`: `(g / (1.0 + vec_expf(0.0 - g))) * u`, the mul after the silu as `ggml_vec_swiglu_f32`
does. `soft_max`: the group of four takes `vec_expf`, the remaining elements take `expf`; the sum
order `(a+b)+(c+d)` widened to f64 stays as it is, because that is the SSE2 pairwise order the
capture's probabilities hold.

## 5. Template

`src/ops/exp.zig`'s own `expf` and its `Pin`/`pins` table for the shape of a bit-exact pin table,
and `src/ops/delta_net_gates.zig`'s `sigmoid` for the shape of one reference expression held in a
private fn.

## 6. Steps

1. Scratch probe over the capture nodes, product ops as they are: the `@exp` column of section 2.
   Check: the probe prints 8 lines with a non-zero differing count. (done, `not run` again below
   only if the tree changes what the probe imports.)
2. Add `vec_expf` to `src/ops/exp.zig` with its constants, asserts and pin table. Check:
   `zig build test` green, `zig build` green.
3. `hyper.silu` to the `vec_expf` form. Check: `zig build test` -- the literals its `silu` and
   `low_rank_activation` tests pin move, and the new values are the capture's.
4. `swiglu` to the `vec_expf` gate. Check: `zig build test`, same reading of the moved literals;
   `tests/golden/swiglu_test.zig` and `tests/golden/ops_test.zig` stay green inside their ulp bound.
5. `router.soft_max`: `vec_expf` for the group of four, `expf` for the remainder. Check:
   `zig build test`; `tests/golden/router_test.zig` stays green inside its bound.
6. Re-run the probe against the edited tree. Check: the `@exp` column is replaced by the product's
   own op lines, every differing count 0 (section 2's table is the after state).
7. `zig fmt src build.zig`, `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`, then the
   mutation pass over the changed files. Check: every gate passes, every mutant killed or claimed.

## 7. Tests

All in the op files' own `test` blocks.

- `exp.zig`, "the vectorized exponential answers the recorded polynomial bit for bit": a pin table
  of `x` bits to `vec_expf(x)` bits covering the narrow range, `x = 0` (answers 1.0 exactly), a
  negative argument, and both sides of `vec_wide_limit` and `vec_huge_limit`. The wide and huge
  inputs are what kill a `guard-swap` or `guard-delete` on those two comparisons; the pin of an
  argument of about 87.3 (`exp` overflows f32) pins the `s1*s1` answer `inf`.
- `hyper.zig`, "silu answers the capture's own silu bytes": `hyper.silu` of the four
  `0060-conv_output_raw-1` values whose bits the probe read, pinned to the four
  `0061-conv_output_silu-1` bits; the negative-zero case `silu(0.0) == -0.0`? no -- the case the
  reference gives is `silu(-0.0)`, whose `0.0 - (-0.0)` is `+0`, so the answer is `-0.0`, while
  `-x` on a `+0.0` input gives the same answer; the pair that tells `0.0 - x` from `-x` apart is a
  `+0.0` input, whose recorded answer is `+0.0`.
- `swiglu.zig`, "the gate's exponential is the recorded polynomial": `swiglu` of the gate/up pair
  taken from `0090-ffn_moe_gate-1`/`0091-ffn_moe_up-1` pinned to `0092-ffn_moe_swiglu-1`'s bits,
  with the gate and up pair chosen so that swapping the operands answers differently.
- `router.zig`, "the probabilities of the recorded logits are the capture's bytes": `route` over
  the 512 logits of `0029-ffn_moe_logits-0` is not reproducible in a test (the capture cannot be
  read), so the case pins `soft_max`'s output for a 7-element fixture -- 4 through the SIMD group
  and 3 through the scalar remainder -- each pinned to a bit pattern. The 7-element fixture is the
  input that kills a mutant that puts the wrong exponential in either half.
- Existing literals that move are rewritten to the value the reference answers (measured by the
  probe or by the edited code's own output), never relaxed.

## 8. Fitness risks

- `function-length` (`fn_lines_max` 65 at base, ceiling 70): `vec_expf` is about 25 lines; no
  existing function grows. Measured after the change: `not run` at plan time.
- `assertion-density` (2.007029876977153 at base, floor 2.0): `vec_expf` adds one function with
  asserts, and the four new test blocks add more asserts than functions, so the ratio goes up.
  Measured: `not run` at plan time.
- `line-citations` (`line_citations` 100 at base, no-increase): no `path:N` citation is added; the
  reference is named by file and function only.
- `tests` (780 at base, floor is a no-decrease gate): the count goes up by the four new blocks.
- `forward_ok`, `forward_layers`, `inspect_real_ok`: `not run` here -- the model files are absent
  from this machine's worktree, so the fitness runner reports them `null`; they are unchanged by
  this diff in kind (no CLI or graph change).
- The change makes the product *closer* to the goldens, so `golden_regen_ok` and the op golden
  bounds are not at risk; the measured result is in the block below.

```fitness-prediction
```

## 9. Out of scope

- `src/ops/attention.zig`'s softmax: not on the recorded path of this model (the capture's
  attention is the DeltaNet nodes), so its `@exp` stays.
- The block-1 `hc_combine` and `delta_net` output gaps of section 2: not exponential-shaped, and
  the mix nodes the task names (`hc_norm-1`, `hc_gate-1`, `hc_mixed-1`) need weights the capture
  does not hold, so they cannot be proven from the capture here. Recorded as measurements only.
- Tightening the golden comparisons of `tests/golden/` from an ulp bound to bit-exact: the golden
  case lengths whose remainder is not a multiple of 4 take the scalar tail, so a bit-exact pin
  needs the per-case lengths read first.
- `src/ops/l2_norm.zig`'s `@sqrt`, `@log` in the gates: no capture node isolates them.
