## T-160: Q8 activation quantizers: no panic on tiny or non-finite blocks
status: in-progress

From the 2026-12-18 review. `src/quant/q8_0.zig` and `src/quant/q8_k.zig` quantize activations,
which are data, not invariants. A block whose largest magnitude is about 1e-38 makes a subnormal
`scale`, so `1.0 / scale` is +inf and `@intFromFloat(@round(value * reciprocal))` panics
("integer part of floating point value out of bounds"); in Q8_K the same block fails the
assertion in `nearest_int`. A NaN or an infinity in the input does the same: NaN never wins the
`amax` comparison, and `NaN * reciprocal` reaches `@intFromFloat`. In ReleaseFast both are
undefined behaviour. ggml's reference (`quantize_row_q8_0_ref`, `quantize_row_q8_K_ref`) takes
the `d == 0` path only for an exact zero, and casts garbage otherwise.

Do what ggml means, and never assert on a data value:
- A block whose scale does not survive its storage (Q8_0 stores an f16: below its smallest
  subnormal the stored scale is 0), or whose reciprocal is not finite, is stored as scale 0 and
  all-zero quants, exactly as an all-zero block is.
- A non-finite input value is an error the quantizer returns (`error.NonFiniteActivation`), and
  its callers return it, so a NaN that reaches a matvec stops the forward pass with a message,
  not a panic.
- Every quant stays within ±127 by construction (clamp after rounding, as ggml's `MIN(127, ...)`
  for Q8_K), so the assertion that remains is about the code, not the input.

### Acceptance
- Tests for each format: a block of 1e-38 values, a block of f32 subnormals, a block with one NaN,
  one +inf and one -inf element. The tiny blocks give scale 0 and zero quants; the non-finite
  ones return the error, in Debug and in ReleaseSafe.
- The goldens under `tests/golden/quant/` and every existing test pass unchanged.
- `app forward --check` on the real model prints the same output as before. Paste it.

