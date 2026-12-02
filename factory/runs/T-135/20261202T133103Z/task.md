## T-135: Quantize the input vector as ggml does: Q8_K and Q8_0
status: in-progress

Milestone M3. Port the two quantizers ggml-cpu runs on a matvec's input vector: Q8_K's and
Q8_0's `from_float`, on the path T-134's goldens pin (no SIMD). Put them in `src/quant/`, next to
the formats' dequantizers. Cite each ported function once.

Be careful with the arithmetic. Copy ggml's order of operations: the reciprocal it multiplies by,
the round-to-nearest it uses, and how the Q8_K block's sums of 16 are formed. Layouts: a Q8_K
block is an f32 scale, 256 `i8` and 16 `i16` sums; a Q8_0 block is an f16 scale and 32 `i8`.
No allocation: the caller owns the output.

### Acceptance
- For every case in T-134's goldens, the quantized input equals ggml's byte for byte.
- Unit tests cover an all-zero block (scale 0), a block whose largest magnitude is negative,
  values that round to exactly ±127, and an input whose length is not a whole block (refused
  with an error).

