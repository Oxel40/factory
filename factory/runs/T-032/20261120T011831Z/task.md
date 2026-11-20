## T-032: Dequantize Q4_K and Q5_K
status: in-progress

Milestone M1. The 256-element K-quants with 6-bit scales and mins, on the pattern of T-030.

- `src/quant/k_quants.zig`: port `get_scale_min_k4`, `dequantize_row_q4_K` and
  `dequantize_row_q5_K` (`ggml-quants.c`). The scale unpacking is the error-prone part: 12 bytes
  hold 8 six-bit scales and 8 six-bit mins, and sub-blocks 0-3 and 4-7 are packed differently.
  Unit-test it by itself.
- Keep ggml's operation order exactly: `d1 = d * sc`, `m1 = dmin * m`, then `d1 * q - m1`. No
  `@mulAdd`.
- Add both formats to `dequantize` and to the golden test.

### Acceptance
- The golden test passes bit for bit on `q4_k.bin` and `q5_k.bin`.
- A unit test of the scale unpacking for all 8 sub-blocks, with scales and mins at 0 and 63.

