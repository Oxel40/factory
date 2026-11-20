## T-031: Dequantize Q8_0 and Q2_0
status: in-progress

Milestone M1. Two block formats of the form "one f16 scale times a small integer", on the
pattern of T-030.

- `src/quant/q8_0.zig`: port `dequantize_row_q8_0`. `src/quant/q2_0.zig`: port
  `dequantize_row_q2_0` (2 bits per element, `00 = -1, 01 = 0, 10 = +1, 11 = +2`, 64 elements
  per block). Q2_0 is Strata's own format: port it from
  `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-quants.c`, not from
  upstream ggml. The block structs are in `ggml-common.h` next to it.
- **Bit-exact means the same float operations in the same order.** Convert to float where ggml
  does and multiply in ggml's order. Don't use `@mulAdd` and don't reassociate. The goldens were
  verified to follow plain C float semantics, with no fused multiply-add.
- Add both formats to `dequantize` and to the golden test (`q8_0.bin`, `q2_0.bin`).

### Acceptance
- The golden test passes bit for bit on both files.
- Unit tests on hand-built blocks: Q8_0 at q = -128 and 127; Q2_0 with each of the four 2-bit
  codes in each of the four positions of a byte.

