## T-136: ggml's dot product for the K-quants, Q8_0, Q2_0 and the float formats
status: in-progress

Milestone M3. One row of a weight format dotted with one quantized input row, as ggml-cpu's
`vec_dot` for that format computes it on the path the goldens pin: integer sums per block,
scaled in ggml's float order. Formats: Q4_K, Q5_K, Q6_K (input Q8_K); Q8_0, Q2_0 (input Q8_0);
and BF16, F16, F32. ggml converts the input to BF16 or F16 first for those two formats; find
which accumulator type ggml uses. Put the dot products in `src/ops/` (the plan picks the files).
Cite each ported function once.

### Acceptance
- For each of these formats, the T-134 input, quantized by T-135 and dotted row by row, equals
  ggml's golden output bit for bit.
- Unit tests cover one block, the last block of a row, and a row of several blocks.

