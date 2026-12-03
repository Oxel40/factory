## T-137: ggml's dot product for the IQ formats
status: in-progress

Milestone M3. As T-136, for IQ4_NL (input Q8_0) and IQ4_XS, IQ3_XXS, IQ3_S and IQ2_S (input
Q8_K). Use the grids and sign tables in `src/quant/iq_tables.zig`. Do not add second copies.

### Acceptance
- For each of these formats, the T-134 input, quantized by T-135 and dotted row by row, equals
  ggml's golden output bit for bit.
- Unit tests cover one block, the last block of a row, and a row of several blocks.

