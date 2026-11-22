## T-058: Quantized matvec reference op
status: in-progress

`src/ops/matvec.zig`: `out[r] = row(r) · x` for the rows of a quantized tensor, the plain
reference that M5's fast kernels are tested against. Each row is dequantized with
`quant.dequantize_rows` into a caller-owned scratch buffer of one row, then dotted with `x` in
`f64` in index order, and the sum rounded to f32 once. That is the "exact" output T-050's
generator writes, so the two agree bit for bit.

- Signature: `pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32,
  scratch: []f32) !void`, or what fits `dequantize_rows` best; the plan decides. No allocation.
- Refuse a shape mismatch (`x.len` not the row length, `scratch` shorter than a row, rows out of
  range) with an error, not a crash, as `dequantize_rows` does.

### Acceptance
- For each of the five formats in `tests/golden/ops/`, every row matches the exact golden output
  bit for bit, and ggml's own output within the bound T-050's README measured for that format.
- Unit tests cover: one row, the last row of a tensor, `first_row` past the end, and a
  mismatched `x`.

