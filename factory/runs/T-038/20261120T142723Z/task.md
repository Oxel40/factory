## T-038: Dequantize rows of a model tensor
status: in-progress

Milestone M1, the last task: the API that M2's reference ops read weights through.

In `src/quant/dequantize.zig`, add
`pub fn dequantize_rows(tensor: gguf.Tensor, first_row: u64, out: []f32) !void`, where
`gguf.Tensor` is the `Tensor` from `model_files.zig`. A row is `dimensions[0]` elements, and
`out.len` must be a whole number of rows (`error.NotWholeRows`). Rows past the tensor's last row
are `error.RowOutOfRange`. Compute every offset with overflow checking: the largest tensor has
over 2^32 elements.

Then add an `app dequantize <path-to-first-shard.gguf> <tensor> <row>` command that prints the
first 8 values of that row (`{e}` formatting).

### Acceptance
- Tests on tensors built with the T-006 builder: the first row, the last row, several rows at
  once, one row past the end, and an `out` that isn't a whole number of rows. Use at least two
  formats.
- On the real model, the implementer and the evaluator both run
  `zig build run -- dequantize <path> blk.0.attn_gate.weight 0`. The values must equal the first
  8 values of the first sample in `tests/golden/quant/q4_k.bin`, which comes from that same row.

