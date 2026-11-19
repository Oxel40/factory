## T-030: Dequantize F32, F16 and BF16, and the golden harness
status: in-progress

Milestone M1 (quant formats; see `docs/ROADMAP.md`): dequantize each of the 13 weight formats to
f32, **bit-exact** against the golden samples in `tests/golden/quant/` (layout in its
`README.md`). This first task sets up the pattern the next seven copy: one file per format under
`src/quant/`, one dispatch, and one golden test.

- Add `src/quant/dequantize.zig` with
  `pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void`. `blocks`
  must be exactly `row_bytes(tensor_type, out.len)` bytes (`error.SizeMismatch` otherwise). A
  format with no dequantizer yet is `error.UnsupportedTensorType`; the following tasks remove
  that case one format at a time.
- `src/quant/float.zig`: F32 (a copy), F16 and BF16. Reproduce ggml exactly, including NaN
  payloads and subnormals: cite `ggml_fp16_to_fp32` and `ggml_bf16_to_fp32`
  (`ggml/src/ggml-impl.h`) in a comment.
- Golden test: `tests/golden/dequantize_test.zig` walks every sample of a golden file, runs its
  block bytes through `dequantize`, and compares each value **by bit pattern** (`@bitCast` to
  `u32`), so that NaN and -0 count. On a mismatch it reports the sample, the element index, and
  both bit patterns. Today it covers `f32.bin`, `f16.bin` and `bf16.bin`, the synthetic samples
  included. Zig modules cannot import files outside their root's directory, so `build.zig` may
  add a module rooted in `src/` (for example `src/quant.zig`) for the test module to import, as
  it already does for `tensor_type`.
- Reference `src/quant/` from the test block in `src/main.zig`.

### Acceptance
- `zig build test` runs the golden test over all three files, and it passes bit for bit.
- A unit test per error: blocks one byte short, and a format that is not implemented yet.
- The golden test fails if one value byte of `f16.bin` is flipped. The evaluator checks this in
  a scratch copy.

