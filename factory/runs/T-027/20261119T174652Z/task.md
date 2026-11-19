## T-027: Golden dequantization data for the 13 weight formats
status: in-progress

Milestone M1 (quant formats; see `docs/ROADMAP.md`) tests every dequantizer bit-exact against
golden data: real blocks of each weight format, and the f32 values ggml dequantizes them to.
This task writes the generator and checks in its output. It adds no dequantizer to `src/`.

The goldens are M1's measuring instrument, so every value must come from ggml, never from
our own code:

- Add `tests/golden/gen/dequant.c` and `tests/golden/gen/run.sh`. `run.sh` compiles
  `dequant.c` with `zig cc` against Strata's ggml sources at
  `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml` (read them in place; `build.zig`
  never references them) and runs it. Use Strata's ggml, not upstream: `Q2_0` (type 42) is
  Strata's own format.
- Dequantize only through ggml's functions (`ggml_get_type_traits(type)->to_float`, or the
  `dequantize_row_*` functions in `ggml-quants.c`), and cite them in a comment. No dequantization
  arithmetic in `dequant.c` itself.
- Inputs come from the real model, read in place (83.6 GB: read only the blocks you need). For
  each of the 13 formats (F32, F16, BF16, Q8_0, Q2_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS,
  IQ3_XXS, IQ3_S, IQ2_S), take two samples of 4096 elements (or the whole tensor, if smaller):
  one from the start of the first tensor of that type in tensor-info order, and one from the
  middle of the largest tensor of that type. Find the tensors by parsing the GGUF header
  (`docs/GGUF.md`) or with ggml's `gguf.cpp`.
- For F16 and BF16, add a third, synthetic sample with +0, -0, +inf, -inf, a NaN, the smallest
  subnormal and the largest finite value, converted with `ggml_fp16_to_fp32` and
  `ggml_bf16_to_fp32`.
- Output: one file per format, `tests/golden/quant/<format>.bin`, holding samples back to back.
  A sample is `u32 type_id, u32 element_count, u64 byte_count` (little-endian), then
  `byte_count` raw block bytes, then `element_count` f32 values (little-endian).
  `tests/golden/quant/README.md` documents that layout and lists every sample: format, source
  tensor name, element offset, the ggml function used, and Strata's commit
  (`git -C /home/erik/Documents/gits/Strata rev-parse HEAD`).
- Wire the files into `zig build test` (`build.zig` may add an import for them) with a test that
  reads every file and checks its framing against `src/gguf/tensor_type.zig`: the type id
  matches the file's format, `byte_count` equals `element_count / block elements * block
  bytes`, and the samples cover the file exactly. Tests embed the golden files; they never read
  the model.

### Acceptance
- Thirteen `.bin` files and the README exist; all of them together are under 1 MB.
- Running `tests/golden/gen/run.sh` again reproduces them byte for byte
  (`git diff --exit-code tests/golden/quant` after the run).
- `dequant.c` calls ggml for every value it writes; the evaluator checks this by reading it.
- `zig build test` checks the framing of every file; `tests` grows by at least one.
- No file under `src/` changes, except whatever the framing test needs.
