PLAN
## T-138: The model's matvec computes what ggml computes

## 1. Goal

`ops.matvec` multiplies a weight row by the input row ggml multiplies it with: the vector `x` is
quantized once per call to the format's `vec_dot_type` (F32/F16/BF16, Q8_0 or Q8_K) and handed to
the `vec_dot_*` ports of T-136/T-137, instead of dequantizing the row and summing in f64. Its
golden test then pins every format's rows to ggml's half of the case bit for bit, and the real
model's layer 0 moves towards the M3 capture.

## 2. Assumptions

- The op's scratch changes type: the caller's `[]f32` one-row buffer becomes a `[]u8` buffer of at
  least `input_row_bytes(type, row_elements)` bytes. Nothing else in the model needs a dequantized
  row any more (`dequantize_rows` stays for `gamma` and the conv kernel), so the scratch keeps its
  place in each `Buffers` carve and only its type and name change.
- Element bytes bound the scratch: `input_row_bytes` never exceeds `4 × row_elements`
  (`element_bytes_max`), so a carve of `row_elements` f32 values is exactly enough for the widest
  input row and the buffer sizes in `Shape.parts_of` do not change.
- Input-row prices for a 2560-element row (`sample.case_vector_elements_max`): F32 10240,
  F16 and BF16 5120, Q8_0 2720 (80 blocks of 34), Q8_K 2920 (10 blocks of 292).
- ggml's `from_float` of F32 is a byte copy (`ggml_cpu_fp32_to_fp32`), so the F32 arm is
  `@memcpy`, no conversion function.
- F16 and BF16 need a f32-to-half writer, which the tree does not have: both are ported from
  ggml (`ggml_compute_fp32_to_fp16`, `ggml_compute_fp32_to_bf16` in `ggml-impl.h`, reached by
  `ggml_cpu_fp32_to_fp16` / `ggml_cpu_fp32_to_bf16` with no `__F16C__`), not written from scratch.
- `quantize_q8_0` / `quantize_q8_k` keep their error sets; inside `matvec` their guards cannot fire,
  because a row this op accepted is a whole number of blocks of a type whose block is a whole
  number of Q8_0 blocks (32, 64 or 256 elements) and of Q8_K blocks (256) for the 256-element
  types. They are wrapped so the op's error set does not grow with unreachable errors.
- The Q8_K block sizes come from `quant/q8_k.zig`'s own constants, made `pub`, rather than a second
  copy of 292 and 256 in the op.

## 3. Files

- `src/ops/matvec.zig` — the op: `matvec(out, tensor, first_row, x, input_row: []u8)`, new
  `pub fn input_row_bytes`, `fn write_input`, `fn dot_of`; the f64 loop and the
  `quant/dequantize.zig` import go; its unit tests are rewritten for the new arithmetic.
- `src/quant/q8_k.zig` — `block_elements` and `block_bytes` become `pub`; the file's note that no
  row price exists for Q8_K says where the price is read.
- `src/quant/float.zig` — `fn f32_to_f16`, `fn f32_to_bf16` (ported), `pub fn quantize_f16`,
  `pub fn quantize_bf16`, and two unit tests.
- `src/ops.zig` — re-export `input_row_bytes` next to `matvec` for the golden test.
- `src/model/layer.zig`, `src/model/delta_net.zig`, `src/model/ffn.zig` — the one-row scratch field
  becomes `input_row: []u8` (the same bytes as before, carved the same way), and each `matvec` call
  and its asserts name bytes instead of f32 elements.
- `tests/golden/matvec_test.zig` — op rows compared to the ggml half bit for bit; the recorded
  per-format bound now compares the file's two halves (documentation of the old exact arithmetic);
  scratch buffers sized by `input_row_bytes`; refusals and the last-row pin moved to the ggml half.

## 4. Design

```zig
// src/ops/matvec.zig
pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, input_row: []u8) !void
pub fn input_row_bytes(tensor_type: TensorType, row_elements: u64) !u64
fn write_input(tensor_type: TensorType, x: []const f32, input_row: []u8) void
fn dot_of(tensor_type: TensorType) *const fn (row: []const u8, input: []const u8) f32
```

- `input_row_bytes` prices the *input* row, not the weight row: `row_bytes` of the weight type's
  `vec_dot_type` — `.f32`, `.f16`, `.bf16` themselves, `.q8_0` for `q8_0`/`q2_0`/`iq4_nl`, and
  `row_elements / q8_k.block_elements * q8_k.block_bytes` for the seven 256-element types. It
  asserts `bytes <= row_elements * element_bytes_max` (the bound `row_bytes` keeps) and that the
  Q8_K arm's `row_elements % q8_k.block_elements == 0`.
- `matvec` order of guards, unchanged: row width 0 → `NotWholeRows`; `row_bytes` of the weight type
  → `TooManyElements` / `NotBlockAligned`; `x.len != row_elements` → `VectorLengthMismatch`;
  `input_row.len < input_row_bytes` → `ScratchTooSmall`; then the row range → `RowOutOfRange`.
  Nothing is written before every guard has run.
- One quantization per call, before the row loop: `write_input(tensor.info.tensor_type, x,
  input_row[0..bytes])`, then per row `out[r] = dot_of(type)(row_bytes_view, input_row[0..bytes])`.
  `dot_of`'s switch has one arm per format and returns the port named in
  `vec_dot_float.zig` / `vec_dot_q8_0.zig` / `vec_dot_k_quants.zig` / `vec_dot_iq.zig`.
- Invariants asserted in `matvec`: `row_stride_bytes >= 1` (kept), `bytes == input_row_bytes(...)`
  after the guard (the same price the guard compared), and inside the loop
  `start + row_stride_bytes <= tensor.data.len` for the row window it takes.
- `src/quant/float.zig`:
```zig
pub fn quantize_f16(x: []const f32, blocks: []u8) void   // assert(blocks.len == x.len * f16_element_bytes)
pub fn quantize_bf16(x: []const f32, blocks: []u8) void  // assert(blocks.len == x.len * bf16_element_bytes)
fn f32_to_f16(value: f32) u16                            // ggml_compute_fp32_to_fp16, operation for operation
fn f32_to_bf16(value: f32) u16                           // ggml_compute_fp32_to_bf16, operation for operation
```
  `f32_to_bf16` asserts that a non-NaN input keeps its sign and that a NaN comes out quiet
  (`bits & 0x7C00 == 0x7C00`).
- Model buffers: `input_row: []u8` = `std.mem.sliceAsBytes(cursor.take(s.row_elements))`; each
  `Shape` still prices the scratch in f32 elements, so `parts_of` is unchanged and the byte length
  is `4 * s.row_elements`. Asserts that named `b.row.len >= s.hc_dim` name
  `@as(u64, b.input_row.len) == 4 * s.row_elements` instead.

## 5. Template

`src/ops/vec_dot_k_quants.zig:dot_q4_k` for a per-format `pub fn dot_*` reached from a switch, and
`src/quant/float.zig:dequantize_f16` for a row writer over exact-size slices.

## 6. Steps

1. `src/quant/float.zig`: the two conversions, the two writers, their unit tests. Check: `zig build
   test` green, and the two writers reproduce the golden `vec_dot` sections of the F16/BF16 cases
   (checked in step 5 through the op).
2. `src/quant/q8_k.zig`: the two constants `pub`, the file note updated. Check: `zig build test`.
3. `src/ops/matvec.zig`: `input_row_bytes`, `write_input`, `dot_of`, the new loop, the byte
   scratch, the doc comment. Check: `zig build test` with the unit tests updated in step 4.
4. Rewrite `src/ops/matvec.zig`'s tests for a byte scratch and the vec_dot arithmetic; keep every
   refusal case and the guard-order cases. Check: `zig build test`, and `grep -c '^test '` is not
   lower than the base's 12 in this file.
5. `tests/golden/matvec_test.zig`: bit-for-bit against the ggml half; the bound test reads the two
   halves from the file; refusals sized in bytes. Check: `zig build test`.
6. `src/model/{layer,delta_net,ffn}.zig`: `row` → `input_row: []u8`, call sites, asserts, comments.
   Check: `zig build test`, `zig build`.
7. `src/ops.zig`: re-export `input_row_bytes`; add a golden-test row pinning it to the port table's
   `input_bytes` for all 13 formats. Check: `zig build test`.
8. `zig fmt src build.zig`; `fitness/run.sh`; `mutate.sh` against `dd0cfd3`; `app forward --check`.

## 7. Tests

- `the F16 and BF16 writers keep ggml's rounding` (float.zig): hand-written expected bits from the
  ggml reference compiled out of `ggml-impl.h` for 1.0, -1.0, 65504, 65512, 2⁻²⁴, -0.0, +inf, a
  quiet NaN and a signaling NaN; and one row of four values written at the pinned byte offsets, so
  a big-endian store and a writer that stopped short are both refused.
- `the matvec op reproduces ggml's half of every matvec case bit for bit` (golden): 13 cases × 16
  rows compared to `at.ggml` by bits, every byte of the used input row seen to be written, and the
  case walk pinned to 13 cases and the whole file length.
- `the two output halves of every matvec case sit within the bound its README records` (golden,
  rewritten from the op-vs-ggml bound test): the bound is now a property of the file's two halves;
  each format's measured difference still equals the recorded number to the printed `%.6g`
  rounding, and every non-zero exact row is counted.
- `matvec refuses a short vector, a short scratch and a row past a golden case` (golden): the short
  scratch is one byte under `input_row_bytes` of that case, and the last row's value is compared
  with `at.ggml`.
- `the op prices each format's input row at the bytes its vec_dot port holds` (golden):
  `input_row_bytes(kind, 2560)` equals `vec_dot_ports`' `input_bytes` for all 13 formats
  (10240, 5120, 5120, 2720 three times, 2920 seven times).
- `the vec_dot section of every matvec case is operand b in the type its header names` and
  `the thirteen vec_dot ports write ggml's half of their matvec cases bit for bit` and
  `no matvec vec_dot row answers the exact dot of the same row`: unchanged.
- matvec unit tests (src): the row-walk values change to the Q8_0/Q8_K arithmetic — a Q8_0 fixture
  row of scale 1.0 and quants 0..31 against a vector of ones answers 496.0 exactly (already
  representable), and the f32 fixture keeps 36/72/108; the cancelling fixture still answers 8.0
  through `dot_f32`'s f64 accumulator, and the `[0x3f80_0001, -1.0]` fixture now answers the f32
  product, 1.0 (0x3F80_0000), where the old op answered 0x3F98_9680; `ScratchTooSmall` is pinned at
  `input_row_bytes - 1` bytes and at exactly that many bytes; every refusal keeps `out` unwritten.

## 8. Fitness risks

| op | gate | base (this tree, `$TMPDIR/fitness-base.json`) | after |
|---|---|---|---|
| build | build_ok | 1 | not run |
| tests | test_ok, tests=723 | 1, 723 | not run |
| releasesafe tests | test_releasesafe_ok | 1 | not run |
| format | fmt_ok | 1 | not run |
| asserts | assert_density ≥ 2, density_asserts 988 / density_functions 487 | 2.028747433264887 | not run |
| size | loc (track) | 37751 | not run |
| comments | comment_ratio ≤ 0.307, line_citations ≤ 100 | 0.303, 100 | not run |
| test count | tests no_decrease | 723 | not run |
| style | usize_count ≤ 0, fn_lines_max ≤ 65 | 0, 65 | not run |
| goldens | golden_regen_ok == 1 | 1 | not run |
| model | forward_rel_l2_layer0 (track, task gate ≤ 1e-3), forward_routes_matched | 0.010235526084745088, 0 | not run |
| mutation | mutants_survived ≤ 0 | not run (base run had no FITNESS_MUTATION_BASE) | not run |

```fitness-prediction
{"files":82,"functions":637,"tests":726,"loc":38077,"fn_lines_max":65,"line_length_max":100,"asserts":1025,"assert_density":2.004024144869215,"density_asserts":996,"density_functions":497,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":843,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.304,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.955551070242233E-8,"forward_routes_matched":0}
```

## 9. Out of scope

- No change to `tests/golden/gen/` (the goldens and their generator already hold ggml's half), to
  `fitness/` (including the `forward_*` thresholds), or to any other op.
- No fused or vectorized kernel: this op stays the reference form, one row at a time.
- No f16/bf16 model path is claimed: the real model stores no F16 tensor; the F16 golden case is
  what pins those two arms.
- `quant/dequantize.zig` and `dequantize_rows` stay: they are how `gamma` and the conv kernel are
  read.
