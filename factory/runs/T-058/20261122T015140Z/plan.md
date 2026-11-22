PLAN
## T-058: Quantized matvec reference op

## 1. Goal

Add `src/ops/matvec.zig`: `out[r] = row(first_row + r) · x` for a quantized tensor, each row
dequantized with `quant/dequantize.zig`'s `dequantize_rows` into the caller's one-row scratch, the
products taken in `f64`, summed in index order, rounded to `f32` once — the arithmetic
`tests/golden/gen/ops.c` calls `exact_dots` — and pin it against the five matvec cases of
`tests/golden/ops/matvec.bin`: bit for bit against each case's exact half, within the per-format
bound the README records against ggml's half.

## 2. Assumptions

- The task's `tensor: Tensor` is the pair `src/quant/dequantize.zig` already takes,
  `gguf/model_files.zig`'s `Tensor` (a parsed `TensorInfo` plus the bytes it views); that is "what
  fits `dequantize_rows` best", so the signature is the task's, unchanged. `first_row` is `u64`
  there too (`src/quant/dequantize.zig:104`).
- "Rows out of range" is measured against `tensor.data.len / row_bytes(type, dimensions[0])`, the
  count `dequantize_rows` counts rows by — never against the declared `dimensions[1]`. A
  `first_row` equal to that count is legal exactly when `out.len == 0`.
- "Every row matches the exact golden output bit for bit" and "ggml's own output within the bound"
  are read off the case framing T-050 shipped: the output section of a matvec case holds the
  `row_count` ggml values first, then the `row_count` exact values (`gen/ops.c:635` picks
  `got[value]` below `ggml_values` and `exact[value - ggml_values]` from there, and the measured
  distances in §4.3 equal the README's five figures).
- The bound test compares this op's rows against ggml's stored half — the same quantity the
  generator measured — because the bit-for-bit test already pins this op to the exact half.
- The declared `dimensions[1]` is never read, so the unit fixtures declare one row while their bytes
  hold more; that is deliberate (see Appendix A's last test).

## 3. Files

| path | purpose | change |
| --- | --- | --- |
| `src/ops/matvec.zig` | the reference op: one `pub fn matvec`, its guards, its `f64` dot, 11 unit tests and their fixtures | new, 386 lines (Appendix A) |
| `src/ops.zig` | area root: re-export `matvec`, register the file in the root's `test` block, and re-export the four names the golden test module needs from below the area | +13, -0 (Appendix B) |
| `build.zig` | the `ops` test step: `@import("quant")` must resolve to the ops root, because `src/ops/matvec.zig` pulls `src/quant/dequantize.zig` and `src/gguf/tensor_type.zig` into the ops module | +6, -1 (Appendix C) |
| `tests/golden/ops_test.zig` | the three golden tests over `matvec.bin`, the per-format bound table, and the three test helpers they share | +236, -0, appended at end of file (Appendix D) |
| `tests/golden/sample.zig` | one word: `pub const Case = struct {`, so the new helpers in `ops_test.zig` can name the case type | +1, -1 (Appendix E) |

Line counts are `git diff --no-index --numstat` against the scratch copy this plan was measured on,
and `wc -l` of the pasted files; paste the appendices, do not retype them.

Nothing else changes: `src/main.zig`, `src/cli/`, `src/quant*`, `src/gguf/`, `bench/`,
`tests/golden/gen/`, the golden `.bin` files and `tests/golden/ops/README.md` are read-only here.

## 4. Design

One new product function and its guards (§4.1), the module wiring that lets one test
step see both the op and the golden framing (§4.2), and the three golden tests with their shared
helpers (§4.3). Appendices A–E hold the measured bytes of every file.

### 4.1 The op (`src/ops/matvec.zig`)

```zig
pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, scratch: []f32) !void
```

`const Tensor = gguf_model.Tensor;` is a file-local name for `gguf/model_files.zig`'s pair; the
annotation is the inferred error set (`!void`), measured to compile as written. Do not write an
explicit set: it would have to list every error `row_bytes` and `dequantize_rows` pass through
(`NotBlockAligned`, `TooManyElements`, `SizeMismatch`, `NotWholeRows`), and only the inferred
annotation was measured here — an unmeasured one is how T-037's plan shipped an unwritable set.

Locals, all explicitly sized:

- `row_elements: u64 = tensor.info.dimensions[0]` — one row's element count.
- `row_stride_bytes: u64 = try tensor_type_module.row_bytes(tensor.info.tensor_type, row_elements)`
  — one row's byte count.
- `rows: u64 = @intCast(out.len)`, `data_bytes: u64 = @intCast(tensor.data.len)`,
  `rows_in_data: u64 = data_bytes / row_stride_bytes`.
- `one_row: []f32 = scratch[0..@intCast(row_elements)]` — the window reused for every row.
- In the row loop: `sum: f64 = 0.0` per row, and the element loop walks the two equal-length
  slices together (`for (one_row, x) |row_value, x_value|`), so no element index is formed. The row
  loop is `for (out, 0..) |*value, index|`, whose `index` is a `usize` and is widened inline as
  `first_row + @as(u64, index)` — a bare `first_row + index` will not typecheck against `u64`.

Guard order, exactly as Appendix A lines 45–58 hold it (each guard's own input is pinned in §7):

1. `if (row_elements == 0) return error.NotWholeRows;` — before the row price, because a zero-length
   row prices at 0 bytes and `data_bytes / row_stride_bytes` would divide by zero (a Zig panic, not
   an error).
2. `try row_bytes(...)` — carries `NotBlockAligned` and `TooManyElements` from the size table.
3. `if (@as(u64, x.len) != row_elements) return error.VectorLengthMismatch;` — `!=`, not `>`: a
   longer `x` is refused too.
4. `if (@as(u64, scratch.len) < row_elements) return error.ScratchTooSmall;`
5. `if (first_row > rows_in_data) return error.RowOutOfRange;` — `>` so an empty run at the row
   limit is legal.
6. `if (rows > rows_in_data - first_row) return error.RowOutOfRange;` — the subtraction cannot
   underflow: guard 5 ran first.

Arithmetic (Appendix A lines 60–68): for each `index` in `0..rows`, dequantize row
`first_row + @as(u64, index)` with `dequantize_module.dequantize_rows(tensor, that_row, one_row)`,
then `sum += @as(f64, row_value) * @as(f64, x_value);` over the pairs of `one_row` and `x` in
increasing element order, and `value.* = @floatCast(sum);` — one rounding to f32, no f32 product,
no f32 total.
Nothing is allocated, no slice outlives the call.

Assertions in the op (Appendix A):

- `assert(row_stride_bytes >= 1); // Precondition: the row count and the window divide by this` —
  the same shape `src/quant/dequantize.zig:dequantize_rows` ships; it checks `tensor_type.zig`'s
  table against this division, not the line above it.
- The file's `comptime` block pins the fixtures against that table (fireable: each names an edit to
  `tensor_type.zig` or to the fixture that trips it):
  `counted.len == 3 * row_bytes(.f32, 8)`, `quantized.len == 2 * row_bytes(.q8_0, 32)`,
  `block_bytes(.q8_0) == 34`, `block_elements(.q8_0) == 32`, `cancelling.len == 40`,
  `products.len == 8`, and the byte-order reads `readInt(u32, counted[0..4], .little) == 0x3f80_0000`,
  `readInt(u16, quantized[0..2], .little) == 0x3c00`, `readInt(u16, quantized[34..36], .little) ==
  0x4000`.
- No postcondition assert was kept over `rows_in_data * row_stride_bytes` or
  `(first_row + rows) * row_stride_bytes`: floor division and the two guards above make both
  unfireable, and the round's `no-vacuous-asserts` gate plus the style contract reject that shape.

### 4.2 Module wiring (Appendix C, Appendix B)

`src/ops/matvec.zig` path-imports `../gguf/model_files.zig`, `../gguf/tensor_type.zig` and
`../quant/dequantize.zig`, so those files become part of the `ops` module. `tests/golden/ops_test.zig`
imports both `ops` and `quant`, and Zig roots one file in one module: measured, with `build.zig`
unchanged, `zig build test` fails with

```
src/gguf/tensor_type.zig:1:1: error: file exists in modules 'quant' and 'ops'
```

The fix is one line: the ops test step's `quant` import points at `ops_module`. That makes
`src/ops.zig` the root that `@import("quant")` resolves to for this step, so `ops.zig` re-exports the
three names `tests/golden/sample.zig` and `ops_test.zig` ask of it (`TensorType`, `row_bytes`,
`from_u32`) plus `Tensor` for the new test helpers. `sample.zig`, `framing_test.zig` and
`dequantize_test.zig` are otherwise untouched.

### 4.3 The golden tests (Appendix D)

- `matvec_bounds: [_]MatvecBound` — one row per format, `{kind, relative_max, rounding}`, the
  README's five `%.6g` figures and half the width of that figure's last printed digit. Measured in
  the scratch copy by printing the same quantity the generator prints
  (`largest_relative_difference`, `tests/golden/gen/ops.c:380`):

  | format | measured | README figure | |measured − figure| | rounding |
  | --- | --- | --- | --- | --- |
  | q4_k | 0.042646946268 | 0.0426469 | 4.63e-11 | 5.0e-8 |
  | q6_k | 0.093887817872 | 0.0938878 | 1.79e-9 | 5.0e-8 |
  | iq3_s | 0.032559947867 | 0.0325599 | 4.79e-9 | 5.0e-8 |
  | iq4_xs | 0.027051004843 | 0.027051 | 4.84e-10 | 5.0e-7 |
  | bf16 | 0.004789363678 | 0.00478936 | 3.68e-10 | 5.0e-9 |

- `matvec_operand_a(case: sample.Case, bytes: []const u8) Tensor` builds the pair the op is handed:
  `dimensions = .{ case.vector_elements, case.row_count, 1, 1 }`, `dimension_count = 2`,
  `offset = 0`, `data = bytes`. It asserts `bytes.len == case.tensor_bytes` (fires when a caller
  slices the wrong length).
- `matvec_sections(file, position, case) MatvecSections` returns `a`, `b`, `ggml`, `exact` — the four
  byte sections, offsets derived only from the header the reader already checked
  (`a = position + 16`, `b = a + case.tensor_bytes`, `output = b + case.vector_bytes`,
  `half = case.row_count * 4`, `ggml = [output, half)`, `exact = [output + half, half)`). It asserts
  `case.output_values == 2 * case.row_count`.
- `largest_relative_difference(got: []const f32, exact: []const f32) f64` mirrors the C function,
  zero exact values skipped, asserting `got.len == exact.len and got.len > 0` and `compared >= 1`.

## 5. Template

- `src/ops/swiglu.zig` — the file's shape: `//!` header naming the arithmetic and the golden that
  pins it, `const assert = std.debug.assert;`, one `pub fn`, then `/// Test fixture:` blocks and the
  tests. `src/ops.zig` registers the file in its `test { _ = @import(...); }` block and re-exports
  the op name (Appendix B copies that root's existing pattern).
- `src/quant/dequantize.zig:dequantize_rows` — the row-counting arithmetic (`data.len /
  row_bytes(...)`), the row-price guard chain, and the `assert(row_stride_bytes >= 1)` shape.
- `tests/golden/ops_test.zig:test "the swiglu op reproduces its golden within its recorded bound"` —
  the walk shape: `files[...]`, `sample.Cases.init(file.bytes, file.kind)`, `position`, `consumed`,
  `walked`, and the closing `expectEqual(walked, cases.len)` / `expectEqual(file.file_bytes, position)`.
- Because Appendices A and D hold the validated files, follow them verbatim; the only judgment left
  is where Appendix D is inserted (the end of `ops_test.zig`).

## 6. Steps

Each `Check:` line was run in the scratch copy `$TMPDIR/t058` with all steps applied; paste its
output, and stop on a mismatch.

1. Create `src/ops/matvec.zig` with Appendix A's bytes.
   `Check: wc -l src/ops/matvec.zig` → `386 src/ops/matvec.zig`
2. Replace `src/ops.zig` with Appendix B's bytes.
   `Check: wc -l src/ops.zig` → `36 src/ops.zig`
3. Apply Appendix C to `build.zig`: its hunk is the whole change — a five-line comment before
   `ops_tests.root_module.addImport("ops", ops_module);` and `quant_module` becoming `ops_module`
   on the line after it.
   `Check: grep -n 'addImport("quant"' build.zig` →
   `103:    ops_tests.root_module.addImport("quant", ops_module);`
4. Apply Appendix E to `tests/golden/sample.zig`.
   `Check: grep -n 'pub const Case = struct' tests/golden/sample.zig` → `164:pub const Case = struct {`
5. Append Appendix D to the end of `tests/golden/ops_test.zig` (after the closing `}` of
   `test "the swiglu op reproduces its golden within its recorded bound"`).
   `Check: wc -l tests/golden/ops_test.zig` → `1069 tests/golden/ops_test.zig`
6. `zig fmt src tests build.zig && zig build test`
   `Check: zig fmt src tests build.zig` prints nothing (the appendices are already formatted);
   `zig build test` exits 0. A `failed command: … --listen=-` line alongside exit 0 is the test
   binary writing to stderr, not a failure — read the exit code.
7. Unit-test and golden-test counts.
   `Check: grep -c '^test ' src/ops/matvec.zig` → `11`
   `Check: awk 'NR>=837' tests/golden/ops_test.zig | grep -c '^test '` → `3`
8. Diff size.
   `Check: git diff --numstat` → `6  1  build.zig`, `13  0  src/ops.zig`, `1  1  tests/golden/sample.zig`,
   `236  0  tests/golden/ops_test.zig`, and `386` new lines in the untracked `src/ops/matvec.zig`.
9. Analyzer over the whole tree, the same call `fitness/run.sh` makes:
   `~/.local/state/factory/analyzer/bin/analyzer --build build.zig $(find src tests -name '*.zig' | sort)`
   `Check:` `tests 278`, `loc 14358`, `files 37`, `functions 190`, `fn_lines_max 48`,
   `line_length_max 100`, `asserts 323`, `assert_density 2.0709677419354837`,
   `vacuous_asserts 0`, `usize_count 0`, `layer_violations 0`, `unregistered_files 0`,
   `unreferenced_files 0`. No mutation run and no `zig build fuzz` is a step here: the round runs
   them, and a whole-tree pass is the stall.

## 7. Tests

Eleven unit tests in `src/ops/matvec.zig` (Appendix A) and three golden tests in
`tests/golden/ops_test.zig` (Appendix D). Every refusal is asserted against a buffer prefilled with
`unwritten = @bitCast(@as(u32, 0xFFFF_FFFF))`, a quiet NaN no fixture can produce, and the fixtures
are pinned by a `comptime` byte map (§4.1) before any dot is compared.

1. `one row of the tensor becomes one output value` — rows 0, 1 and 2 of a 3-row f32 fixture, one
   element of `out` at a time, give 36.0, 72.0, 108.0: `(r + 1) * 8 * 9 / 2`. Pins the row index
   arithmetic: dropping `+ index` or a wrong byte stride lands elsewhere.
2. `a run of rows reaches the end of the tensor exactly` — `out.len` 3 from `first_row` 0 and
   `out.len` 2 from `first_row` 1 both succeed: `first_row + rows == rows_in_data` is accepted, so
   the bound is reached and not stepped over (kills `>=` in guard 6).
3. `the last row is in range and one row past the tensor is refused with `out` untouched` — row 2
   succeeds (108.0); `first_row` 3 answers `RowOutOfRange` and every slot keeps `unwritten`; a
   3-element run at `first_row` 1 (2 rows fit, 3 do not) is refused whole, which is what separates
   guard 6 from a bound taken from `first_row` alone.
4. `an empty run is legal at the row limit and refused one past it` — `out.len` 0 at `first_row` 3
   of 3 rows succeeds (kills `>=` in guard 5), at 4 it answers `RowOutOfRange`, and the untouched
   scratch proves the empty run dequantized nothing.
5. `` `x` one element short and one element long are both refused `` — 7 and 9 elements against a
   row of 8, both `VectorLengthMismatch`, `out` untouched: the `!=` has a case on each side, so
   weakening it to `>` or `<` dies.
6. `a `scratch` shorter than one row is refused and one row long is enough` — 7 elements answers
   `ScratchTooSmall` and keeps `unwritten`; a slice of exactly 8 succeeds; a 9-element scratch
   succeeds and its 9th slot keeps `unwritten`, so only `scratch[0..row_elements]` is touched and
   `<=` in guard 4 dies.
7. `the buffer guards run before the range guard, and the row price before both` — the guard-order
   pins, each with an input that trips two guards and expects the first guard's error: short `x`
   **and** empty scratch → `VectorLengthMismatch`; empty scratch **and** `first_row` 9 →
   `ScratchTooSmall`; a 255-element `q8_0` row (no whole number of its 32-element blocks) with both
   buffers wrong → `NotBlockAligned`, in two variants (`first_row` 0 and 9); a zero-element row with
   a wrong `x` and an empty scratch → `NotWholeRows`, and again with an empty `x` — the case that
   keeps guard 1 ahead of the divide-by-zero.
8. `a row longer than the size table allows is refused as TooManyElements` — `dimensions[0] =
   row_elements_max + 32` (2^45 + 32, one block past the table's limit) answers `TooManyElements`
   with empty buffers: the row price is answered before the buffer guards and the range guard.
9. `the dot is summed in f64 and its products are taken in f64` — row
   `[1e8, 1, 1, 1, 1, 1, 1, 1, 1, -1e8]` with a vector of ones answers exactly `0x4100_0000` (8.0);
   an f32 total absorbs the ones and answers 0.0. Row `[0x3f80_0001, -1.0]` against `[1e7, 1e7]`
   answers `0x3f98_9680` (1.1920929); f32 products give exactly 1.0. Both pins are on bits, not
   approximate values.
10. `a quantized row is dequantized before it is dotted` — two whole Q8_0 blocks (34 bytes each,
    scales the f16 patterns 0x3c00 and 0x4000, values 0..31) with a vector of 32 ones answer 496.0
    and 992.0 (496 = 32·31/2); a run that read the raw bytes, read one block twice, or used a
    32-byte stride instead of 34 misses both. Then row 1 alone (`first_row` 1) gives 992.0 and the
    untouched rest of `out` proves only one slot was written.
11. `the row range comes from the tensor's bytes, not from its declared shape` — the fixture declares
    one row while its bytes hold three: row 2 is in range and answers 108.0, which a bound read from
    `dimensions[1]` would refuse.
12. `the matvec op reproduces the exact half of every matvec case bit for bit` — the walk over
    `matvec.bin`'s five cases; for each, one call with `out.len == row_count`, `first_row` 0 and a
    one-row scratch, then `count_differences(rows, at.exact) == 0`. Every row of `out` and every
    element of the scratch window is then checked not to hold `unwritten`, which is the proof that
    all 16 rows of each case were dequantized. Closes with `walked == matvec_cases.len` and
    `position == file.file_bytes`.
13. `the matvec op matches ggml's own rows within the bound its README records` — the same walk;
    `largest_relative_difference(ggml_half, this op's rows)` must be within `rounding` of the
    README's figure for that case's format (`expectApproxEqAbs`), so the op is neither wrong nor
    silently slack against ggml. The `comptime` block asserts one bound per case in the walk's order
    (`matvec_bounds.len == matvec_cases.len == sample.case_count_max`, and each
    `bound.kind == case.kind`), and the loop asserts `bound.kind == one.tensor_type` before using
    it, so a bound cannot be applied to the wrong format. Exceeding it prints the format, the
    measured distance and the bound, then fails with `error.GgmlBoundExceeded`.
14. `matvec refuses a short vector, a short scratch and a row past a golden case` — on each golden
    case, in this order: `x` one element short with a full scratch → `VectorLengthMismatch`; a full
    `x` with a scratch one element short and `first_row` 99 → `ScratchTooSmall` (the scratch answers,
    which is what separates it from the range refusal); a full `x` and full scratch with `first_row`
    99 → `RowOutOfRange`. `out` is reset to `unwritten` before each case and checked after each
    refusal, so a partial write shows up. Then the case's **last** row
    (`first_row == row_count - 1`, one element of `out`) reproduces the last f32 of the exact half
    bit for bit, and `first_row == row_count` answers `RowOutOfRange` with the other 15 slots of the
    buffer still `unwritten`.

Mutation-relevant pins, stated here so no separate pass is run: guard swaps and weakenings in §4.1
are killed by items 2, 4, 5, 6, 7, 8 (order) and 3, 5, 6 (bounds); deleting guard 1 panics on a
division by zero in item 7; dropping `first_row + index` or changing the stride is killed by items
1, 2, 10; f32 accumulation or an f32 product by item 9; a missing `@floatCast` by items 9, 12
(type error) and the golden bit-for-bit walk.

## 8. Fitness risks

- **`line-length` (gate `line_length_max <= 100`)** — the first draft of this design measured 104 in
  `src/ops.zig:15` (a trailing comment on the `tensor_type` import) and 102 in an unwrapped
  `position += sample.case_header_bytes + …` line. Appendices B and D hold the shortened versions;
  measured over the whole tree: 100. `zig fmt` wraps nothing, so keep lines as typed.
- **`assert-density` (floor 2.0)** — measured 2.0709677419354837 after the change (base 2.1140939597315436):
  the analyzer counts asserts inside counted functions, so the op carries one and each new test
  helper one or two. Do not author a restatement assert to raise it.
- **`no-vacuous-asserts` (base 0, `no_increase`)** — every assert here names an independent edit:
  `bytes.len == case.tensor_bytes` (a wrong slice length in the caller), `case.output_values ==
  2 * case.row_count` (a case whose output section is not two halves), `values.len > 0` in
  `untouched` (an empty slice passed by a later caller), `compared >= 1` (a golden half that is all
  zeros), and the `comptime` fixture map (a table or fixture change). Nothing asserts a division's
  own floor, and no assert compares a constant with its own definition.
- **`referenced-files` / `registered-files`** — `src/ops/matvec.zig` is reachable from the `ops`
  module root and appears in `src/ops.zig`'s `test` block (Appendix B); the golden `.bin` it uses is
  already `@embedFile`d in `ops_test.zig`.
- **`layering` / `import-cycles`** — the new file imports only `../gguf/model_files.zig`,
  `../gguf/tensor_type.zig` and `../quant/dequantize.zig`: own area plus areas below. Measured
  `layer_violations 0`, `import_cycles 0`.
- **`fn-lines` (60)** — `matvec` runs 29 lines (Appendix A lines 41–69); measured `fn_lines_max 48`,
  unchanged.
- **`usize` / `allocation` / `todo` / `history-refs`** — no `usize`, no allocator parameter and no
  allocation site (`allocation_sites 3` unchanged, and `matvec.zig` has no allocation site, so no
  `checkAllAllocationFailures` test is required), no `TODO`, no `T-0NN` in the new text: measured
  `usize_count 0`, `todo_count 0`, `history_refs 0`.
- **Module wiring** — §4.2's `build.zig` line is applied and measured, including the error it fixes.
  The three `test` binaries of the other steps are untouched; `zig build test` runs the same four
  steps and exits 0.
- **`inspect_real_ok`, `fuzz_ok`** — the product binary and the fuzz tests are unchanged; `fuzz_tests`
  stays 5. Not re-run in the scratch copy, so no prediction beyond "unchanged" is claimed.
- **Mutation (the round's pass)** — the risks are the guard weakenings and the accumulation width;
  §7 names the killing input for each. The test-file helpers in Appendix D sit outside `test` blocks
  and are planted, which is why they assert their own preconditions.

```fitness-prediction
{"files": 37, "functions": 190, "tests": 278, "loc": 14358, "fn_lines_max": 48, "line_length_max": 100, "asserts": 323, "assert_density": 2.071, "density_functions": 155, "usize_count": 0, "todo_count": 0, "history_refs": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0, "alloc_untested_files": 0, "fuzz_tests": 5, "unreferenced_files": 0, "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1}
```

## 9. Out of scope

- No change to `src/main.zig`, `src/cli/`, `src/cli.zig`, `src/model/`, `src/quant*`, `src/gguf/`,
  `bench/`, `docs/`, `fitness/` or `BACKLOG.md`. In particular `dequantize_rows`,
  `tensor_type.zig` and the size table are read as they are — no new export there.
- No change to `tests/golden/gen/ops.c`, to any `.bin` under `tests/golden/ops/`, or to
  `tests/golden/ops/README.md`. The goldens were generated by T-050; regenerate nothing, and never
  read the 83.6 GB model.
- No fast matvec, no SIMD, no `vec_dot_type` quantization of `x`, no per-row scratch growth, no
  multi-row scratch, no `f16` accumulation, no fused dequantize-and-dot, no `Model`-level wiring, and
  no M2/M5 tolerance plumbing. This op is the reference; the kernels come later.
- No mutation run of any kind by the implementer (the round runs it), no new fuzz test, no
  `checkAllAllocationFailures` test — the op does not allocate.
- Do not add the op to the `cli` or to `main.zig`, do not register `src/ops/matvec.zig` in a second
  module, and do not write an explicit error-set annotation on `matvec` (§4.1).
- No report file beyond the round's own `round-N/implementer.md`.

## Appendix A: `src/ops/matvec.zig` (386 lines, the whole file)

```zig
//! The reference matvec: `out[r]` is the dot of row `first_row + r` of a quantized tensor with
//! `x`. This is the plain form M5's fast kernels are measured against, so it is written for exact
//! agreement with one arithmetic and not for speed: each row is dequantized with
//! `quant/dequantize.zig`'s `dequantize_rows` into the caller's one-row scratch buffer, dotted in
//! `f64` in index order, and its sum rounded to f32 once. `tests/golden/gen/ops.c` names that
//! arithmetic `exact_dots` (`tests/golden/gen/ops.c:358`), which sums
//! `sum += (double) scratch[element] * (double) x[element];` over `element` in `[0, rows)`,
//! and ends with `out[row] = (float) sum;`. Its output is the second half of the output
//! section of every case of `tests/golden/ops/matvec.bin`, which this op reproduces bit for
//! bit. ggml's own matvec, the first half of the same section, quantizes `x` to the format's
//! `vec_dot_type` before it dots, and differs by the per-format bound that file's README
//! records.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig"); // a tensor: its info plus its own bytes
const tensor_type_module = @import("../gguf/tensor_type.zig");
const dequantize_module = @import("../quant/dequantize.zig");

const Tensor = gguf_model.Tensor; // the `model_files` pair: a parsed info and the bytes it views

/// `out[r]` holds the dot of row `first_row + r` (0-based) of `tensor` with `x`, for every `r` in
/// `0..out.len`. One row is `tensor.info.dimensions[0]` elements wide and costs
/// `row_bytes(tensor.info.tensor_type, row_elements)` bytes, so the tensor holds
/// `tensor.data.len / row_stride_bytes` rows, the count `dequantize_rows` counts them by.
///
/// `x` is one row long and `scratch` at least one row long: only `scratch[0..row_elements]`
/// is read or written, and that one-row window is reused for every row of the run. Nothing is
/// allocated, and no view of `tensor.data`, `x` or `scratch` outlives the call.
///
/// A row length the size table refuses is answered as the row itself (`NotBlockAligned`,
/// `TooManyElements`), and a row of no elements as `NotWholeRows`: the same answers
/// `dequantize_rows` gives the same tensor. `x` of any other length is `VectorLengthMismatch`
/// and a `scratch` shorter than one row `ScratchTooSmall`, both refused before a byte of the
/// tensor is priced. `first_row` past the tensor's row count, or a run of `out.len` rows that
/// does not fit in `tensor.data`, is `RowOutOfRange`; the run is bounded before the first row
/// is dequantized, so a refusal leaves every element of `out` and of `scratch` as it found
/// them. `first_row` equal to the row count is legal exactly when `out` is empty, and
/// `out.len` of 0 writes nothing.
pub fn matvec(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, scratch: []f32) !void {
    const row_elements: u64 = tensor.info.dimensions[0];
    // A row of no elements prices at zero bytes, and the division below would divide by that.
    // The answer is the one `dequantize_rows` gives a tensor whose `dimensions[0]` is zero.
    if (row_elements == 0) return error.NotWholeRows;
    const row_stride_bytes: u64 = try tensor_type_module.row_bytes(
        tensor.info.tensor_type,
        row_elements,
    );
    assert(row_stride_bytes >= 1); // Precondition: the row count and the window divide by this
    if (@as(u64, x.len) != row_elements) return error.VectorLengthMismatch;
    if (@as(u64, scratch.len) < row_elements) return error.ScratchTooSmall;

    const rows: u64 = @intCast(out.len);
    const data_bytes: u64 = @intCast(tensor.data.len);
    const rows_in_data: u64 = data_bytes / row_stride_bytes; // the tensor's own row count
    if (first_row > rows_in_data) return error.RowOutOfRange; // equal only when `out` is empty
    if (rows > rows_in_data - first_row) return error.RowOutOfRange; // cannot go negative: above

    const one_row: []f32 = scratch[0..@intCast(row_elements)]; // one row of the caller's buffer
    for (out, 0..) |*value, index| {
        try dequantize_module.dequantize_rows(tensor, first_row + @as(u64, index), one_row);
        var sum: f64 = 0.0; // wider than any product or partial sum, as `exact_dots` keeps it
        for (one_row, x) |row_value, x_value| {
            sum += @as(f64, row_value) * @as(f64, x_value); // the product too, not only the total
        }
        value.* = @floatCast(sum); // the one rounding from the f64 sum to the f32 result
    }
}

/// Test helper: whether every slot of `values` still holds `unwritten`, so the refusal that
/// came before this wrote none of them - a partial write shows up here. A NaN never equals
/// itself, so the bits are compared, not the value.
fn untouched(values: []const f32) bool {
    assert(values.len > 0); // Precondition: an empty slice says nothing about the write.
    for (values) |value| {
        if (@as(u32, @bitCast(value)) != 0xFFFF_FFFF) return false;
    }
    return true;
}

/// What no row of any fixture below can produce: every value they quantize or hold is a small
/// number, so a slot still carrying this pattern (a quiet NaN) was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test fixture: three rows of eight f32 values, row `r` holding `(r + 1) * 1, ..., (r + 1) * 8`,
/// so the dot of row `r` with a vector of eight ones is `(r + 1) * 36` - 36 is 8 * 9 / 2, the sum
/// of 1 through 8.
const counted: [3 * 8 * 4]u8 = blk: {
    var bytes: [3 * 8 * 4]u8 = undefined;
    for (0..3) |row| {
        for (0..8) |element| {
            const value: f32 = @floatFromInt((row + 1) * (element + 1));
            const at = (row * 8 + element) * 4;
            std.mem.writeInt(u32, bytes[at..][0..4], @bitCast(value), .little);
        }
    }
    break :blk bytes;
};

/// Test fixture: the one row of `cancelling_values`, ten f32 values that add to 8 only when the
/// running total is wider than f32: 1e8 has an ulp of 8 there, so an f32 total absorbs the eight
/// ones and ends at 0.0.
const cancelling_values = [_]f32{ 1e8, 1, 1, 1, 1, 1, 1, 1, 1, -1e8 };
const cancelling: [40]u8 = blk: {
    var bytes: [40]u8 = undefined;
    for (cancelling_values, 0..) |value, index| {
        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }
    break :blk bytes;
};

/// Test fixture: the one row `[0x3f80_0001, -1.0]` of two f32 values, which are 1.0000001192 and
/// -1.0, dotted below with the two 1e7 values of `wide` (0x4b18_9680). Each product needs the
/// 24 bits of one mantissa times the 24 of the other, which no f32 holds: taken in f32 the
/// first product is 0x4b18_9681, exactly 10000001, and the pair sums to 0x3f80_0000, one;
/// taken in f64 it is 10000001.1920929 and they sum to 0x3f98_9680.
const product_values = [_]f32{ @bitCast(@as(u32, 0x3f80_0001)), -1.0 };
const products: [8]u8 = blk: {
    var bytes: [8]u8 = undefined;
    for (product_values, 0..) |value, index| {
        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }
    break :blk bytes;
};

/// Test fixture: two whole Q8_0 blocks, 34 bytes each - a little-endian f16 scale and 32 signed
/// quantized values. Block `r` scales by `r + 1` and holds 0, 1, ..., 31, so its dequantized row
/// is `(r + 1) * 0, ..., (r + 1) * 31` and its dot with a vector of 32 ones is `(r + 1) * 496`;
/// 496 is 32 * 31 / 2, the sum of 0 through 31. The scales are the f16 patterns 0x3c00 (1.0) and
/// 0x4000 (2.0).
const quantized: [2 * 34]u8 = blk: {
    var bytes: [2 * 34]u8 = undefined;
    for (0..2) |block| {
        const scale: u16 = if (block == 0) 0x3c00 else 0x4000; // 1.0 and 2.0 as f16
        std.mem.writeInt(u16, bytes[block * 34 ..][0..2], scale, .little);
        for (0..32) |element| {
            bytes[block * 34 + 2 + element] = @intCast(element);
        }
    }
    break :blk bytes;
};

/// Test helper: a tensor of `kind` whose `dimensions[0]` is `row_elements` and whose data is
/// `bytes`: the `model_files` pair `dequantize_rows` is handed, built here so a row length of any
/// shape can be named. The declared second dimension is 1 whatever the bytes hold, which no path
/// through the op reads.
fn tensor_of(kind: tensor_type_module.TensorType, row_elements: u64, bytes: []const u8) Tensor {
    return .{
        .info = .{
            .name = "fixture",
            .dimensions = .{ row_elements, 1, 1, 1 },
            .dimension_count = 2,
            .tensor_type = kind,
            .offset = 0,
        },
        .data = bytes,
    };
}

comptime {
    // The fixtures against the size table the op prices rows with: `counted` is three f32 rows of
    // eight elements and `quantized` two whole Q8_0 blocks, and a byte count that disagrees with
    // the table would make every range below agree with the wrong bytes.
    assert(counted.len == 3 * (tensor_type_module.row_bytes(.f32, 8) catch unreachable));
    assert(quantized.len == 2 * (tensor_type_module.row_bytes(.q8_0, 32) catch unreachable));
    // The `quantized` fixture spells Q8_0's geometry out in bytes - a 34-byte block of 32
    // elements - so the table that prices those bytes is pinned against it here too.
    assert(tensor_type_module.block_bytes(.q8_0) == 34);
    assert(tensor_type_module.block_elements(.q8_0) == 32);
    assert(cancelling.len == 10 * 4); // ten f32 values, four bytes each
    assert(products.len == 2 * 4); // and here two
    // Byte order, read back as the tensor's data section: the first value of `counted` is the f32
    // 1.0 (0x3f800000) and the first scale of `quantized` is the f16 1.0 (0x3c00), so a fixture
    // built in the wrong order is caught before any dot is compared.
    assert(std.mem.readInt(u32, counted[0..4], .little) == 0x3f80_0000);
    assert(std.mem.readInt(u16, quantized[0..2], .little) == 0x3c00);
    assert(std.mem.readInt(u16, quantized[34..36], .little) == 0x4000);
}

/// Test helper: eight 1.0 values, as long as one row of `counted`.
fn ones8() [8]f32 {
    return @splat(1.0);
}

test "one row of the tensor becomes one output value" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [1]f32 = .{unwritten};

    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 36.0), made[0]);
    // The same buffer and the same `x` at the last row: row 1 is scaled by 2 and row 2 by 3, so a
    // run that read the same bytes twice, or at a 4-byte stride, lands somewhere else.
    try matvec(&made, tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 72.0), made[0]);
    try matvec(&made, tensor, 2, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[0]);
}

test "a run of rows reaches the end of the tensor exactly" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [3]f32 = @splat(unwritten);

    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 36.0), made[0]);
    try std.testing.expectEqual(@as(f32, 72.0), made[1]);
    try std.testing.expectEqual(@as(f32, 108.0), made[2]);
    // Rows 1 and 2: `first_row + out.len` is exactly the tensor's three rows, and the run that
    // asks for one more is refused below, so this bound is reached and not stepped over.
    @memset(&made, unwritten);
    try matvec(made[0..2], tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 72.0), made[0]);
    try std.testing.expectEqual(@as(f32, 108.0), made[1]);
}

test "the last row is in range and one row past the tensor is refused with `out` untouched" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    // 96 bytes of f32 at 32 bytes a row is 3 rows: row 2 is the last the bytes hold.
    try matvec(&made, tensor, 2, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[0]);
    @memset(&made, unwritten);
    try std.testing.expectError(error.RowOutOfRange, matvec(&made, tensor, 3, &ones, &row));
    assert(untouched(&made));
    // A run that starts inside the tensor and asks past its end is refused whole: rows 1 and
    // 2 fit and row 3 does not, so a bound taken from `first_row` alone would write two.
    var three: [3]f32 = @splat(unwritten);
    try std.testing.expectError(error.RowOutOfRange, matvec(&three, tensor, 1, &ones, &row));
    assert(untouched(&three));
}

test "an empty run is legal at the row limit and refused one past it" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = @splat(unwritten);
    var none: [0]f32 = .{};
    // Three rows, so row 3 is the end of the tensor and asks for nothing.
    try matvec(&none, tensor, 3, &ones, &row);
    try std.testing.expectError(error.RowOutOfRange, matvec(&none, tensor, 4, &ones, &row));
    assert(untouched(&row)); // no row was asked for, so no row of the scratch was written
}

test "`x` one element short and one element long are both refused" {
    const tensor = tensor_of(.f32, 8, &counted);
    var row: [8]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    // One row is eight elements, so seven and nine sit on either side of the comparison: a guard
    // that only refused the short side would take the long vector and dot the first eight of it,
    // which is the value the test below would accept.
    const short: [7]f32 = @splat(1.0);
    const long: [9]f32 = @splat(1.0);
    try std.testing.expectError(
        error.VectorLengthMismatch,
        matvec(&made, tensor, 0, &short, &row),
    );
    try std.testing.expectError(
        error.VectorLengthMismatch,
        matvec(&made, tensor, 0, &long, &row),
    );
    assert(untouched(&made));
}

test "a `scratch` shorter than one row is refused and one row long is enough" {
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var made: [1]f32 = .{unwritten};
    var short: [7]f32 = @splat(unwritten);
    try std.testing.expectError(
        error.ScratchTooSmall,
        matvec(&made, tensor, 0, &ones, &short),
    );
    assert(untouched(&short)); // the refusal wrote no part of the buffer it was given
    // Eight is a row, and nine is more than a row: only the first eight of the nine are used, so
    // the ninth slot keeps what it was handed.
    var wide: [9]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, wide[0..8]);
    try std.testing.expectEqual(@as(f32, 36.0), made[0]);
    try matvec(&made, tensor, 0, &ones, &wide);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(wide[8])));
}

test "the buffer guards run before the range guard, and the row price before both" {
    const tensor = tensor_of(.f32, 8, &counted);
    const short_x: [7]f32 = @splat(1.0);
    var empty: [0]f32 = .{};
    var made: [1]f32 = .{unwritten};
    // `x` too short and no scratch at all: the length of `x` is the guard that runs first.
    try std.testing.expectError(
        error.VectorLengthMismatch,
        matvec(&made, tensor, 0, &short_x, &empty),
    );
    // A scratch of no rows and a `first_row` past the end: the scratch is the guard that runs.
    try std.testing.expectError(
        error.ScratchTooSmall,
        matvec(&made, tensor, 9, &ones8(), &empty),
    );
    // A row length the size table refuses, with both buffers wrong as well: the row's own refusal
    // comes first, because it is a fact about the tensor and not about the caller's buffers.
    // 255 is no whole number of `q8_0`'s 32-element blocks.
    const broken = tensor_of(.q8_0, 255, &quantized);
    const wide: [255]f32 = @splat(1.0);
    var big: [255]f32 = @splat(unwritten);
    try std.testing.expectError(error.NotBlockAligned, matvec(&made, broken, 0, &wide, &empty));
    try std.testing.expectError(error.NotBlockAligned, matvec(&made, broken, 9, &wide, &big));
    // An empty row, with an `x` that does not match it: still the row's own refusal, which is
    // also what keeps the division by the stride from dividing by zero.
    const empty_row = tensor_of(.f32, 0, &counted);
    try std.testing.expectError(
        error.NotWholeRows,
        matvec(&made, empty_row, 0, &short_x, &empty),
    );
    const none: [0]f32 = .{};
    try std.testing.expectError(error.NotWholeRows, matvec(&made, empty_row, 0, &none, &empty));
}

test "a row longer than the size table allows is refused as TooManyElements" {
    const tensor = tensor_of(
        .q8_0,
        tensor_type_module.row_elements_max + 32, // 2^45 + 32, one block past the limit
        &quantized,
    );
    var made: [1]f32 = .{unwritten};
    const none_x: [0]f32 = .{};
    const none_scratch: [0]f32 = .{};
    // No `x` of that length exists here, so the refusal must come before the two buffer guards,
    // which is what the case above pins as well.
    try std.testing.expectError(
        error.TooManyElements,
        matvec(&made, tensor, 0, &none_x, &none_scratch),
    );
    assert(untouched(&made));
}

test "the dot is summed in f64 and its products are taken in f64" {
    // Ten values whose f32 running total absorbs the eight ones into 1e8 and ends at 0.0; the f64
    // total keeps them and rounds once, to 8.0 exactly (0x41000000).
    const cancelling_tensor = tensor_of(.f32, 10, &cancelling);
    const ones: [10]f32 = @splat(1.0);
    var row: [10]f32 = undefined;
    var made: [1]f32 = .{unwritten};
    try matvec(&made, cancelling_tensor, 0, &ones, &row);
    assert(@as(u32, @bitCast(made[0])) == 0x4100_0000); // 8.0, and an f32 total answers 0.0
    // Two products of 24-bit mantissa times 24-bit exponent: an f32 product is 1e7 + 1 exactly,
    // so the pair sums to 1.0, while the f64 products sum to 1.1920929 (0x3f98_9680).
    const products_tensor = tensor_of(.f32, 2, &products);
    const wide: [2]f32 = .{ 1e7, 1e7 };
    var two: [2]f32 = undefined;
    @memset(&two, unwritten);
    try matvec(&made, products_tensor, 0, &wide, &two);
    assert(@as(u32, @bitCast(made[0])) == 0x3f98_9680);
}

test "a quantized row is dequantized before it is dotted" {
    const tensor = tensor_of(.q8_0, 32, &quantized);
    const ones: [32]f32 = @splat(1.0);
    var row: [32]f32 = undefined;
    var made: [2]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, &row);
    // 496 and 992 are the two rows' sums; the raw bytes of a Q8_0 block sum to neither, and a run
    // that read block 0 twice, or at a 32-byte stride instead of 34, misses the scale of block 1.
    try std.testing.expectEqual(@as(f32, 496.0), made[0]);
    try std.testing.expectEqual(@as(f32, 992.0), made[1]);
    // One row at a time, out of the same buffer: row 1 alone starts at byte 34.
    @memset(&made, unwritten);
    try matvec(made[0..1], tensor, 1, &ones, &row);
    try std.testing.expectEqual(@as(f32, 992.0), made[0]);
    assert(untouched(made[1..]));
}

test "the row range comes from the tensor's bytes, not from its declared shape" {
    // `tensor_of` declares one row while the bytes hold three: the count these bounds come from
    // is `data.len / row_bytes`, so the third row is in range here and a bound read from
    // `dimensions[1]` would refuse it.
    const tensor = tensor_of(.f32, 8, &counted);
    const ones: [8]f32 = @splat(1.0);
    var row: [8]f32 = undefined;
    var made: [3]f32 = @splat(unwritten);
    try matvec(&made, tensor, 0, &ones, &row);
    try std.testing.expectEqual(@as(f32, 108.0), made[2]);
}
```

## Appendix B: `src/ops.zig` (36 lines, the whole file)

```zig
//! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
//! module's relative `@import` inside the directory of that module's root file, so a test rooted
//! in `tests/golden/` cannot name `src/ops/rms_norm.zig` as a path; it imports this root instead.
//! Only names are re-exported here: `main.zig` names this root in its test block, and the product
//! reaches an op by path from the file that calls it; nothing re-declares a type or a table.
//! It is
//! also the area root of `src/ops/`: the block at the end names every file of the area, so a
//! file no other file imports still reaches the build and its tests run. The area sits above
//! `quant`
//! and below `model`, the order `fitness/analyzer/src/layers.zig` lists: an op knows the slices
//! its caller hands it and nothing of the model that calls it, so a value the model reads out of
//! the GGUF metadata arrives as an argument.

const gguf_model = @import("gguf/model_files.zig"); // the tensor pair an op is handed
// The size table prices the rows an op reads.
const tensor_type_module = @import("gguf/tensor_type.zig");

pub const Tensor = gguf_model.Tensor;
pub const TensorType = tensor_type_module.TensorType;
pub const row_bytes = tensor_type_module.row_bytes;
pub const from_u32 = tensor_type_module.from_u32;

const rms_norm_module = @import("ops/rms_norm.zig");
const swiglu_module = @import("ops/swiglu.zig");
const matvec_module = @import("ops/matvec.zig");

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

pub const matvec = matvec_module.matvec;

test {
    _ = @import("ops/rms_norm.zig");
    _ = @import("ops/swiglu.zig");
    _ = @import("ops/matvec.zig");
}
```


## Appendix C: `build.zig` (one hunk, measured to apply with `git apply` and to leave the
measured file byte for byte)

```
diff --git a/build.zig
index 4e9a4c5..7ef6102 100644
--- a/build.zig
+++ b/build.zig
@@ -94,7 +94,12 @@ pub fn build(b: *std.Build) void {
             .optimize = optimize,
         }),
     });
+    // `src/ops/matvec.zig` imports `src/quant/dequantize.zig` by path, so the `ops` module holds
+    // every file the `quant` module roots, and Zig keeps one file in one module. The name `quant`
+    // still resolves in this module - `tests/golden/sample.zig`, shared with the two test modules
+    // above, imports it - but to the ops root, which re-exports the table names the framing prices
+    // a case with.
     ops_tests.root_module.addImport("ops", ops_module);
-    ops_tests.root_module.addImport("quant", quant_module);
+    ops_tests.root_module.addImport("quant", ops_module);
     test_step.dependOn(&b.addRunArtifact(ops_tests).step);
 }
```

The two imports at lines 62 and 74 (`golden_tests`, `dequantize_tests`) keep pointing at
`quant_module`; only the `ops_tests` block changes. Measured, after this step:
`grep -n 'addImport("quant"' build.zig` prints 62 and 74 against `quant_module` and 103
against `ops_module`.

## Appendix D: the block appended to `tests/golden/ops_test.zig` (233 lines: lines 837–1069 of
the measured file)

Appended after the closing `}` of
`test "the swiglu op reproduces its golden within its recorded bound"`; the file goes from 833 to
1069 lines. It uses names the file already holds: `files`, `matvec_cases`, `matvec_bin`,
`count_differences`, `f32_values`, `f32_at`, `unwritten`, and `sample`'s `case_header_bytes`,
`f32_bytes_per_element`, `case_vector_elements_max` (4 096), `case_row_count_max` (16) and
`case_count_max` (5).

```zig
// The five matvec cases of `matvec.bin` hold ggml's `row_count` values first and C's `exact_dots`
// after them, and `src/ops/matvec.zig` runs that second arithmetic, so its output is pinned
// bit against the second half. Against ggml's own half it is pinned to the bound the format's
// entry in the README's "Matvec accuracy" table records: what that format's `vec_dot_type`
// quantization of the input vector costs, measured over that case's 16 rows. The bound is
// written to the seven significant digits the README prints; the test below measures the same
// quantity the generator measures, `largest_relative_difference` of `tests/golden/gen/ops.c:380`,
// and prints what it finds beside these constants when the two disagree.
const MatvecBound = struct {
    kind: TensorType,
    relative_max: f64, // the README's figure, printed `%.6g` by `tests/golden/gen/ops.c:699`
    rounding: f64, // half the width of that figure's last printed digit, in relative units
};
const matvec_bounds = [_]MatvecBound{
    .{ .kind = .q4_k, .relative_max = 0.0426469, .rounding = 5.0e-8 },
    .{ .kind = .q6_k, .relative_max = 0.0938878, .rounding = 5.0e-8 },
    .{ .kind = .iq3_s, .relative_max = 0.0325599, .rounding = 5.0e-8 },
    .{ .kind = .iq4_xs, .relative_max = 0.027051, .rounding = 5.0e-7 },
    .{ .kind = .bf16, .relative_max = 0.00478936, .rounding = 5.0e-9 },
};

comptime {
    // One bound per matvec case, in the order `matvec_cases` holds them.
    assert(matvec_bounds.len == matvec_cases.len);
    assert(matvec_bounds.len == sample.case_count_max);
    for (matvec_bounds, matvec_cases) |bound, case| {
        assert(bound.kind == case.kind); // the bound belongs to the format, not to a row
        assert(bound.relative_max > 0.0); // a bound of zero would pin an op that equals ggml
        assert(bound.rounding > 0.0 and bound.rounding < bound.relative_max / 100.0);
    }
}

/// Test helper: the operand `a` of a matvec case as the `model_files` pair `matvec` is handed:
/// the case's block bytes, and the shape its header declares, two dimensions of
/// `vector_elements` by `row_count`, which is what `ops.c` wrote the tensor with.
fn matvec_operand_a(
    case: sample.Case,
    bytes: []const u8,
) Tensor {
    assert(bytes.len == case.tensor_bytes); // Precondition: the case's whole operand `a`
    return .{
        .info = .{
            .name = "matvec operand a",
            .dimensions = .{ case.vector_elements, case.row_count, 1, 1 },
            .dimension_count = 2,
            .tensor_type = case.tensor_type,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// Test helper: the four byte sections of the case that starts at `position` in the file. The
/// offsets come from the header the reader has already checked, which is what keeps these slices
/// inside the embedded bytes; `exact` is the second half of the output section.
const MatvecSections = struct {
    a: []const u8,
    b: []const u8,
    ggml: []const u8, // ggml's `row_count` values
    exact: []const u8, // `exact_dots`' `row_count` values
};
fn matvec_sections(file: []const u8, position: u64, case: sample.Case) MatvecSections {
    assert(case.output_values == 2 * case.row_count); // Precondition: two halves of `row_count`
    const a_start: u64 = position + sample.case_header_bytes;
    const b_start: u64 = a_start + case.tensor_bytes;
    const output_start: u64 = b_start + case.vector_bytes;
    const half: u64 = case.row_count * sample.f32_bytes_per_element;
    return .{
        .a = file[a_start..][0..case.tensor_bytes],
        .b = file[b_start..][0..case.vector_bytes],
        .ggml = file[output_start..][0..half],
        .exact = file[output_start + half ..][0..half],
    };
}

/// Test helper: the largest relative difference between `got` and `exact` over the values whose
/// exact value is not zero - the quantity `largest_relative_difference` of
/// `tests/golden/gen/ops.c:380` measures, and the one the README reports per format.
fn largest_relative_difference(got: []const f32, exact: []const f32) f64 {
    assert(got.len == exact.len and got.len > 0); // Precondition: one value per row
    var largest: f64 = 0.0;
    var compared: u32 = 0;
    for (got, exact) |ggml_value, exact_value| {
        const want: f64 = @floatCast(exact_value);
        if (want == 0.0) continue; // a zero exact value has no relative difference to state
        const difference: f64 = @abs((@as(f64, ggml_value) - want) / want);
        if (difference > largest) largest = difference;
        compared += 1;
    }
    assert(compared >= 1); // 16 rows of real weights never all dot to zero
    return largest;
}

test "the matvec op reproduces the exact half of every matvec case bit for bit" {
    // `matvec.bin`, the second of the three files: it names no format, so its walk accepts the
    // five cases it holds, and every one of them is 16 rows of 2 560 elements, the widths the
    // three buffers below are sized for.
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        // One call for the case's 16 rows from row 0, over one row of scratch: the exact half of
        // the output section is C's `exact_dots`, reproduced value for value.
        try matvec(rows, operand, 0, vector, &scratch);
        try std.testing.expectEqual(@as(u32, 0), count_differences(rows, at.exact));
        // Every row of the case was written, and the scratch window the op reuses holds the last
        // row it read: no slot of either keeps the quiet NaN no row of this file can produce.
        for (rows) |value| try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        for (scratch[0..one.vector_elements]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        }
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}

test "the matvec op matches ggml's own rows within the bound its README records" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_row_count_max]f32 = undefined;
    var ggml: [sample.case_row_count_max]f32 = undefined;
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        try matvec(rows, operand, 0, vector, &scratch);
        // ggml's own 16 values are the first half of the output section and the exact ones the
        // second, so the distance from this op to ggml is the distance the README measured:
        f32_values(at.ggml, ggml[0..one.row_count]);
        const difference = largest_relative_difference(ggml[0..one.row_count], rows);
        const bound = matvec_bounds[walked];
        assert(bound.kind == one.tensor_type); // the walk is in the table's order
        if (difference > bound.relative_max + bound.rounding) {
            std.debug.print("matvec {s}: ggml differs by {d}, the bound is {d}\n", .{
                @tagName(one.tensor_type), difference, bound.relative_max,
            });
            return error.GgmlBoundExceeded;
        }
        // The README prints `%.6g`, six significant digits, so its figure is the measured distance
        // rounded and may sit that half-digit either side of it. This is what keeps the recorded
        // bound from being slack this op sits far inside: the measured distance agrees with it.
        try std.testing.expectApproxEqAbs(bound.relative_max, difference, bound.rounding);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
}

test "matvec refuses a short vector, a short scratch and a row past a golden case" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        const operand = matvec_operand_a(one, at.a);
        // The case's own input vector: the refusals below answer whatever it holds, and the one
        // call that is asked to succeed reproduces the exact value the case records for its row.
        f32_values(at.b, x[0..one.vector_elements]);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        // The run's slots are reset for every case: a previous case's last-row call wrote slot 0,
        // and a refusal is only checkable against a buffer that starts empty of results.
        @memset(&made, unwritten);
        // One element short of a row, and a whole row of scratch: the vector's length answers.
        try std.testing.expectError(
            error.VectorLengthMismatch,
            matvec(rows, operand, 0, x[0 .. one.vector_elements - 1], &scratch),
        );
        // A whole vector, a scratch one element short of a row, and a `first_row` past the case:
        // the scratch answers, which is what tells the two refusals apart.
        try std.testing.expectError(
            error.ScratchTooSmall,
            matvec(
                rows,
                operand,
                99,
                vector,
                scratch[0 .. one.vector_elements - 1],
            ),
        );
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(rows, operand, 99, vector, &scratch),
        );
        // Neither refusal wrote a slot of the run: every one keeps the pattern no row of this
        // file produces, so a partial write before the guard would show up here.
        for (made[0..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        // Row 15 of 16 is the last the case holds, and its value is the last of the exact half;
        // row 16 is past the case, and the refusal writes no slot of the run it was given.
        @memset(&made, unwritten);
        const last: []f32 = made[0..1];
        try matvec(last, operand, one.row_count - 1, vector, &scratch);
        const at_last: u64 = (one.row_count - 1) * sample.f32_bytes_per_element;
        try std.testing.expectEqual(f32_at(at.exact, at_last), last[0]);
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(last, operand, one.row_count, vector, &scratch),
        );
        // The one-row run wrote exactly one slot: the 15 slots it was not asked for keep the
        // pattern no row of this file produces.
        for (made[1..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
    }
}
```

## Appendix E: `tests/golden/sample.zig` (one line, at line 164)

```
pub const case_count_max: u32 = 5;

/// One op case: what its header declares, and the three section lengths derived from that.
/// None of the three lengths comes from the file, and the walk slices by them.
pub const Case = struct {
    tensor_type: TensorType,
    vector_elements: u32, // elements of operand b, and of one row of operand a
```

The block is lines 160–166 of the measured file, and the file is 422 lines before and after: only
line 164 changes, from `const Case = struct {` to `pub const Case = struct {`. Its doc comment
and the two fields shown below it stay as they are.
