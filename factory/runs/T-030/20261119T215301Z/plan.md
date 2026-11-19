# T-030: Dequantize F32, F16 and BF16, and the golden harness

## 1. Goal

Give the runtime its first dequantization path — `dequantize(tensor_type, blocks, out)` for F32,
F16 and BF16 — sized from `gguf/tensor_type.zig`'s table and **bit-exact** against
`tests/golden/quant/{f32,f16,bf16}.bin`, as the pattern the next seven format tasks copy.

## 2. Assumptions

- The task's file list wins over its "one file per format" preamble: `src/quant/float.zig` holds
  all three float formats (one function each), `src/quant/dequantize.zig` holds the one dispatch.
  A `src/quant/float/{f32,f16,bf16}.zig` split is not wanted.
- `src/quant.zig` is added as the module root the golden test imports (the task names it as the
  example). It only re-exports four names; it is not a second copy of anything, and `src/main.zig`
  keeps importing the files directly.
- The row-level functions in `float.zig` are `pub` and take the size relation as a precondition:
  `dequantize` is the checked entry point, the format functions are what the next tasks (and the
  ops area) will call with rows they already priced. Each asserts its precondition once, because a
  `pub fn` can also be handed a wrong row by hand.
- `error.SizeMismatch`, `error.UnsupportedTensorType` join the existing
  `error.NotBlockAligned` / `error.TooManyElements` that `row_bytes` already returns; the error
  set of `dequantize` is those four.
- No CLI change, no `bench/` change, no real-model read: this task is reachable from tests only.

## 3. Files

| file | change | purpose |
|---|---|---|
| `src/quant/float.zig` | new | F32 copy, F16 and BF16 dequantizers; the ggml ports and their citations; unit tests of the bit patterns. |
| `src/quant/dequantize.zig` | new | the single `dequantize`: prices the row with `row_bytes`, refuses the wrong byte count, dispatches, refuses the formats with no dequantizer yet; unit tests of the errors. |
| `src/quant.zig` | new | module root at `src/` for the golden test module: re-exports `TensorType`, `from_u32`, `row_bytes`, `dequantize`. |
| `tests/golden/dequantize_test.zig` | new | walks all samples of the three golden files, compares every value by bit pattern, reports sample/element/both patterns. |
| `build.zig` | modify | a `quant` module rooted at `src/quant.zig` plus a second golden test binary that imports it (mirrors the existing `tensor_type` + `framing_test.zig` block). |
| `src/main.zig` | modify | one `test { _ = @import("quant/dequantize.zig"); _ = @import("quant/float.zig"); }` block, so Zig analyzes those files and their tests run. |

Nothing else changes: `src/gguf/tensor_type.zig`, `tests/golden/framing_test.zig`,
`tests/golden/quant/*`, `tests/golden/gen/*` and `docs/` are read-only for this task.

## 4. Design

### 4.1 `src/quant/float.zig`

Imports: `std`, `assert = std.debug.assert`. No allocator, no I/O, no other module.

```zig
pub const f32_element_bytes: u32 = 4;   // sizeof(float)              in ggml-common.h
pub const f16_element_bytes: u32 = 2;   // sizeof(ggml_fp16_t)
pub const bf16_element_bytes: u32 = 2;  // sizeof(ggml_bf16_t)

comptime {
    assert(f32_element_bytes == @sizeOf(f32));
    assert(f16_element_bytes == @sizeOf(u16));
    assert(bf16_element_bytes == @sizeOf(u16));
}

pub fn dequantize_f32(blocks: []const u8, out: []f32) void
pub fn dequantize_f16(blocks: []const u8, out: []f32) void
pub fn dequantize_bf16(blocks: []const u8, out: []f32) void
fn f16_to_f32(stored: u16) f32   // returns the f32 value, not its bits
fn bf16_to_f32(stored: u16) f32
```

Each row function: `assert(blocks.len == out.len * <type>_element_bytes);` as its one
precondition (units: bytes), then one `for (out, 0..) |*element, index|` loop that reads
`std.mem.readInt(u16 or u32, blocks[base..][0..N], .little)` at `base = index * <element_bytes>`
and writes `element.*`. `bf16_to_f32` stays three lines long (below the analyzer's 5-line density
floor) and needs no assert of its own; `f16_to_f32` carries two.

`f16_to_f32` is `ggml_compute_fp16_to_fp32` (`ggml/src/ggml-impl.h:396`) operation for operation:

```zig
const wide: u32 = @as(u32, stored) << 16;
const sign: u32 = wide & 0x8000_0000;
const twice: u32 = wide +% wide;              // C's `w + w` on uint32_t: wraps for negatives
const exp_offset: u32 = 0xE0 << 23;
const exp_scale: f32 = 0x1.0p-112;
const normalized: f32 = @as(f32, @bitCast((twice >> 4) + exp_offset)) * exp_scale;
const magic_mask: u32 = 126 << 23;
const magic_bias: f32 = 0.5;
const denormalized: f32 = @as(f32, @bitCast((twice >> 17) | magic_mask)) - magic_bias;
const denormalized_cutoff: u32 = 1 << 27;
const subnormal: bool = twice < denormalized_cutoff;
const chosen: u32 = if (subnormal) @bitCast(denormalized) else @bitCast(normalized);
const result: u32 = sign | chosen;
```

Two assertions at the end of `f16_to_f32`, on the exponent field, paired (neither is implied by
the line above it; both were checked over all 65536 stored patterns in the scratch copy):

```zig
const special: bool = (stored & 0x7C00) == 0x7C00; // stored infinity or NaN
assert(special or (result & 0x7F80_0000) != 0x7F80_0000); // a finite f16 never reaches inf/NaN
assert(!special or (result & 0x7F80_0000) == 0x7F80_0000); // a stored one keeps its exponent
```

`bf16_to_f32` is `return @bitCast(@as(u32, stored) << 16);` — `ggml-impl.h:611`.

`dequantize_f32` writes `element.* = @bitCast(std.mem.readInt(u32, …, .little));`: ggml's
`type_traits` entry for `GGML_TYPE_F32` (`ggml/src/ggml.c:663`) sets **no** `to_float` field, so
the copy *is* the conversion. Do not write "ggml has no type_traits entry for F32" — it has one,
it just sets no `to_float`.

Doc-comment citations, all verified against the checkout
(`/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src`): `ggml.c:449`
`ggml_fp16_to_fp32`, `ggml-impl.h:448` `GGML_FP16_TO_FP32`, `ggml-impl.h:396`
`ggml_compute_fp16_to_fp32`, `ggml.c:459` `ggml_bf16_to_fp32`, `ggml-impl.h:639`
`GGML_BF16_TO_FP32`, `ggml-impl.h:606`/`:611` `ggml_compute_bf16_to_fp32`.

### 4.2 `src/quant/dequantize.zig`

```zig
const tensor_type_module = @import("../gguf/tensor_type.zig");
const float = @import("float.zig");
const TensorType = tensor_type_module.TensorType;

pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void;
```

Body, in this order — the order is the design:

```zig
const expected_bytes: u64 = try tensor_type_module.row_bytes(tensor_type, out.len);
if (blocks.len != expected_bytes) return error.SizeMismatch;
switch (tensor_type) {
    .f32 => float.dequantize_f32(blocks, out),
    .f16 => float.dequantize_f16(blocks, out),
    .bf16 => float.dequantize_bf16(blocks, out),
    else => return error.UnsupportedTensorType,
}
```

Invariants to state in the doc comment: `blocks.len == row_bytes(tensor_type, out.len)` exactly,
else `error.SizeMismatch`; a row length that is not a whole number of blocks is
`error.NotBlockAligned` and one over `row_elements_max` is `error.TooManyElements`, both from
`row_bytes` and both read **before** `blocks` is; an unimplemented format is
`error.UnsupportedTensorType`. Nothing is allocated and no view of `blocks` outlives the call, so
`blocks` may be a window into a mapped shard.

`dequantize` itself carries **no** runtime assertion, and says why in a comment (the precedent is
`main.zig`'s `parse_args`): every claim it could assert about these arguments is already a
documented error answer, and asserting one would turn a refusal into a panic. Its file instead
carries the cross-table `comptime` block, which is where the claims that are not about
caller-supplied values live:

```zig
comptime {
    assert(float.f32_element_bytes == tensor_type_module.block_bytes(.f32));
    assert(float.f16_element_bytes == tensor_type_module.block_bytes(.f16));
    assert(float.bf16_element_bytes == tensor_type_module.block_bytes(.bf16));
    assert(tensor_type_module.block_elements(.f32) == 1);
    assert(tensor_type_module.block_elements(.f16) == 1);
    assert(tensor_type_module.block_elements(.bf16) == 1);
}
```

Test-only constants in the same file:
`const fixture_block_bytes: u32 = tensor_type_module.block_bytes_max;` with
`comptime { assert(fixture_block_bytes == 210); }` (Q6_K, the widest block) and
`assert(tensor_type_module.block_bytes(.q6_k) == 210);`.

### 4.3 `src/quant.zig`

A 9-line façade, no functions: `pub const TensorType`, `pub const from_u32`, `pub const
row_bytes` (all from `gguf/tensor_type.zig`) and `pub const dequantize` (from
`quant/dequantize.zig`). Its doc comment says why it exists: Zig resolves a module's relative
imports inside the directory of that module's root file, so the golden test needs a module rooted
at `src/`; `main.zig` imports the same files directly and nothing is duplicated.

### 4.4 `tests/golden/dequantize_test.zig`

```zig
const quant = @import("quant");                    // build.zig points it at src/quant.zig
const samples_f32 = @embedFile("quant/f32.bin");   // f16.bin, bf16.bin the same way

const header_bytes: u64 = 16;              // u32 type_id, u32 elements, u64 byte_count
const f32_bytes_per_element: u64 = 4;
const element_count_max: u32 = 4_096;      // one model sample; sizes the out buffer
const model_sample_count: u32 = 2;
const sample_count_max: u32 = model_sample_count + 1; // the synthetic sample too
const file_bytes_max: u64 = 65_568;        // f32.bin, read off the file

const Sample = struct { tensor_type: quant.TensorType, elements: u32, blocks: []const u8, values: []const u8 };
const Progress = struct { sample: Sample, rest: []const u8 };
const Walk = struct { samples: u32, elements: u64 };   // what one walk covered
const Golden = struct { bytes: []const u8, kind: quant.TensorType, samples: u32, elements: u64 };

fn read_sample(bytes: []const u8, expected: quant.TensorType) !Progress
fn compare_sample(out: []const f32, values: []const u8, sample_index: u32) u32 // mismatch count
fn check_file(all: []const u8, kind: quant.TensorType) !Walk
```

`read_sample` guards, in order (each is the reason the next line's slicing is safe):
`bytes.len < header_bytes → error.TruncatedSample`; read the three header fields little-endian;
`quant.from_u32(type_id)` (refuses ids outside the 13 with `error.UnsupportedTensorType`);
`kind != expected → error.TypeMismatch`; `elements == 0 → error.EmptySample`;
`elements > element_count_max → error.TooManyElements` (before any multiply);
`block_bytes != try quant.row_bytes(kind, elements) → error.ByteCountMismatch` — the width comes
from the product's table, never from the file's own count;
`block_bytes + elements*4 > bytes.len - header_bytes → error.TruncatedSample`.

`compare_sample` loops `for (out, 0..) |element, index|`, reads the expected bits with
`std.mem.readInt(u32, values[base..][0..4], .little)` at `base = index * f32_bytes_per_element`,
takes the made bits with `const made: u32 = @bitCast(element);`, and on inequality prints
`"sample {d} element {d}: expected {x:0>8}, dequantized {x:0>8}\n"` (sample index, element index,
both patterns) and counts. `std.debug.print` returns `void` in Zig 0.17 — no `try`.

`check_file` owns `var out: [element_count_max]f32 = undefined;` (the buffer every sample writes
into; nothing escapes it), walks while `rest.len > 0`, stops the walk with
`error.SampleCountTooLarge` at `sample_count_max`, calls `quant.dequantize`, adds the mismatch
count, and returns `error.ValueMismatch` when the count is non-zero. `all.len == 0` answers
`error.TruncatedSample` first, so an empty buffer cannot pass.

The table and its fixture-shape assertions (all four sizes read off the files in this session):

```zig
comptime {
    assert(samples_f32.len == 65_568);
    assert(samples_f16.len == 49_242);
    assert(samples_bf16.len == 49_242);
    assert(sample_count_max == 3);
    assert(element_count_max * f32_bytes_per_element == 16_384);
}
const golden = [_]Golden{
    .{ .bytes = samples_f32, .kind = .f32, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_f16, .kind = .f16, .samples = 3, .elements = 8_199 },
    .{ .bytes = samples_bf16, .kind = .bf16, .samples = 3, .elements = 8_199 },
};
comptime {
    assert(golden.len == 3);
    for (golden) |file| {
        assert(file.bytes.len <= file_bytes_max);
        assert(file.bytes.len > file.elements * f32_bytes_per_element);
    }
}
```

### 4.5 Measured bit patterns (the literals every test below expects)

From `tests/golden/quant/{f16,bf16}.bin`'s synthetic tail (58 bytes = 16 header + 14 blocks + 28
values) and from the same ggml functions compiled in the scratch copy:

| stored F16 | made f32 bits | | stored BF16 | made f32 bits |
|---|---|---|---|---|
| `0x0000` | `0x0000_0000` | | `0x0000` | `0x0000_0000` |
| `0x8000` | `0x8000_0000` | | `0x8000` | `0x8000_0000` |
| `0x7C00` | `0x7F80_0000` | | `0x7F80` | `0x7F80_0000` |
| `0xFC00` | `0xFF80_0000` | | `0xFF80` | `0xFF80_0000` |
| `0x7E00` | `0x7FC0_0000` | | `0x7FC0` | `0x7FC0_0000` |
| `0x0001` | `0x3380_0000` (2⁻²⁴) | | `0x0001` | `0x0001_0000` (2⁻¹³³) |
| `0x7BFF` | `0x477F_E000` (65504) | | `0x7F7F` | `0x7F7F_0000` (3.3895314e38) |

Extra F16 patterns the port is pinned on, measured in the scratch copy over all 65536 inputs:
`0x7C01 → 0x7FC0_2000` (a signaling NaN keeps the payload the scaling gives it — a
"quiet the NaN" conversion gives `0x7FC0_0000`), `0x03FF → 0x387F_C000` (largest subnormal),
`0x0400 → 0x3880_0000` (smallest normal), `0xC000 → 0xC000_0000`.
First values of the model samples: `f16.bin` `0x39D9_0000`, `bf16.bin` `0x3B42_0000`,
`f32.bin` first value byte-identical to its first four block bytes.

Row sizes for the ten formats with no dequantizer yet (`row_bytes(type, elements)`, verified by
the passing test): `.q8_0` 32/34, `.iq4_nl` 32/18, `.q2_0` 64/18, `.q4_k` 256/144, `.q5_k` 256/176,
`.q6_k` 256/210, `.iq3_xxs` 256/98, `.iq3_s` 256/110, `.iq2_s` 256/82, `.iq4_xs` 256/136
(elements/bytes). `block_bytes_max == 210` is Q6_K's, so one `[210]u8` buffer holds every row.

## 5. Template

- `tests/golden/framing_test.zig` — the golden test copies its whole shape: `@embedFile` of the
  same files, `header_bytes`/`f32_bytes_per_element`/`element_count_max`/`sample_count_max`/
  `model_sample_count`, `read_sample`/`check_file`, its error names (`TruncatedSample`,
  `TypeMismatch`, `EmptySample`, `TooManyElements`, `ByteCountMismatch`, `SampleCountTooLarge`),
  and its `comptime` fixture-shape block. Keep the same guard order. Do not import it; it stays a
  separate binary.
- `build.zig`'s existing `tensor_type_module` + `golden_tests` block (lines 26–39) is the exact
  shape of the new `quant_module` + `dequantize_tests` block: `b.createModule`, `b.addTest`,
  `root_module.addImport`, `test_step.dependOn(&b.addRunArtifact(...).step)`.
- `src/main.zig`'s trailing `test { _ = @import("gguf/builder.zig"); }` blocks: add one more of
  the same form (this is the anchor the lessons ask for — Zig only analyzes referenced files).
- `src/gguf/tensor_type.zig` for the style of a `comptime` block that cross-checks two tables.

## 6. Steps

1. Write `src/quant/float.zig` (§4.1) with no tests yet. Add the
   `test { _ = @import("quant/dequantize.zig"); _ = @import("quant/float.zig"); }` block to
   `src/main.zig`, placed after the `gguf/tensor_type.zig` block. `zig build test` must pass; the
   two files' own tests are empty so far, so this step only proves the imports resolve.
2. Add the five `float.zig` tests (§7, names verbatim) with the literals of §4.5. Run
   `zig build test`: all pass. If `@bitCast` complains "must have a known result type", give the
   result type explicitly — `const made: u32 = @bitCast(f16_to_f32(x));` or
   `@as(u32, @bitCast(element))`; Zig 0.17 does not infer it inside `expectEqual`.
3. Write `src/quant/dequantize.zig` (§4.2) with its `comptime` block and no tests;
   `zig build test` passes (the anchor from step 1 compiles it).
4. Add its five tests (§7) and the row-size table of §4.5; `zig build test` passes.
5. Write `src/quant.zig` (§4.3) and the `build.zig` block for `quant_module` +
   `dequantize_tests` (§5). `zig build test` still passes; the new binary has no tests yet.
6. Write `tests/golden/dequantize_test.zig` (§4.4): constants and `comptime` block, then
   `read_sample`, `compare_sample`, `check_file`, the `golden` table, then the four tests. Run
   `zig build test`: the walk over all three files passes, and it prints the mismatch lines of the
   two flipped-byte tests (that is expected output, not a failure).
7. `zig fmt src build.zig tests/golden/dequantize_test.zig`, then hand-check that no line exceeds
   98 columns (`zig fmt` never wraps):
   `python3 - <<'EOF'` or `awk 'length>98 {print FILENAME":"FNR}' src/quant/*.zig
   tests/golden/dequantize_test.zig src/main.zig build.zig src/quant.zig` prints nothing.
8. `fitness/run.sh . /tmp/fitness` — every gate passes and the metrics match §8's prediction.
   `no-vacuous-asserts` is at 0 baseline, so any new vacuous assert fails the round; the asserts
   listed in §4 are the ones measured green in the scratch copy — add none of your own.
9. Do not write any report file; do not run mutation passes.

## 7. Tests

`src/quant/float.zig` (5)

1. `test "an F16 row converts by bit pattern, not by value"` — six stored pairs little-endian
   (`00 3C`, `00 C0`, `FF 7B`, `01 00`, `00 80`, `00 7E`) against
   `0x3F80_0000, 0xC000_0000, 0x477F_E000, 0x3380_0000, 0x8000_0000, 0x7FC0_0000`; then
   `isNan(out[5])` and `signbit(out[4])`. A big-endian read fails on the first pair; a
   shift-and-rebias conversion fails on `0x0001` and on the NaN.
2. `test "the F16 conversion keeps every stored sign and never invents or loses a special"` —
   `for (0..0x1_0000)` over all 65536 patterns: `finite_input != special_made` (the two
   `f16_to_f32` assertions, as a property), and the sign bit of the result equals bit 15 of the
   input. Then a table of the four specials `0x7C00, 0xFC00, 0x7E00, 0x7C01` and the exact
   patterns `0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7FC0_2000` — the property alone would also
   accept a conversion that quiets a NaN.
3. `test "the largest F16 subnormal and the smallest normal stay apart"` — `0x03FF →
   0x387F_C000` and `0x0400 → 0x3880_0000`: a conversion that treats the two the same collapses
   the pair. (Boundary of the `1 << 27` cutoff.)
4. `test "a BF16 row is its stored bits in the high half of each f32"` — the seven patterns of
   the table in §4.5 as 14 little-endian bytes, then `@bitCast(out[0]) & 0xFFFF == 0` and
   `bf16_to_f32(0x0100) → 0x0100_0000`.
5. `test "an F32 row is copied, so every bit pattern means what it says"` — five elements:
   `0x3F80_0000`, `0xC000_0000`, `0x7FC0_0000`, `0x7F80_0001` (a *signaling* NaN whose payload
   survives — a numeric conversion would quiet it), `0x0000_0001` (2⁻¹⁴⁹); plus `isNan(out[3])`
   and `(@bitCast(out[3]) & 0x7F_FF_FF) == 1`.

`src/quant/dequantize.zig` (5)

6. `test "blocks one byte short, or one byte long, are refused for every supported format"` —
   F16 `out[0..4]` with 8 bytes accepted first, then `blocks[0..7]` and `blocks[0..9]` both
   `error.SizeMismatch`; the same pair of refusals for F32 (`blocks[0..3]`/`[0..4]` with
   `out[0..1]`/`out[0..2]`) and BF16 (`[0..1]`/`[0..5]` with `out[0..2]`). This is the
   "one byte short" acceptance test, for all three formats.
7. `test "a format with no dequantizer yet is refused at its exact row size"` — the ten
   (type, elements, bytes) triples of §4.5 in a table, each `error.UnsupportedTensorType`. Because
   each row is exactly `row_bytes`, only the dispatch can refuse them; `cases.len == 10` and
   `block_bytes(.q6_k) == 210` are asserted `comptime`.
8. `test "the size answer comes first, and the row answer before it"` — `.q4_k` with 256 elements
   and **143** bytes → `error.SizeMismatch` (moving the dispatch above the size check lands on
   `UnsupportedTensorType`); `.q4_k` with 255 elements and 144 bytes → `error.NotBlockAligned`
   (so the row check runs before the byte count is compared, even at the exact size); `.f32` with
   2 elements and 7 bytes → `error.SizeMismatch` (a one-element-block format has no unaligned row).
9. `test "an empty row dequantizes to nothing, supported or not"` — `dequantize(kind, &no_bytes,
   &no_values)` succeeds for F32, F16 and BF16 (inline loop), and `.q4_k` with the same empty row
   is `error.UnsupportedTensorType`, not `SizeMismatch`: zero elements is a legal zero-byte row.
10. `test "the dispatch writes every element of out, in the file's byte order"` — the four F16
    patterns `00 3C | 00 C0 | FF 7B | 01 00` → `0x3F80_0000, 0xC000_0000, 0x477F_E000,
    0x3380_0000` through `dequantize` (a dispatch that converted only element 0, or read the pairs
    backwards, fails); then one F32 and one BF16 `-0.0` each, whose sign bit is in the *second*
    byte of the pair → `0x8000_0000`.

`tests/golden/dequantize_test.zig` (4)

11. `test "every F32, F16 and BF16 sample dequantizes to the values ggml wrote, bit for bit"` —
    walk all three files; per file `expectEqual(file.samples, walked.samples)` (2, 3, 3) and
    `expectEqual(file.elements, walked.elements)` (8192, 8199, 8199). Those counts are the elements
    *compared*: a walk that compared each sample's first value only is thousands short. This is
    the bit-exactness claim — 24590 values, including the `-0.0`, `±inf`, NaN and subnormals of
    the synthetic tails. A numeric (`==`) comparison instead of `@bitCast` cannot pass, because
    the samples contain NaN.
12. `test "a flipped value byte is a mismatch, and the walk names the format it belongs to"` —
    copy each file into `[file_bytes_max]u8`, XOR the **last byte** of the file with `0x01`, expect
    `error.ValueMismatch`. For `f16.bin` that byte is the top byte of ggml's `0x477F_E000`
    (65504.0); the same claim covers `f32.bin` and `bf16.bin`. This is the acceptance criterion
    the evaluator checks in a scratch copy.
13. `test "a flipped block byte is a mismatch too, so the blocks really are what is read"` —
    XOR `buffer[header_bytes]` with `0xFF` and expect `error.ValueMismatch` for each file: the
    value section still holds the bytes ggml wrote, so a dequantizer that read the wrong section
    or nothing at all fails here (for F32 this is the only difference).
14. `test "a file that stops inside a sample is refused, not read past its end"` — `samples_f16
    [0..49_239]` → `error.TruncatedSample` (three bytes of the last value missing); a 16-byte
    header walked as another format → `error.TypeMismatch`; the same header with type id `2`
    (Q4_0, outside the 13) → `error.UnsupportedTensorType`; F16 with 4096 elements and a byte
    count of 16384 (F32's width) → `error.ByteCountMismatch`.

Also `+1` test block: the `src/main.zig` anchor counts as a test in the analyzer's `tests` metric.
Expected: 14 named tests + 1 anchor block = 133 → 148.

## 8. Fitness risks

- **`no-vacuous-asserts` (gate, baseline 0)** — the worst risk. Do not add: an assert restating
  `if (blocks.len != expected_bytes) return error.SizeMismatch;` inside `dequantize`; an assert
  that a `comptime` constant equals the constants that define it; a runtime twin of a `comptime`
  assert; a postcondition loop over the slots the loop just guarded. The scratch copy measured
  `vacuous_asserts = 0` with exactly the asserts of §4.
- **`no-history-comments` (gate)** — the analyzer flags `this task`, `the acceptance`, `pub fn `,
  `pub const ` and task ids in comments. The verified wording avoids them (one draft comment had
  "of this task" and failed the gate). Never write a task id in `src/` or `tests/`.
- **`line-length` (gate, ≤100, tree max 98)** — `zig fmt` does not wrap; every line of the new
  code was hand-wrapped to ≤98. Long calls take named locals (`const row`, `const cut`).
- **`assertion-density` (gate ≥2)** — 2.4023 → 2.2526: the eight new density functions carry five
  asserts, which is legal slack; do not add restatements to "improve" it.
- **`tests-never-shrink`** — 133 → 148; deleting or skipping a golden file would still pass the
  walk but fail the counts of test 11.
- **`explicit-int-sizes` (`usize_count`, no_increase from 0)** — never write the token `usize`;
  `out.len * f32_element_bytes` (usize × u32) and slicing with a `u64` are peer-resolved by Zig
  0.17 and compile.
- **`function-length`, `no-recursion`, `bounded-loops`, `handled-errors`, `todo-markers`** — the
  verified code leaves every one unchanged (`fn_lines_max` stays 40, `todo_count` 0). Watch
  `unbounded_loops`: every new loop here has a bounded collection as its source.
- **`real-model-inspect`** — unchanged: nothing in `src/main.zig`'s command path changes; the
  anchor is inside `test {}`.
- **Mutation (tracked, not gated)** — the likely planted mutants and their killers: the size
  comparison flipped or deleted (tests 6, 8 — deleting it turns into a panic from `float.zig`'s
  precondition assert, still a failure); the dispatch moved above the size check (test 8);
  `readInt` byte order (tests 1, 4, 10–13); `f16` cutoff or magic constants (test 3, then the
  model samples in test 11); `element_bytes` width in `float.zig` (tests 5, 6); a row loop that
  writes only element 0 (tests 10, 11); `@bitCast` replaced by a numeric compare (test 11, NaN).

fitness-prediction:

```fitness-prediction
{"tests": 148, "loc": 7105, "assert_density": 2.2526315789473683, "asserts": 214, "density_functions": 95, "functions": 113, "fn_lines_max": 40, "line_length_max": 98, "vacuous_asserts": 0, "usize_count": 0, "history_refs": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 2, "todo_count": 0, "parse_errors": 0, "recursive_fns": 0, "files": 15, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "dependencies": 0, "inspect_real_ok": 1}
```

Every number above was measured by `fitness/run.sh` on a scratch copy of this tree with the design
applied (`$TMPDIR/t030`, this session; base copy in the same session measured
`tests 133, loc 6472, asserts 209, density_functions 87, assert_density 2.4023`). Insertions the
same copy reported: 17 lines in `build.zig`, 5 in `src/main.zig`, and 9 + 220 + 172 + 223 lines in
the four new files.

## 9. Out of scope

- The other ten formats: no `q8_0.zig`, `q4_k.zig`, `iq_*` anything, no `dequantize_q8_0`. Keep
  `error.UnsupportedTensorType` and keep test 7 intact — those tasks delete one row of it each.
- No change to `src/gguf/tensor_type.zig`, `src/main.zig`'s command path, `bench/`, `docs/`,
  `tests/golden/quant/*`, `tests/golden/gen/*`, `fitness/`, or `factory/`.
- No new golden samples, no regeneration (`tests/golden/gen/run.sh` is not run).
- No allocation, no mmap, no CLI flag, no f16 *quantization* (f32→f16) code, no `from_float`.
- No mutation runs, no report files, no extra tests beyond the 14 named above, no asserts beyond
  the ones in §4.
- Do not restructure `float.zig` into one file per format, and do not add a `quant.zig` that holds
  logic rather than re-exports.
