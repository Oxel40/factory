PLAN

## T-031: Dequantize Q8_0 and Q2_0

## 1. Goal

Add the two "one f16 scale times a small integer" block formats to the runtime — a bit-exact port
of `dequantize_row_q8_0` and `dequantize_row_q2_0` — reach them through `quant.dequantize`, and
prove them against the two golden files that `tests/golden/framing_test.zig` already frames.

## 2. Assumptions

- **The design was built and measured, not estimated.** A full copy of this plan's code exists at
  `$TMPDIR/t031/new` (scratch copy of this worktree; `$TMPDIR` is `$HOME/.local/state/factory/tmp/
  planner-20261119T234019Z`). There `zig build test` reports `7/7 steps succeeded; 146/146 tests
  passed` and `fitness/run.sh` reports **all gates pass**. Every bit pattern, byte offset and count
  below is output pasted from that tree, not hand arithmetic. Every expected f32 pattern was
  produced by running the port, and cross-checked for exactness by a separate program that
  multiplied every finite `f16` scale by every `i8` quant in f32 and reported **no inexact
  product** — so no rounding step is possible in this format pair, and any wrong pattern below
  means a wrong port, not a rounding choice.
- **`f16_to_f32` becomes `pub`.** The task says "convert the stored f16 scale once per block" and
  `quant/float.zig:68` already holds a bit-exact conversion that `dequantize_f16` uses. Reusing it
  (one added `pub`) beats a second copy that could drift. Its own tests are untouched.
- **Unit tests live inside the two new `src/quant/` files**, as `float.zig`, `tensor_type.zig` and
  `dequantize.zig` all do; the plan counts no new test files. The two files are reached by two new
  `_ = @import(...)` lines in `src/main.zig`'s test block at line 543 — without them Zig compiles
  neither file and no test in it runs.
- **Both new row functions assert their argument shape** rather than returning an error, exactly as
  `float.zig`'s row functions do: `dequantize` has already priced the row, and the only caller in
  the tree is that switch. This is stated in each doc comment.
- **Size split (why this is one task, not a split):** product lines added are 164 + 164 = 328 lines
  in the two new files, of which ~190 are the unit tests TigerStyle puts in the same file;
  `dequantize.zig` adds 6 product lines (2 imports, 2 switch arms, 2 comment edits) inside its 47
  added lines, the rest being test code. Product code added ≈ 145 lines, under the 300-line cap.
- **Counts in §3 are the output of one command**, run in the scratch copy:
  `git diff --no-index --numstat "$TMPDIR/t031/base" "$TMPDIR/t031/new" | grep -v zig-out`
  (the `zig-out` lines are build artifacts the copy made, not edits). The implementer's own
  `git diff --numstat` over the worktree must print the same added/removed pairs.

## 3. Files

| path | purpose | added / removed (numstat) |
|---|---|---|
| `src/quant/q8_0.zig` | **new.** Port of `dequantize_row_q8_0`: 34-byte block, f16 scale + 32 signed-byte quants. Its unit tests are in this file. | 164 / 0 |
| `src/quant/q2_0.zig` | **new.** Port of `dequantize_row_q2_0`: 18-byte block, f16 scale + 16 bytes holding 64 two-bit codes. Its unit tests are in this file. | 164 / 0 |
| `src/quant/float.zig` | Make the existing f16 conversion reusable: `fn f16_to_f32` → `pub fn f16_to_f32`. Nothing else. | 1 / 1 |
| `src/quant/dequantize.zig` | Two imports, two switch arms, the two formats removed from the unsupported-case table (`cases.len == 10` → `== 8`), and the size/order/dispatch tests extended to them. | 47 / 5 |
| `src/main.zig` | Two `_ = @import("quant/q8_0.zig");` / `_ = @import("quant/q2_0.zig");` lines in the test block at line 543, so Zig compiles the new files and runs their tests. | 2 / 0 |
| `tests/golden/dequantize_test.zig` | `@embedFile` the two golden files, pin their lengths, add both to the `golden` table, retitle the walk's test, re-wrap the module comment. | 16 / 9 |

No other file changes. `src/quant.zig` needs nothing: it re-exports only `dequantize`, which now
dispatches to both formats. `build.zig`, `build.zig.zon`, `bench/`, `fitness/` are untouched, and
`tests/golden/quant/q8_0.bin` / `q2_0.bin` already exist — **do not regenerate them.**

## 4. Design

### 4.1 Layout, from `ggml/src/ggml-common.h`

- `block_q8_0` (`ggml-common.h:252`): `ggml_half d` (2 bytes, little-endian f16) then
  `int8_t qs[QK8_0]` with `QK8_0 = 32` → **34 bytes, 32 elements**. The quants are **signed**: the
  byte `0x80` is the value `-128`, and `0x7F` is `127`.
- `block_q2_0` (`ggml-common.h:188`): `ggml_half d` then `uint8_t qs[QK2_0 / 4]` with
  `QK2_0 = 64` → **18 bytes, 64 elements**, 16 quant bytes, 4 elements per byte. The code in bits
  `1..0` of a byte is element 0 of that byte, bits `3..2` element 1, bits `5..4` element 2, bits
  `7..6` element 3 — **low bits first**. Codes: `00 = -1`, `01 = 0`, `10 = +1`, `11 = +2`, so
  `value = code - 1`, done in integer arithmetic before any float appears.
- These two widths already live in `src/gguf/tensor_type.zig`: `block_bytes(.q8_0) == 34`,
  `block_bytes(.q2_0) == 18`, `block_elements(.q8_0) == 32`, `block_elements(.q2_0) == 64`. Each
  new file pins its own constants against that table at comptime (asserts below), so a row read at
  one file's stride cannot disagree with the other file's price.

### 4.2 Arithmetic (the bit-exactness contract)

Per block: read the 2-byte little-endian `u16`, convert it **once** with `float.f16_to_f32`, then
per element write `@as(f32, @floatFromInt(quant)) * scale`. That is ggml's
`(float)qs[i] * d`: convert, then multiply — one multiply, no `@mulAdd`, no reassociation, no
extra rounding step, no float table of code values. `quant` is `i8` in both formats: `@bitCast` of
the byte for Q8_0, `@intCast(code) - code_bias` for Q2_0.

### 4.3 `src/quant/q8_0.zig` — constants and function

```zig
/// Elements in one Q8_0 block. Units: elements. `QK8_0` of `ggml-common.h`.
const block_elements: u32 = 32;
/// Bytes in one Q8_0 block. Units: bytes. `sizeof(block_q8_0)` of `ggml-common.h`.
const block_bytes: u32 = 34;
/// Bytes of the stored f16 scale at the front of a block. Units: bytes.
const scale_bytes: u32 = 2;

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q8_0));
    assert(block_bytes == tensor_type_module.block_bytes(.q8_0));
    // The scale and one signed byte per element are the whole block, so the byte the quant
    // loop stops at is the byte the next block starts at.
    assert(block_bytes == scale_bytes + block_elements);
}

pub fn dequantize_q8_0(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes); // the caller's price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_scale: u16 = std.mem.readInt(u16, blocks[base..][0..scale_bytes], .little);
        const scale: f32 = float.f16_to_f32(stored_scale);
        for (0..block_elements) |element_index| {
            const quant: i8 = @bitCast(blocks[base + scale_bytes + element_index]);
            out[block_index * block_elements + element_index] =
                @as(f32, @floatFromInt(quant)) * scale;
        }
    }
}
```

Assert inventory (all three can fire): the two argument preconditions are false for a row whose
element count is not a multiple of 32 or whose byte count is not 34 per block — both reachable by
a hand-built call, and `dequantize.zig`'s size tests make sure the dispatch never reaches them;
the third comptime assert is false if either table's Q8_0 width is edited away from the ggml
struct. `block_count`, `base` and `element_index` are inferred `usize` from the range loops —
**do not annotate them `usize`** (see §8, `usize_count` is a `no_increase` gate at 0).

### 4.4 `src/quant/q2_0.zig` — constants and function

```zig
/// Elements in one Q2_0 block. Units: elements. `QK2_0` of `ggml-common.h`.
const block_elements: u32 = 64;
/// Bytes in one Q2_0 block. Units: bytes. `sizeof(block_q2_0)` of `ggml-common.h`.
const block_bytes: u32 = 18;
/// Bytes of the stored f16 scale at the front of a block. Units: bytes.
const scale_bytes: u32 = 2;
/// Elements packed into one byte of quants. Units: elements per byte.
const elements_per_byte: u32 = 4;
/// Bits one element's code sits above the one before it in the same byte. Units: bits.
const bits_per_element: u32 = 2;
/// The code `00` stands for this value: the four codes mean -1, 0, +1 and +2, so a code is
/// read as an integer and this comes off it before any float appears. Units: none.
const code_bias: i8 = 1;

comptime {
    assert(block_elements == tensor_type_module.block_elements(.q2_0));
    assert(block_bytes == tensor_type_module.block_bytes(.q2_0));
    // Two bits per element, so a block's quants are a whole number of bytes, and with the
    // scale they are the whole block: the byte the extraction stops at is the next block's.
    assert(block_bytes == scale_bytes + @divExact(block_elements, elements_per_byte));
    // Four codes fill a byte with no bit left over, which is what keeps the shift of a byte's
    // last element inside the byte instead of past its top.
    assert(elements_per_byte * bits_per_element == 8);
}

pub fn dequantize_q2_0(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * block_bytes); // the caller's price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * block_bytes;
        const stored_scale: u16 = std.mem.readInt(u16, blocks[base..][0..scale_bytes], .little);
        const scale: f32 = float.f16_to_f32(stored_scale);
        for (0..@divExact(block_elements, elements_per_byte)) |byte_index| {
            const codes: u8 = blocks[base + scale_bytes + byte_index];
            for (0..elements_per_byte) |sub_index| {
                const bit_shift: u3 = @intCast(sub_index * bits_per_element);
                const code: u2 = @truncate(codes >> bit_shift);
                const signed_code: i8 = @intCast(code);
                const quant: i8 = signed_code - code_bias;
                const element_index = sub_index + byte_index * elements_per_byte;
                out[block_index * block_elements + element_index] =
                    @as(f32, @floatFromInt(quant)) * scale;
            }
        }
    }
}
```

Why each cast is there: `bit_shift` must be `u3` (a `u8` shift of a `u8` is fine in Zig, but `u3`
makes shifting past the top of the byte impossible to write); `@truncate(codes >> bit_shift)`
gives the code as `u2`, so a port that shifted the wrong way is visibly wrong; `code` cannot be
`@intCast` straight to `i8` from `u2` without the named intermediate that the `@intCast` needs,
and the bias subtraction is integer, matching ggml's `(int8_t)(qs[i] - 4) - 2`-style biasing of
the narrow formats reduced here to `- 1`. Every constant above is read by the function, so none is
inert.

### 4.5 `src/quant/float.zig`

One line, 68: `-fn f16_to_f32(stored: u16) f32 {` → `+pub fn f16_to_f32(stored: u16) f32 {`.
Signature unchanged otherwise; it is `pub` so both new files call the *same* conversion, and the
existing `f16_to_f32` tests in that file stay as they are.

### 4.6 `src/quant/dequantize.zig`

- After `const float = @import("float.zig");` add, in the same alphabetical-ish block:
  `const q2_0 = @import("q2_0.zig");` and `const q8_0 = @import("q8_0.zig");`.
- In `dequantize`'s switch, after `.bf16 =>`, add `.q8_0 => q8_0.dequantize_q8_0(blocks, out),`
  and `.q2_0 => q2_0.dequantize_q2_0(blocks, out),` **above** `else => return
  error.UnsupportedTensorType,`. The size check stays above the switch, untouched — nothing in
  this task moves a guard.
- Delete the two `cases` entries `.{ .kind = .q8_0, .elements = 32, .bytes = 34 },` and
  `.{ .kind = .q2_0, .elements = 64, .bytes = 18 },`; the table's comptime assert becomes
  `assert(cases.len == 8); // every format of the table with no arm in the switch above`.
- In the test `"blocks one byte short, or one byte long, are refused for every supported format"`,
  widen `var values: [8]f32` to `var values: [64]f32 = undefined;` with the comment
  `// wide enough for one block of the widest block format` (Q2_0's block is 64 elements), and add
  the four size cases listed in §7 item 8.
- In `"an empty row dequantizes to nothing, supported or not"`, the list becomes
  `inline for ([_]TensorType{ .f32, .f16, .bf16, .q8_0, .q2_0 }) |tensor_type| {` — zero elements
  prices zero bytes for every format, so the new arms must no-op rather than panic.
- Add the new dispatch test (§7 test 4). The `comptime` block at the end of the file gains nothing:
  the two new files' comptime blocks already pin their own widths, and the anchor question does not
  arise — both new functions are called by the switch and by their own tests, so Zig compiles them
  without an `_ = &fn;` anchor.

### 4.7 `tests/golden/dequantize_test.zig`

- `@embedFile("quant/q8_0.bin")` and `@embedFile("quant/q2_0.bin")` next to the three existing
  embeds.
- In the existing `comptime` block, pin the two file lengths (they are the real files' byte counts,
  read with `stat -c %s` / `wc -c`, and each is `16 + block bytes + 4 × elements` per sample):
  `assert(samples_q8_0.len == 41_504); // 16 + 4352 + 16384, then 16 + 4352 + 16384`
  `assert(samples_q2_0.len == 35_104); // 16 + 1152 + 16384, then 16 + 1152 + 16384`
  4352 = 128 Q8_0 blocks × 34 and 1152 = 64 Q2_0 blocks × 18, for a 4096-element sample.
- Add to the `golden` table:
  `.{ .bytes = samples_q8_0, .kind = .q8_0, .samples = 2, .elements = 8_192 },`
  `.{ .bytes = samples_q2_0, .kind = .q2_0, .samples = 2, .elements = 8_192 },`
  and change `assert(golden.len == 3);` to `assert(golden.len == 5);`. The table's other comptime
  checks (`file.bytes.len <= file_bytes_max`, values longer than the file) need no edit and still
  hold: 41 504 and 35 104 are both ≤ `file_bytes_max == 65_568`, and 8 192 × 4 = 32 768 > each.
- Retitle the walk's test to
  `test "every sample of the five walked formats dequantizes to the values ggml wrote, bit for bit"`
  and re-wrap the module's first paragraph to name the five files. Keep every line ≤ 98 columns by
  hand (`zig fmt` does not wrap comments).

## 5. Template

- `src/quant/float.zig:dequantize_f16` — the row-function shape to copy: the two argument asserts,
  the loop over blocks with `base = block_index * block_bytes`, `std.mem.readInt(u16,
  blocks[base..][0..scale_bytes], .little)`, then the conversion. `src/quant/q8_0.zig` and
  `src/quant/q2_0.zig` are the same shape with the scale read once per block instead of once per
  element.
- `src/quant/float.zig:dequantize_f16`'s tests (`"the F16 conversion of ..."` and the pattern
  tables) — the test shape: a hand-built `[_]u8` block, a `made` array of `u32` bit patterns, and
  `expectEqual` on `@bitCast(value)` rather than numeric equality.
- `tests/golden/dequantize_test.zig:golden` — the golden-table entry shape; both new entries copy an
  existing line and change three fields.
- `src/quant/dequantize.zig`'s existing size test — copy its `const x_short = ...;
  try std.testing.expectError(error.SizeMismatch, x_short);` shape for the new formats.

Both files in §4.4/§4.3 are complete code, so the sketch requirement is met by pasting them.

## 6. Steps

1. `cp` nothing from `$TMPDIR` — retype the code below/above into the worktree. First make
   `f16_to_f32` `pub` in `src/quant/float.zig` (one word, line 68).
2. Create `src/quant/q8_0.zig` with §4.3's constants, comptime asserts, function, and the module doc
   comment naming `dequantize_row_q8_0` at `ggml/src/ggml-quants.c:553` and `block_q8_0` at
   `ggml/src/ggml-common.h:252` (cite both, per AGENTS.md).
3. Create `src/quant/q2_0.zig` with §4.4's constants, comptime asserts, function, and a module doc
   comment naming `dequantize_row_q2_0` at `ggml/src/ggml-quants.c:439` and `block_q2_0` at
   `ggml/src/ggml-common.h:188`.
4. Add the two imports and the two switch arms to `src/quant/dequantize.zig`; delete the two
   `cases` rows and set `assert(cases.len == 8);`.
5. Add the two `@import` lines to `src/main.zig`'s test block (the one at line 543 that holds
   `quant/dequantize.zig` and `quant/float.zig`).
6. Add the golden wiring of §4.7. Run
   `wc -c tests/golden/quant/q8_0.bin tests/golden/quant/q2_0.bin` — it must print exactly
   `41504 tests/golden/quant/q8_0.bin` and `35104 tests/golden/quant/q2_0.bin`; if it does not,
   stop: the comptime asserts of §4.7 will not compile.
7. `zig fmt src tests build.zig`, then `zig build test`. Expect
   `Build Summary: 7/7 steps succeeded; 146/146 tests passed` (the scratch tree's number; the count
   that matters is the fitness `tests` metric of step 8).
8. `fitness/run.sh . "$TMPDIR/fit-t031"` — expect `### Fitness: all gates pass` and the §8 metrics.
9. `grep -n "T-" src/quant/q8_0.zig src/quant/q2_0.zig` must print nothing, and
   `python3 - <<'PY'` … no line of any `src/**/*.zig` or `tests/**/*.zig` file longer than 98
   columns (the analyzer's `line_length_max` must stay 98).
10. Do **not** run a mutation pass. The §7 cases are what the evaluator's mutants are pinned by.

## 7. Tests

Golden (existing walk, now five entries):

1. `test "every sample of the five walked formats dequantizes to the values ggml wrote, bit for
   bit"` — unchanged mechanism, two new entries. Asserts, per file: the sample count found by the
   walk equals the table's (2 each) and the compared element count equals it (8 192 each), then
   every value by `@bitCast` against the sample's own f32. For Q8_0 that is 8 192 values reached at
   a 34-byte stride, for Q2_0 8 192 at an 18-byte stride; a wrong stride, a wrong scale offset, a
   big-endian scale read, a missing code bias, or a high-bits-first byte all land on a different
   pattern. Its `comptime` block additionally pins the two file lengths (41 504, 35 104), which is
   the independent fixture-shape check the walk rests on.

Unit, inside `src/quant/q8_0.zig`:

2. `test "a Q8_0 quant is a signed byte, from -128 to 127"` — one block, scale `0x3C00` = 1.0,
   quants `0x80, 0x7F, 0xFF, 0x01, 0x00, 0x80, 0x7F` at bytes 2..8; expects elements 0..6 to be
   `0xC300_0000` (-128), `0x42FE_0000` (127), `0xBF80_0000` (-1), `0x3F80_0000` (1),
   `0x0000_0000` (0), `0xC300_0000`, `0x42FE_0000`, and then asserts `values[7..]` are all
   `0x0000_0000` (the block's remaining 25 quants are zero bytes: **every element of `out` is
   written**, negative space for a loop that stops early), plus `signbit(values[0])` true and
   `signbit(values[1])` false. An unsigned byte read turns element 0 into +128; a quant array
   starting one byte early reads the scale's high byte `0x3C` as 60.
3. `test "the Q8_0 scale is the f16 at the block's front, converted before it multiplies"` — scale
   stored `0x66, 0x2E` (`0x2E66` = f16 0.0999755859375), quants `0x80, 0x7F, 0x01, 0xFF`; expects
   `0xC14C_C000` (-128), `0x414B_2680` (127), `0x3DCC_C000` (+1), `0xBDCC_C000` (-1), then
   `expectEqual(@as(u32, 0x8000_0000), plus_one ^ minus_one)`: the two products differ **only** in
   the sign bit, which is what a per-block scale with an exact f16 conversion gives. A scale read
   as an f32 word, as big-endian `0x662E`, or without the f16 conversion (2.3e-44) all miss these
   four patterns.
4. `test "every block of a Q8_0 row uses its own scale and its own 34 bytes"` — 102 bytes, 96
   elements, three blocks with scales 1.0 (`0x3C00` at bytes 0..1), 2.0 (`0x4000` at 34..35) and
   0.5 (`0x3800` at 68..69); two non-zero quants each. Asserts elements `0,1,32,33,64,65` are
   `0x3F80_0000` (1), `0x4000_0000` (2), `0x437E_0000` (254), `0xC380_0000` (-256),
   `0x427E_0000` (63.5), `0x3F00_0000` (0.5), then asserts every element whose index mod 32 is ≥ 2
   is `0x0000_0000` (all 96 written). A 32-byte stride, a kept-first-scale loop, or values written
   one element early each lands on one of the six.

Unit, inside `src/quant/q2_0.zig`:

5. `test "the four 2-bit codes mean -1, 0, +1 and +2 in each of a byte's four positions"` — scale
   1.0; `blocks[2] = 0xE4` (`11100100`: codes `00, 01, 10, 11` low-to-high) and `blocks[3] = 0x1B`
   (`00011011`: `11, 10, 01, 00`). Expects elements 0..7 = `0xBF80_0000` (-1), `0x0000_0000` (0),
   `0x3F80_0000` (+1), `0x4000_0000` (+2), `0x4000_0000`, `0x3F80_0000`, `0x0000_0000`,
   `0xBF80_0000`. That pair puts each of the four codes in each of the four bit positions exactly
   once, which is the task's acceptance wording. Then asserts `values[8..]` are all
   `0xBF80_0000`: the block's other 14 quant bytes are zero bits, and code `00` is **-1**, not 0 —
   the negative space an unbiased port writes as zero. Reading a byte from its top bits down fails
   on one of the eight.
6. `test "a Q2_0 scale is the f16 at the block's front, and every code multiplies by it"` — scale
   `0x2E66`, `blocks[2] = 0xE4`; expects `0xBDCC_C000` (-1), `0x0000_0000` (0), `0x3DCC_C000` (+1),
   `0x3E4C_C000` (+2). Then `expectEqual(plus_one + 0x0080_0000, plus_two)`: +2 of a block is the
   same mantissa one exponent up, so the scale came in through its own word and not through the
   code's bits; and `!signbit(values[1])`: code `01`'s zero is **positive** zero.
7. `test "every block of a Q2_0 row uses its own scale and its own 18 bytes"` — 36 bytes, 128
   elements. Block 0: scale 1.0, 16 zero quant bytes. Block 1 at byte 18: scale 2.0 (`0x4000` at
   19..20), `blocks[20] = 0x03` (code `11` in the low position) and `blocks[35] = 0xC0` (code `11`
   in the high position, the block's last quant byte). Asserts elements `0, 63, 64, 65, 127` are
   `0xBF80_0000` (-1), `0xBF80_0000` (-1), `0x4080_0000` (+4), `0xC000_0000` (-2),
   `0x4080_0000` (+4); then all of `values[1..64]` are `0xBF80_0000` and all of `values[66..127]`
   are `0xC000_0000`. Elements 63 and 127 are the first and last of the row: a 16- or 20-byte
   stride, or one scale kept for both blocks, breaks these.

Unit, inside `src/quant/dequantize.zig` (extending the existing tests):

8. In `"blocks one byte short, or one byte long, are refused for every supported format"`, four new
   cases: `dequantize(.q8_0, blocks[0..33], values[0..32])` and `blocks[0..35]` →
   `error.SizeMismatch`; `dequantize(.q2_0, blocks[0..17], values[0..64])` and `blocks[0..19]` →
   `error.SizeMismatch`. One byte on each side of equality, and now that both formats have a switch
   arm, these are what pin **order**: the size answer must come before the dispatch, because a
   dispatch into the row function with a wrong byte count trips that function's assert (a panic, not
   this error).
9. In `"a format with no dequantizer yet is refused at its exact row size"`, the table loses both
   rows and `cases.len == 8`; the test still refuses all eight at their exact row size, which is
   what makes the shrink meaningful — a format with an arm cannot be refused as unsupported.
10. In `"an empty row dequantizes to nothing, supported or not"`, `.q8_0` and `.q2_0` join the
    `inline for`: zero elements and zero bytes must no-op through the new arms (degenerate bound of
    both row loops), and the untouched `.q4_k` case still answers
    `error.UnsupportedTensorType` — so an empty row of a *supported* format is not refused.
11. New `test "the dispatch runs the block formats' own dequantizers"` — one 34-byte Q8_0 block
    (scale `0x3C00`, `0x80` then `0x7F`) through `dequantize(.q8_0, ...)`: expects `0xC300_0000`
    and `0x42FE_0000`; and one 18-byte Q2_0 block (scale `0x3C00`, `blocks[2] = 0xE4`) through
    `dequantize(.q2_0, ...)`: element 0 `0xBF80_0000` (code `00` is -1), element 3
    `0x4000_0000` (code `11` is +2), element 4 `0xBF80_0000` (the next byte is zero bits, so code
    `00` again — not `0x4000_0000`, which is the wrong answer this case exists to reject). This
    test is what proves the two arms reach the two row functions rather than each other: a Q2_0
    block handed to the Q8_0 function asserts on its byte count (18 ≠ 34), and vice versa.

Mutation-relevant negatives the above already cover (named here so the implementer does not
"improve" them away): signed vs unsigned Q8_0 byte (test 2), scale offset by one byte (tests 2, 5),
little- vs big-endian scale (tests 3, 6), skipping the f16 conversion (tests 3, 6), code bias
missing (test 5), low-bits-first vs high-bits-first extraction (test 5), block stride 34 and 18
(tests 4, 7), one scale for a whole row instead of per block (tests 4, 7), unwritten tail of `out`
(tests 2, 4, 5, 7), and the size check's position relative to the switch (test 8).

## 8. Fitness risks

- **`assertion-density` (≥ 2).** Base is 2.2526315789473683; the new code adds 5 asserts and 4
  `expectEqual`-heavy tests, measured at **2.247422680412371** — still above the threshold, slightly
  below baseline because the two new functions are assert-light row loops. Do not add restatement
  asserts to push it up; the gate is a threshold, not a trend.
- **`no-vacuous-asserts` (gate, any new one fails).** The comptime asserts in both files compare a
  constant against **another module's table** (`tensor_type_module.block_bytes(.q8_0)`), never
  against its own literal. `assert(block_bytes == scale_bytes + block_elements)` is a cross-source
  layout claim (it fires if either constant is edited alone and it is read by the code — it is the
  stride claim the loop depends on). Do not add things like `assert(block_elements == 32)` or
  `assert(code_bias == 1)`; both would be constant-vs-own-value and the gate would fail the round.
  Measured: `vacuous_asserts 0`.
- **`explicit-int-sizes` (`usize_count`, `no_increase`, baseline 0).** Every loop index in this plan
  must be **inferred** (`const block_count = ...`, `const base = ...`) or an explicitly smaller type
  (`u3`, `u2`, `i8`, `u16`, `u32` constants). Writing `const base: usize = ...` adds a `usize` and
  trips the gate. Also do not write `[_]usize{...}` for the `at` index tables in tests 4 and 7 —
  they are `[_]u8`. Measured: `usize_count 0`.
- **`line-length` (`line_length_max`, threshold 100, baseline 98).** `zig fmt` will not wrap a long
  comment. The two new files' longest lines are 98. If a rewrap is needed, retype the paragraph; an
  automated wrapper corrupted comment text in the scratch copy and must not be used again.
  Measured: 98.
- **`function-length` (≤ 70, baseline 40).** Both new functions are ~20 and ~25 lines; the tree's
  maximum stays 40. Measured: 40.
- **`tests-never-shrink` (baseline 148).** This plan takes it to **155**: seven new `test`
  declarations — three in `src/quant/q8_0.zig`, three in `src/quant/q2_0.zig`, one new dispatch test
  in `src/quant/dequantize.zig`. The golden file gains no declaration (its two new entries join the
  one existing walk test) and loses none. Do not delete or merge any existing test.
- **`no-history-comments` (0).** No comment may name T-030, T-031, "the task", "acceptance",
  "the evaluator", a rename, or "previously". The two new files cite ggml files and functions only.
  Measured: 0.
- **`bounded-loops`, `no-recursion`, `handled-errors`, `zero-dependencies`, `allocation-sites`,
  `todo-markers`** are untouched by design: fixed ranges over `block_count` / `block_elements` /
  `elements_per_byte`, no `try` in either row function (they are `void`, no error set, like
  `float.zig`'s), no allocation, no dependency. Measured: all 0 / unchanged.
- **`real-model-inspect`** still runs `app inspect` on the real shards; those tensors are IQ3_S/Q4_K
  etc., and the dispatch's `else` arm is unchanged, so the report path cannot change. Do not add a
  CLI change to reach these formats.

```fitness-prediction
{"loc": 7454, "fn_lines_max": 40, "line_length_max": 98, "assert_density": 2.247422680412371, "tests": 155, "usize_count": 0, "vacuous_asserts": 0, "history_refs": 0, "todo_count": 0, "allocation_sites": 2, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "parse_errors": 0}
```

All twelve numbers are measured output of `fitness/run.sh . "$TMPDIR/t031/f4"` over the whole
scratch tree that holds this plan's code (base for comparison: `loc 7073`, `tests 148`,
`assert_density 2.2526315789473683`). Not run: the mutation pass (the evaluator's job; the scratch
copy's `mutation_score` was left at the recorded `0.8` from the previous task).

## 9. Out of scope

- Do **not** touch `tests/golden/quant/*.bin`, `tests/golden/framing_test.zig`, or
  `tests/golden/gen/dequant.c`. The two `.bin` files exist and are already framed by an existing
  test; regenerating them changes goldens that are not this task's.
- Do not add any other format to `dequantize` (IQ2_K, Q3_K, …): the switch keeps its single `else`
  arm, and the unsupported-case table goes from 10 rows to exactly 8.
- Do not change `src/gguf/tensor_type.zig`, `src/quant.zig`, `src/main.zig`'s command code,
  `src/quant/float.zig` beyond the one `pub`, `build.zig`, `build.zig.zon`, `bench/`, or
  `fitness/`.
- Do not add quantization (`quantize_row_*`), a `row_bytes` change, an f16 conversion of your own,
  a code-lookup table for Q2_0, SIMD, or an `@mulAdd`.
- Do not make the row functions return errors or allocate; they are `void` and borrow `blocks`.
- Do not run a mutation sweep, and do not write any report file besides `round-N/implementer.md`.
- Do not add tests beyond §7. In particular no test that reads the real 83.6 GB model, and no new
  test file.
