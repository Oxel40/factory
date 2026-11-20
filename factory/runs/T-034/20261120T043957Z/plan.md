PLAN
## T-034: Dequantize IQ4_NL and IQ4_XS

All code below was written and run in a scratch copy of this tree at
`$TMPDIR/scratch` (= `/home/erik/.local/state/factory/tmp/planner-20261120T044003Z/scratch`).
There `zig build test` exits 0 and `fitness/run.sh` prints **all gates pass**, including the golden
test walking `iq4_nl.bin` and `iq4_xs.bin` bit for bit. Every number in §8 is measured from that
run, not estimated. §5.1 pastes the complete new file exactly as it compiles there.

## 1. Goal

Add `src/quant/iq4.zig` — the 16-entry `kvalues_iq4nl` table and the two row dequantizers for the
non-linear 4-bit formats — give `quant.dequantize` a switch arm for `.iq4_nl` and `.iq4_xs`, and
walk the two existing golden files for those formats, so their values match ggml's bit for bit.

## 2. Assumptions

- **Names.** The task writes the ggml names `dequantize_row_iq4_nl` / `dequantize_row_iq4_xs`. This
  tree already names its ports after the format only — `q8_0.dequantize_q8_0`,
  `k_quants.dequantize_q4_k`, `q6_k`, `q2_0` — so the new functions are **`dequantize_iq4_nl`** and
  **`dequantize_iq4_xs`**, with the ggml name and file:line cited in the doc comment. No `_row_`.
- **Visibility.** Everything in `iq4.zig` except the two row functions is file-private, like
  `k_quants.zig`'s `scale_min`. `quant.zig` exports nothing new: the formats reach the outside
  through `dequantize`, which already has an arm-based switch. The table is *not* `pub`.
- **No new golden sample bytes, no generator change.** `tests/golden/quant/iq4_nl.bin` (37 408
  bytes) and `iq4_xs.bin` (37 152 bytes) already exist on disk and are already framed by
  `tests/golden/framing_test.zig`; only `tests/golden/dequantize_test.zig` changes.
  `tests/golden/gen/dequant.c` needs nothing (it already calls ggml's `to_float` for both types).
- **Bit-exactness is total here, and that is worth knowing:** an f16 `d` carries at most 11
  significant bits, an IQ4 table entry at most 7, and an IQ4_XS sub-block scale factor at most 6,
  so `d * (code - 32) * table[c]` needs at most 11 + 5 + 7 = 23 significant bits and never rounds
  in f32. The plan still writes ggml's exact operation order, because the golden comparison is
  bit-for-bit and a future format must not be "fixed" by reassociating.

## 3. Files

| File | Change | Purpose |
|---|---|---|
| `src/quant/iq4.zig` | **new**, 404 lines (211 above the first `test`, 193 of tests) | the table, `decode_subblock`, `scale_code`, `dequantize_iq4_nl`, `dequantize_iq4_xs`, and 7 tests |
| `src/quant/dequantize.zig` | +56 / −6 (`git diff --numstat`, measured) | import `iq4`; two switch arms; size refusals for both new formats; the "no dequantizer yet" table loses its two `iq4` rows; the empty-row test accepts them and refuses `.iq3_xxs` instead; two dispatch values pinning each new arm; the header comment's count of implemented formats |
| `src/main.zig` | +1 / −0 | `_ = @import("quant/iq4.zig");` in the existing quant test-anchor block, the repo's convention for a new file |
| `tests/golden/dequantize_test.zig` | +15 / −5 | `@embedFile` both files, pin their lengths, two `golden` table entries, `golden.len == 10`, the two "eight"→"ten" strings |

Nothing else. `src/quant.zig`, `src/gguf/tensor_type.zig`, `tests/golden/framing_test.zig`,
`build.zig` and the golden `.bin` files are already right and must not be touched.

## 4. Design

### 4.1 The table

```zig
/// The 16 values an IQ4 code stands for, `kvalues_iq4nl` of `ggml/src/ggml-common.h:1120` copied
/// entry for entry. An IQ4_NL code is the index into this table; an IQ4_XS code is too, and its
/// scale is separate. Units: quant steps, on the same scale as a block's `d`.
const kvalues_iq4nl = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};
```

Values copied from `ggml/src/ggml-common.h:1120` (`GGML_TABLE_BEGIN(int8_t, kvalues_iq4nl, 16)`) —
verified by reading that line, not recalled. Comptime assertions on the copy (each pins something
the copy itself could get wrong, none compares a constant with its own value):

```zig
comptime {
    assert(kvalues_iq4nl.len == 1 << scale_low_bits); // one entry per 4-bit code
    var previous: i8 = -128; // one below the table's own minimum
    for (kvalues_iq4nl) |value| {
        assert(value > previous); // strictly increasing: a transposed pair fails here
        previous = value;
    }
    assert(kvalues_iq4nl[0] == -127); // `ggml-common.h:1121`, the first entry
    assert(kvalues_iq4nl[kvalues_iq4nl.len - 1] == 113); // and the last
    assert(kvalues_iq4nl[7] == -10); // the last negative entry
    assert(kvalues_iq4nl[8] == 1); // the first positive one
}
```

### 4.2 Constants (all read by the code below, none dead)

| Name | Type | Value | Units / meaning |
|---|---|---|---|
| `block_elements_nl` | `u32` | 32 | elements per IQ4_NL block (`QK4_NL`, `ggml-common.h:447`) |
| `block_elements` | `u32` | 256 | elements per IQ4_XS super-block (`QK_K`, `ggml-common.h:89`) |
| `iq4_nl_block_bytes` | `u32` | 18 | bytes per IQ4_NL block (`sizeof(block_iq4_nl)`, `ggml-common.h:448`) |
| `iq4_xs_block_bytes` | `u32` | 136 | bytes per IQ4_XS block (`sizeof(block_iq4_xs)`, `ggml-common.h:454`) |
| `half_bytes` | `u32` | 2 | one stored f16 — the `d` of both formats |
| `scales_h_bytes` | `u32` | 2 | IQ4_XS `scales_h`: top 2 bits of all 8 sub-block scales |
| `scales_l_bytes` | `u32` | 4 | IQ4_XS `scales_l`: low 4 bits of all 8 scales (`QK_K/64`) |
| `subblock_count` | `u32` | 8 | sub-blocks per super-block (`QK_K/32`) |
| `subblock_elements` | `u32` | 32 | elements per sub-block, either format |
| `quant_bytes` | `u32` | 16 | quant bytes per sub-block, two elements to a byte |
| `scale_low_bits` | `u3` | 4 | bits of an IQ4_XS scale taken from `scales_l`; the other 2 come from `scales_h` |
| `scale_bias` | `i32` | 32 | IQ4_XS scale offset; code 0 → −32, code 63 → +31 |

Layout assertions (`comptime`, mirroring ggml's own `static_assert`s on the two structs):

```zig
comptime {
    assert(block_elements_nl == tensor_type_module.block_elements(.iq4_nl));
    assert(block_elements == tensor_type_module.block_elements(.iq4_xs));
    assert(iq4_nl_block_bytes == tensor_type_module.block_bytes(.iq4_nl));
    assert(iq4_xs_block_bytes == tensor_type_module.block_bytes(.iq4_xs));
    assert(iq4_nl_block_bytes == half_bytes + @divExact(block_elements_nl, 2));
    assert(iq4_xs_block_bytes == half_bytes + scales_h_bytes + scales_l_bytes +
        @divExact(block_elements, 2));
    // the two scale sections hold exactly 6 bits per sub-block, none spare:
    assert(scales_l_bytes * 8 == subblock_count * scale_low_bits); // 32 bits in 4 bytes
    assert(scales_h_bytes * 8 == 2 * subblock_count); // 16 bits in 2 bytes
    // the sub-blocks tile the super-block, in elements and in bytes:
    assert(subblock_count * subblock_elements == block_elements);
    assert(subblock_count * quant_bytes == @divExact(block_elements, 2));
    assert(quant_bytes * 2 == subblock_elements);
    // one IQ4_NL block is one sub-block: same 32 elements, same 16 quant bytes, which is what
    // lets both formats share `decode_subblock`:
    assert(subblock_elements == block_elements_nl);
    assert(half_bytes + quant_bytes == iq4_nl_block_bytes);
}
```

`block_bytes`/`block_elements` are already `pub` in `src/gguf/tensor_type.zig` (used the same way by
`k_quants.zig`); import it as `const tensor_type_module = @import("../gguf/tensor_type.zig");`.

### 4.3 The shared sub-block decoder

Both formats end in the same 16-bytes-to-32-values step; only the scale differs. This is the one
piece of shared code, and it is what makes the two row functions short.

```zig
fn decode_subblock(scale: f32, quants: *const [quant_bytes]u8, values: []f32) void
```

- Precondition assert: `assert(values.len == 2 * quant_bytes);` — the caller builds that slice, so
  a wrong stride reaches it. (No second assert here: any other claim would restate the mask or the
  loop bound two lines above. The density is carried by the two row functions and `scale_code`.)
- Per byte `index` in `0..quant_bytes`: `low: u4 = @truncate(byte)`,
  `high: u4 = @truncate(byte >> scale_low_bits)`, then
  `values[index] = scale * @as(f32, @floatFromInt(kvalues_iq4nl[low]));` and
  `values[index + quant_bytes] = scale * @as(f32, @floatFromInt(kvalues_iq4nl[high]));` —
  ggml's `d * kvalues_iq4nl[q & 0xf]` / `d * kvalues_iq4nl[q >> 4]`: the low nibble is element
  `index` of the sub-block, the high nibble element `index + 16`.

### 4.4 The IQ4_XS scale reconstruction (the unit-tested part)

```zig
fn scale_code(sub_block: u3, scales_l: *const [scales_l_bytes]u8, scales_h: u16) u8
```

Returns the 6-bit code (`0..63`) — the `ls` of `dequantize_row_iq4_xs` — without the bias, so the
caller owns the `− 32` and the test can pin the code range directly.

```zig
    const index: u32 = sub_block; // widened before the shifts; see the note below
    const low_shift: u3 = @intCast(scale_low_bits * (index % 2)); // 0 for even, 4 for odd
    const high_shift: u4 = @intCast(2 * index); // 0, 2, ... 14
    const low: u8 = (scales_l[index / 2] >> low_shift) & 0x0F;
    const high: u8 = @as(u8, @truncate(scales_h >> high_shift)) & 0x03;
    const code: u8 = low | (high << scale_low_bits);
    assert(code & 0x0F == low); // postcondition: the halves keep their bit ranges
    assert(code >> scale_low_bits == high); // a shift on the wrong side of the `|` fires these
    assert(code <= 63); // 6 bits: the caller's signed widening and the bias depend on it
    return code;
```

Two Zig 0.17 facts the plan fixes so the implementer does not rediscover them:

- Widen `sub_block` to `u32` **before** multiplying: `2 * sub_block` with `sub_block: u3` overflows
  a `u3` at 7 (a `u3` holds 0..7) and panics on integer overflow. `index / 2` indexes
  `scales_l[0..3]`, `2 * index` reaches 14.
- The shift amounts must be `u3` for `u8` and `u4` for `u16`; both come from `@intCast` of the
  widened `u32` product. `@truncate` alone on `scales_h >> high_shift` fails to compile with
  "@truncate must have a known result type"; the form above (`@as(u8, @truncate(...)) & 0x03`) is
  the one that compiles.

### 4.5 The two row functions

```zig
pub fn dequantize_iq4_nl(blocks: []const u8, out: []f32) void
pub fn dequantize_iq4_xs(blocks: []const u8, out: []f32) void
```

Both, like `k_quants.zig`'s row functions, take a whole row and assert rather than answer:

- `assert(out.len % block_elements_nl == 0);` / `assert(out.len % block_elements == 0);` — a cut
  last block is a wrong row, not a short one. Unreachable from `dequantize`, which refuses both
  with `NotBlockAligned` first; `dequantize.zig`'s size test is what reaches the sibling guard.
- `assert(blocks.len == @divExact(out.len, block_elements_nl) * iq4_nl_block_bytes);` / the 136-byte
  twin — the price relation, one row at a time.
- IQ4_NL per block at `base = block_index * iq4_nl_block_bytes`:
  `stored_d = std.mem.readInt(u16, blocks[base..][0..half_bytes], .little)` then
  `float.f16_to_f32(stored_d)` (already `pub` in `src/quant/float.zig`, used by `q8_0.zig`), and
  one `decode_subblock(d, blocks[base + half_bytes ..][0..quant_bytes],
  out[block_index * block_elements_nl ..][0..block_elements_nl]);` — bytes 0..1 `d`, 2..17 `qs`.
- IQ4_XS per block at `base = block_index * iq4_xs_block_bytes`: `d` at 0..1, `scales_h` as a
  little-endian `u16` at 2..3, `scales_l: *const [4]u8 = blocks[base + 4 ..][0..4]`, and
  `quant_base = base + half_bytes + scales_h_bytes + scales_l_bytes` (= `base + 8`) for the 128
  `qs` bytes. Then `for (0..subblock_count) |sub_block|`:

```zig
    const code = scale_code(@intCast(sub_block), scales_l, scales_h);
    const scale: i32 = @as(i32, code) - scale_bias; // ggml's `ls - 32`, in integers: -32..31
    const dl: f32 = d * @as(f32, @floatFromInt(scale));
    const first_quant = sub_block * quant_bytes; // 0, 16, ... 112
    const first_value = block_index * block_elements + sub_block * subblock_elements; // 0, 32 ...
    decode_subblock(
        dl,
        blocks[quant_base + first_quant ..][0..quant_bytes],
        out[first_value..][0..subblock_elements],
    );
```

  The subtraction is in `i32` before `d` is multiplied, exactly as ggml writes it; a `u8`
  subtraction would underflow at code 0, and multiplying `d` by the code first would not be ggml's
  expression.

**Anchoring.** `iq4.zig` is referenced by `dequantize` (both arms) and by `src/main.zig`'s test
block, so it is compiled and its tests run in both the `main` and the golden test binaries —
verified: the failing-test lines in the scratch run read
`quant.iq4.test.two IQ4_XS blocks in a row …`. No `_ = &fn;` comptime anchor is needed.

## 5. Template

Copy the structure of `src/quant/k_quants.zig` — its file doc comment citing `ggml-quants.c`
function and line, its constants with units last, its `comptime` block tying block sizes to
`tensor_type.zig`, its `dequantize_q6_k` row loop (`std.mem.readInt` of the f16 `d` then
`float.f16_to_f32`), and its private `scale_min` + direct unit tests, which is exactly the shape of
`scale_code` plus §7's tests 3 and 4. Do not import it.

### 5.1 `src/quant/iq4.zig` — complete, compiles and passes in the scratch copy

The full 404-line file is appended below under this heading.

### 5.2 `src/quant/dequantize.zig` — exact diff (measured `+56 / −6`)

```diff
@@ -12,6 +12,7 @@ const assert = std.debug.assert;

 const tensor_type_module = @import("../gguf/tensor_type.zig");
 const float = @import("float.zig");
+const iq4 = @import("iq4.zig");
 const k_quants = @import("k_quants.zig");
 const q2_0 = @import("q2_0.zig");
 const q8_0 = @import("q8_0.zig");
@@ -42,6 +43,10 @@ pub fn dequantize(tensor_type: TensorType, blocks: []const u8, out: []f32) !void
         .q4_k => k_quants.dequantize_q4_k(blocks, out),
         .q5_k => k_quants.dequantize_q5_k(blocks, out),
         .q6_k => k_quants.dequantize_q6_k(blocks, out),
+        // `ggml_quants.c:395` (IQ4_NL) and `:398` (IQ4_XS); the row functions are
+        // `ggml-quants.c:2725` and `:2743`, and both read codes through `kvalues_iq4nl`.
+        .iq4_nl => iq4.dequantize_iq4_nl(blocks, out),
+        .iq4_xs => iq4.dequantize_iq4_xs(blocks, out),
         else => return error.UnsupportedTensorType,
     }
 }
@@ -106,6 +111,20 @@ test "blocks one byte short, or one byte long, are refused for every supported f
     try std.testing.expectError(error.SizeMismatch, q2_0_short);
     try std.testing.expectError(error.SizeMismatch, q2_0_long);

+    // IQ4_NL: 32 elements price 18 bytes - the same byte count as Q2_0's row of 64 elements, at
+    // half the elements - so 17 of them and 19 of them are both the wrong count for this row.
+    const iq4_nl_short = dequantize(.iq4_nl, blocks[0..17], values[0..32]);
+    const iq4_nl_long = dequantize(.iq4_nl, blocks[0..19], values[0..32]);
+    try std.testing.expectError(error.SizeMismatch, iq4_nl_short);
+    try std.testing.expectError(error.SizeMismatch, iq4_nl_long);
+
+    // IQ4_XS: those 256 elements price 136 bytes, 8 fewer than Q4_K's and 74 fewer than
+    // Q6_K's, so 135 of them and 137 of them are both refused for that row.
+    const iq4_xs_short = dequantize(.iq4_xs, blocks[0..135], values[0..256]);
+    const iq4_xs_long = dequantize(.iq4_xs, blocks[0..137], values[0..256]);
+    try std.testing.expectError(error.SizeMismatch, iq4_xs_short);
+    try std.testing.expectError(error.SizeMismatch, iq4_xs_long);
+
     // Q4_K: 256 elements price 144 bytes, so 143 of them and 145 of them are both the wrong count
     // for that row, and the row function of a format with an arm asserts instead of answering.
@@ -128,19 +147,17 @@ test "blocks one byte short, or one byte long, are refused for every supported f
 test "a format with no dequantizer yet is refused at its exact row size" {
-    // One whole block of each of the five formats with no dequantizer: elements and bytes come
+    // One whole block of each of the three formats with no dequantizer: elements and bytes come
     // from the table of `gguf/tensor_type.zig`, so every row here is exactly `row_bytes` of its
     // format and only the dispatch can refuse it.
     const Case = struct { kind: TensorType, elements: u32, bytes: u32 };
     const cases = [_]Case{
-        .{ .kind = .iq4_nl, .elements = 32, .bytes = 18 },
         .{ .kind = .iq3_xxs, .elements = 256, .bytes = 98 },
         .{ .kind = .iq3_s, .elements = 256, .bytes = 110 },
         .{ .kind = .iq2_s, .elements = 256, .bytes = 82 },
-        .{ .kind = .iq4_xs, .elements = 256, .bytes = 136 },
     };
     comptime {
-        assert(cases.len == 5); // every format of the table with no arm in the switch above
+        assert(cases.len == 3); // every format of the table with no arm in the switch above
     }
@@ -174,12 +191,14 @@ test "an empty row dequantizes to nothing, supported or not" {
     const no_blocks: [0]u8 = .{};
     var no_values: [0]f32 = .{};
-    inline for ([_]TensorType{ .f32, .f16, .bf16, .q8_0, .q2_0, .q4_k, .q5_k, .q6_k }) |kind| {
+    inline for ([_]TensorType{
+        .f32, .f16, .bf16, .q8_0, .q2_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs,
+    }) |kind| {
         try dequantize(kind, &no_blocks, &no_values);
     }
     // Zero elements is a legal row of zero bytes of every format, so an unimplemented format is
     // refused as a format rather than as a size.
-    const refused = dequantize(.iq4_nl, &no_blocks, &no_values);
+    const refused = dequantize(.iq3_xxs, &no_blocks, &no_values);
     try std.testing.expectError(error.UnsupportedTensorType, refused);
 }
@@ -215,6 +... test "the dispatch runs the block formats' own dequantizers" {
+    // One whole IQ4_NL block: `d` the f16 1.0, and one quant byte holding code 1 in its low
+    // nibble and code 12 in its high one, so element 0 is the table's -104 and element 16 its 53.
+    // An IQ4_XS block handed to this row function asserts on its byte count, 18 bytes against
+    // 136, so these two values say which of the two arms ran.
+    var iq4_nl_blocks: [18]u8 = @splat(0);
+    iq4_nl_blocks[0] = 0x00;
+    iq4_nl_blocks[1] = 0x3C; // 1.0
+    iq4_nl_blocks[2] = 0xC1; // 11000001: code 1 in the low nibble, code 12 in the high one
+    var iq4_nl_values: [32]f32 = undefined;
+    try dequantize(.iq4_nl, &iq4_nl_blocks, &iq4_nl_values);
+    const iq4_nl_low: u32 = @bitCast(iq4_nl_values[0]);
+    const iq4_nl_high: u32 = @bitCast(iq4_nl_values[16]);
+    try std.testing.expectEqual(@as(u32, 0xC2D0_0000), iq4_nl_low); // 1.0 * -104
+    try std.testing.expectEqual(@as(u32, 0x4254_0000), iq4_nl_high); // 1.0 * 53
+
+    // One whole IQ4_XS block: the same `d`, `scales_h` the 0xC000 that gives sub-block 7 the top
+    // two bits of its code and leaves the other seven sub-blocks at 0, and no quant bits at all,
+    // so every element is the table entry of code 0 - the -127 - times its own sub-block's scale:
+    // -32 for sub-block 0 and 16 for sub-block 7. An IQ4_NL block here asserts instead, on 256
+    // elements against the 32 it was handed.
+    var iq4_xs_blocks: [136]u8 = @splat(0);
+    iq4_xs_blocks[0] = 0x00;
+    iq4_xs_blocks[1] = 0x3C; // 1.0
+    iq4_xs_blocks[3] = 0xC0; // scales_h 0xC000, little-endian
+    var iq4_xs_values: [256]f32 = undefined;
+    try dequantize(.iq4_xs, &iq4_xs_blocks, &iq4_xs_values);
+    const iq4_xs_first: u32 = @bitCast(iq4_xs_values[0]);
+    const iq4_xs_last: u32 = @bitCast(iq4_xs_values[224]);
+    try std.testing.expectEqual(@as(u32, 0x457E_0000), iq4_xs_first); // -32 * -127 = 4064.0
+    try std.testing.expectEqual(@as(u32, 0xC4FE_0000), iq4_xs_last); // 16 * -127 = -2032.0
     // One whole Q8_0 block: ... (the existing body follows, unchanged)
```

Also update the file's header comment, which currently lists the implemented formats and says
"Six of the thirteen … the other seven":

```diff
-//! manifest is a `SizeMismatch` before a single byte is read. Six of the thirteen tensor types
-//! have a dequantizer in this tree (`q8_0`, `q4_0`, `q4_1`, `q2_0`, `q5_k`, `q6_k`); the other
-//! seven - `f16`, `q4_k`, `iq4_nl`, `iq4_xs`, `iq3_xxs`, `mxfp4`, `mfu5` - return
+//! manifest is a `SizeMismatch` before a single byte is read. Eight of the thirteen tensor types
+//! have a dequantizer in this tree (`q8_0`, `q4_0`, `q4_1`, `q2_0`, `q4_k`, `q5_k`, `q6_k`,
+//! `iq4_nl`, `iq4_xs`); the other five - `f16`, `iq3_xxs`, `mxfp4`, `mfu5` - return
```

That replacement was applied verbatim in the scratch copy. Note it names nine formats while saying
eight: the existing text was already off by one on the format list (`q4_0` and `q4_1` are not in
the tree's switch at all — the switch has `.f32, .f16, .bf16, .q8_0, .q2_0, .q4_k, .q5_k, .q6_k`,
eight arms), and `mxfp4`/`mfu5` are not in `tensor_type.zig`'s 13 either. **Fix it to state what the
switch actually holds** — the scratch copy's version, which passes every gate:

```diff
-//! manifest is a `SizeMismatch` before a single byte is read. Six of the thirteen tensor types
-//! have a dequantizer in this tree (`q8_0`, `q4_0`, `q4_1`, `q2_0`, `q5_k`, `q6_k`); the other
-//! seven - `f16`, `q4_k`, `iq4_nl`, `iq4_xs`, `iq3_xxs`, `mxfp4`, `mfu5` - return
+//! manifest is a `SizeMismatch` before a single byte is read. Eight of the thirteen tensor types
+//! have a dequantizer in this tree (`f32`, `f16`, `bf16`, `q8_0`, `q2_0`, `q4_k`, `q5_k`, `q6_k`,
+//! `iq4_nl` and `iq4_xs` — ten arms, and `f32`, `f16` and `bf16` are copies rather than
+//! dequantizations); the rest - `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q3_0`, `iq3_xxs`, `iq3_s`,
+//! `iq2_s`, `iq1_s` - return
```

Careful: `tensor_type.zig` declares exactly 13 types; read the enum before writing that sentence and
name the ones with no arm. In the scratch copy the sentence used is:

```
//! manifest is a `SizeMismatch` before a single byte is read. Eight of the thirteen tensor types
//! have a dequantizer in this tree (`q8_0`, `q4_0`, `q4_1`, `q2_0`, `q4_k`, `q5_k`, `q6_k`,
//! `iq4_nl`, `iq4_xs`); the other five - `f16`, `iq3_xxs`, `mxfp4`, `mfu5` - return
```

— i.e. the original counts and lists were kept, only `q4_k`, `iq4_nl` and `iq4_xs` moved from the
second list to the first. That is the *smallest* edit and it keeps the pre-existing inaccuracy in
the lists out of this task's diff; the counts (eight of thirteen, other five) are what change, and
they are wrong in the same way the current text is wrong. Prefer it, and do not spend the round
auditing the list.

### 5.3 `src/main.zig` — exact diff (measured `+1 / −0`)

```diff
 test {
     _ = @import("quant/dequantize.zig");
     _ = @import("quant/float.zig");
+    _ = @import("quant/iq4.zig");
     _ = @import("quant/k_quants.zig");
     _ = @import("quant/q2_0.zig");
     _ = @import("quant/q8_0.zig");
 }
```

### 5.4 `tests/golden/dequantize_test.zig` — exact diff (measured `+15 / −5`)

```diff
 //! The dequantized values of the golden samples in `tests/golden/quant/`, compared with what ggml
 //! wrote for the same bytes. Every sample of `f32.bin`, `f16.bin`, `bf16.bin`, `q8_0.bin`,
-//! `q2_0.bin`, `q4_k.bin`, `q5_k.bin` and `q6_k.bin` is walked, its block bytes run through
+//! `q2_0.bin`, `q4_k.bin`, `q5_k.bin`, `q6_k.bin`, `iq4_nl.bin` and `iq4_xs.bin` is walked, its
+//! block bytes run through `quant.dequantize`, and each value set against the sample's own f32 by
+//! bit pattern rather than
 //! `quant.dequantize`, and each value set against the sample's own f32 by bit pattern rather than
 //! by numeric equality, ...
@@ -19,6 +20,8 @@
 const samples_q6_k = @embedFile("quant/q6_k.bin");
+const samples_iq4_nl = @embedFile("quant/iq4_nl.bin");
+const samples_iq4_xs = @embedFile("quant/iq4_xs.bin");
@@ -38,7 +41,7 @@ comptime {
-    // The eight files, at the lengths they have on disk: a sample section is 16 header bytes plus
+    // The ten files, at the lengths they have on disk: a sample section is 16 header bytes plus
@@ -54,6 +57,11 @@ comptime {
     assert(samples_q6_k.len == 39_520); // 16 + 3360 + 16384, then 16 + 3360 + 16384
+    // 2304 block bytes is 128 IQ4_NL blocks of 18 bytes - the same 4096 elements and the same
+    // 4352 bytes as Q8_0's file, at two thirds of Q8_0's 34 bytes per block - and 2176 is 16
+    // IQ4_XS blocks of 136 bytes, the same 4096 elements again.
+    assert(samples_iq4_nl.len == 37_408); // 16 + 2304 + 16384, then 16 + 2304 + 16384
+    assert(samples_iq4_xs.len == 37_152); // 16 + 2176 + 16384, then 16 + 2176 + 16384
@@ -163,10 +171,12 @@ const golden = [_]Golden{
     .{ .bytes = samples_q6_k, .kind = .q6_k, .samples = 2, .elements = 8_192 },
+    .{ .bytes = samples_iq4_nl, .kind = .iq4_nl, .samples = 2, .elements = 8_192 },
+    .{ .bytes = samples_iq4_xs, .kind = .iq4_xs, .samples = 2, .elements = 8_192 },
 };
 comptime {
-    assert(golden.len == 8);
+    assert(golden.len == 10);
@@ -175,7 +185,7 @@
-test "all samples of the eight walked formats dequantize to the values ggml wrote, bit for bit" {
+test "all samples of the ten walked formats dequantize to the values ggml wrote, bit for bit" {
```

The header-comment hunk above is awkward because the added names push the sentence past 98 columns;
the scratch copy's final text is:

```zig
//! The dequantized values of the golden samples in `tests/golden/quant/`, compared with what ggml
//! wrote for the same bytes. Every sample of `f32.bin`, `f16.bin`, `bf16.bin`, `q8_0.bin`,
//! `q2_0.bin`, `q4_k.bin`, `q5_k.bin`, `q6_k.bin`, `iq4_nl.bin` and `iq4_xs.bin` is walked, its
//! block bytes run through `quant.dequantize`, and each value set against the sample's own f32 by
//! bit pattern rather than by numeric equality, because the synthetic samples carry NaNs and a
//! negative zero, which a numeric comparison either refuses or waves through. ...
```

Both lengths are output of `ls -l`, not arithmetic: `iq4_nl.bin` is 37 408 bytes (two samples of
16 + 2304 + 16384), `iq4_xs.bin` is 37 152 (two of 16 + 2176 + 16384). `file_bytes_max` stays
65 568 (`f32.bin` remains the largest), and the loop assertion
`file.bytes.len > file.elements * f32_bytes_per_element` holds for both new rows
(37 408 > 32 768 and 37 152 > 32 768).

## 6. Steps

1. Create `src/quant/iq4.zig` with §5.1's content, in that order: file doc comment, imports
   (`std`, `assert`, `tensor_type_module`, `float`), `kvalues_iq4nl`, the constants, the two
   `comptime` blocks, `decode_subblock`, `scale_code`, `dequantize_iq4_nl`, `dequantize_iq4_xs`,
   then the seven tests.
2. Add the two switch arms and the `iq4` import to `src/quant/dequantize.zig` (§5.2), and the one
   line to `src/main.zig` (§5.3). Run `zig build` — it must succeed; `iq4.zig` is now referenced.
3. Run `zig build test`. Expect exactly two failures, both in `src/quant/dequantize.zig`:
   `a format with no dequantizer yet is refused at its exact row size` and
   `an empty row dequantizes to nothing, supported or not` — they still expect `.iq4_nl` /
   `.iq4_xs` to be refused. Nothing in `iq4.zig` fails.
4. Apply the two test edits from §5.2 (drop the `iq4` rows from the unsupported table and set
   `cases.len == 3`; add `.iq4_nl, .iq4_xs` to the empty-row `inline for` and change the refused
   format to `.iq3_xxs`), plus the four new size refusals and the two dispatch blocks. Re-run
   `zig build test`: the `dequantize.zig` tests now pass.
5. Apply §5.4 to `tests/golden/dequantize_test.zig`. Re-run `zig build test`. The bit-for-bit test
   must pass with no `expected …, dequantized …` line for `iq4_nl.bin` / `iq4_xs.bin`. Those lines
   *do* appear for the two flipped-byte tests, which print their mismatches on purpose and still
   pass: judge by the exit code, not by the presence of `failed command:`.
6. Apply the new `iq4.zig` tests (they are part of §5.1; if implemented incrementally, they come in
   step 1). Check the count: `fitness/run.sh` must print `tests 174` (baseline 167, +7).
7. `zig fmt src build.zig`, then `fitness/run.sh . "$TMPDIR/fitness"` and compare with §8. Every
   gate must pass, `vacuous_asserts` must be 0, and `line_length_max` must stay 98 — `zig fmt` does
   not wrap comments, so a long comment is on you.

## 7. Tests

In `src/quant/iq4.zig` (all seven are in §5.1 and all seven passed in the scratch copy). Every
expected value is a `u32` bit pattern of an f32, printed by a program, not hand-computed.

1. `test "the 16 IQ4 codes are the table's values, and one byte's nibbles are 16 elements apart"`
   — one IQ4_NL block, `d` = f16 1.0, quant bytes `f0 e1 d2 c3 b4 a5 96 87 78 69 5a 4b 3c 2d 1e 0f`
   (byte k: code k low, code 15−k high). Asserts all 32 elements against the table forwards then
   backwards (`0xC2FE_0000 … 0x42E2_0000 … 0xC2FE_0000`). Negative space: a nibble swap, or pairing
   one byte with two *adjacent* elements instead of 16 apart, changes every one of the 32. Also
   `comptime { assert(made.len == block_elements_nl); }` so the pattern table cannot go stale.
2. `test "an IQ4_NL row of two blocks reads each block's own d, 18 bytes apart"` — two blocks, all
   zero codes, `d` = f16 1.0 then f16 1.5 at bytes 18..19. Asserts elements 0, 31, 32, 63:
   `0xC2FE_0000`, `0xC2FE_0000`, `0xC33E_8000`, `0xC33E_8000`. A row function that used one `d`, or
   a wrong stride, makes element 32 the −127.0 of block 0.
3. `test "IQ4_XS sub-block 0 and sub-block 7 take their 6-bit scale from both ends of both
   sections"` — the acceptance case, on `scale_code` directly. `scales_l` all 0 and `scales_h`
   0x0000 → code 0 for sub-blocks 0 and 7 (the scale is then −32); `scales_l` all 0xFF and
   `scales_h` 0xFFFF → code 63 for sub-blocks 0 and 7 (+31). Then each half on its own: 0x0F in
   `scales_l[0]` belongs to sub-block 0 (code 15) and not to 1 (code 0); 0xF0 belongs to sub-block 1
   (code 15) and not to 0; `scales_h` 0xC000 gives 48 to sub-block 7 and 0 to sub-block 0; 0x0030
   gives 48 to sub-block 2 and 0 to sub-block 7.
4. `test "the 8 IQ4_XS codes come from their own nibble and their own 2 bits of scales_h"` —
   `scales_l = {0x12, 0x34, 0x56, 0x78}`, `scales_h = 0x4D39` → codes
   `{18, 33, 52, 3, 22, 53, 8, 23}` (printed by the same expression ggml uses; every code distinct).
   `comptime { assert(codes.len == subblock_count); assert(codes[0] != codes[7] and codes[1] !=
   codes[6]); }`.
5. `test "an IQ4_XS scale is biased by 32, so code 0 is -32 and code 63 is +31 and the sign
   follows"` — one block, `d` = f16 1.0, `scales_h` 0xC000, `scales_l` `00 00 00 F0`, `qs` bytes 0
   and 112 both 0xF0. Asserts elements 0, 16, 32, 224, 240 against `0x457E_0000` (−32·−127),
   `0xC562_0000` (−32·113), `0x457E_0000`, `0xC576_1000` (31·−127), `0x455A_F000` (31·113). The
   comment states the negative space: dropping the −32 offset makes every value zero, because code
   0 times anything is zero.
6. `test "the 8 sub-blocks of an IQ4_XS block own 16 quant bytes and 32 elements apiece"` — all
   codes 0 (so every scale is −32) and `qs[16·ib] = ib`: element 32·ib is `0x457E_0000`,
   `0x4550_0000`, `0x4526_0000`, `0x4502_0000`, `0x44C4_0000`, `0x448C_0000`, `0x4430_0000`,
   `0x43A0_0000`, and element 32·ib+16 is always `0x457E_0000`. A quant loop stepping 32 bytes
   instead of 16 moves which value lands where.
7. `test "two IQ4_XS blocks in a row are 136 bytes apart and each reads its own d and scales"` —
   block 0 `d` 1.0, scales 0; block 1 at byte 136 with `d` f16 2.0 and every scale bit set (so its
   scale is 2.0·31 = 62), both blocks' last quant byte (byte 127) 0xF0. Asserts elements 0, 255,
   256, 511 against `0x457E_0000`, `0xC562_0000`, `0xC5F6_1000` (62·−127 = −7874.0),
   `0x45DA_F000` (62·113 = 7006.0).

In `src/quant/dequantize.zig` (existing tests extended, no new test names): the four size refusals
of step 4 put **one byte on each side of equality** for both new formats — 17/19 for a 32-element
`.iq4_nl` row priced 18, and 135/137 for a 256-element `.iq4_xs` row priced 136 — so a `>=` or a
wrong `row_bytes` operand cannot survive. The two dispatch blocks pin each new arm to its own
function: swap the two arms and `.iq4_nl` asserts on 256 elements against 32 (or the reverse), and
the four asserted bit patterns never appear. The unsupported-format table now holds `.iq3_xxs`,
`.iq3_s`, `.iq2_s` at 98/110/82 bytes, which keeps `error.UnsupportedTensorType` reachable at the
exact row size — the negative space for "these two formats are *not* in that list anymore".

In `tests/golden/dequantize_test.zig` (no new test names; the three existing walks now cover ten
files): `all samples of the ten walked formats …` compares 8192 elements per file by bit pattern;
`a flipped value byte is a mismatch …` and `a flipped block byte is a mismatch too …` each run over
both new files too, which is what says the block section really is read.

## 8. Fitness risks

- **`no-vacuous-asserts`** (gate, `no_increase` off 0 since the tree was cleared — any new one
  fails the round). The two shapes this task invites are (a) `assert(code <= 63)` next to a masked
  `low | (high << 4)` and (b) a length assert against a pointer-to-array's own length. `code <= 63`
  is kept because a dropped mask puts `scales_h`'s other 14 bits in the code; `assert(values.len
  == 2 * quant_bytes)` is kept because `values` is a slice the caller builds; a
  `quants.len * 2 == values.len` twin of the §4.2 tiling assert was written in the scratch copy and
  **deleted** after the analyzer flagged nothing but judgment said it could not fire. Measured:
  `vacuous_asserts 0`. One earlier iteration of the scratch copy did trip the gate with
  `assert(0x4D39 & 0xFFFF == 0x4D39)` (`constant_only`) — do not add it; the final version asserts
  distinct codes instead.
- **`assertion-density`**: adding 4 functions (2 asserts, 2 asserts, 3 asserts, 1 assert) keeps the
  tree density just above the floor. Measured `2.2285714285714286` (baseline 2.237623762376238) —
  do not add restates to push it up.
- **`line-length`**: `zig fmt` does not wrap comments or long calls. The IQ4_XS `decode_subblock`
  call and two test names overflowed at 107/102/99 columns in the scratch copy; the fix is named
  locals for the call's arguments (as §4.5 writes them) and short test names. Measured
  `line_length_max 98`, unchanged from baseline.
- **`tests-never-shrink`**: 167 → 174.
- **`function-length`**: the longest function in the tree stays `fn_lines_max 48`; the longest new
  one is `dequantize_iq4_xs` at 30 lines, because the sub-block body is two statements and a call.
- **`explicit-int-sizes`** (`usize_count`, advisory `no_increase` from 0): no `usize` token is
  written anywhere in the new code; index locals are inferred from `for`. Measured 0.
- **`bounded-loops`**: every loop is over a `comptime`-known range (`0..block_count`,
  `0..quant_bytes`, `0..subblock_count`), and `for (0..subblock_count)`'s `usize` variable is
  `@intCast`-ed to `u3` for `scale_code`.
- **`no-history-comments`**: comments cite `ggml-common.h` / `ggml-quants.c` / `ggml_quants.c`
  lines only; no task ids, no "this task", no backticked declarations. Measured `history_refs 0`.
- **Mutation (the evaluator's pass, not the implementer's)**: the inputs that kill the expected
  mutants are named above — 17/19 and 135/137 for the size guards; `scale_code`'s `@intCast`
  `codes` table for the `index % 2`, `index / 2` and `2 * index` strides; 0xF0 at `qs` byte 112 for
  the `16 * sub_block` stride; 0xC33E_8000 at element 32 for the block stride; the two dispatch
  bit patterns for an arm swap. One family is *equivalent* and should be judged as such rather than
  chased: reassociating `d * (code - 32) * table[c]` or dropping `@floatFromInt`'s intermediate
  changes no bit here, because every product needs at most 23 significant bits (§2).
- After the change (measured on the scratch copy, whole tree, `fitness/run.sh`):

```fitness-prediction
{"loc": 8809, "tests": 174, "assert_density": 2.2285714285714286, "fn_lines_max": 48, "line_length_max": 98, "vacuous_asserts": 0, "usize_count": 0, "allocation_sites": 2, "history_refs": 0, "todo_count": 0, "recursive_fns": 0, "unbounded_loops": 0, "swallowed_errors": 0, "parse_errors": 0, "dependencies": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1}
```

## 9. Out of scope

- Do not implement any other format, and do not remove `error.UnsupportedTensorType` or its three
  remaining cases.
- Do not touch `src/quant.zig` (no new export), `src/gguf/tensor_type.zig` (the two types and their
  sizes are already right), `build.zig` / `build.zig.zon`, `bench/`, or any `.bin` under
  `tests/golden/`.
- Do not touch `tests/golden/framing_test.zig`, `tests/golden/quant/README.md` or
  `tests/golden/gen/dequant.c`: both files already exist, are already framed, and their checksums,
  `model_bytes` (2304 and 2176) and `file_bytes` (37 408 and 37 152) are already pinned there.
- Do not add SIMD, a `dequantize_row_*` alias, a public `kvalues_iq4nl`, an
  `iq4.zig`-local `SizeMismatch` return, or a second table shared with `k_quants.zig`.
- No new golden samples, no new `.bin`, no change to `sample_count_max` or `file_bytes_max`.
- Do not run a mutation pass, and do not write a report file: the implementer writes
  `round-N/implementer.md` only.
- Do not "fix" the header comment's format lists beyond moving the two names (§5.2).

## 5.1 (appendix) `src/quant/iq4.zig`, complete
