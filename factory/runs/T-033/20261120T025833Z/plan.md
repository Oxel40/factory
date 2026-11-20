PLAN
## T-033: Dequantize Q6_K

## 1. Goal

Port `dequantize_row_q6_K` from `ggml/src/ggml-quants.c` into `src/quant/k_quants.zig` as
`dequantize_q6_k`, wire it into the `dequantize` dispatch, and make the golden walk compare all
8192 values of `tests/golden/quant/q6_k.bin` bit for bit, with one hand-built block whose 256
elements each decode to a value no other element of that block has.

## 2. Assumptions

- The Q6_K golden sample already exists and needs no new bytes: `ls -l tests/golden/quant/q6_k.bin`
  prints `39520`, and reading its two sample headers prints `type_id 14, element_count 4096,
  byte_count 3360` for each -- 16 blocks of 210 bytes and 4096 elements, two samples per file, like
  `q4_k.bin` and `q5_k.bin`. `tests/golden/quant/README.md` already lists it. Nothing in
  `tests/golden/quant/` and nothing in `emit_goldens.py` changes.
- `src/gguf/tensor_type.zig` already prices and describes Q6_K (`q6_k = 14`, `block_bytes = 210`,
  `block_bytes_max = 210`, `dequantizer_exists(.q6_k) == true`), so it does not change either. The
  only product change is the missing switch arm.
- The unit test the task asks for is built by making the *products* distinct rather than the
  quant codes: 16 distinct odd-prime scales and 16 quants that are +/- a power of two times 1 or 3.
  A value then factors back into exactly one scale (its odd part) and one quant, so a mixed-up
  index does not just change a value, it lands a value that belongs to another element.
- Element `i` of the row is the element at row offset `i` of the `out` slice, blocks in file order.
  That is what the existing Q4_K and Q5_K tests call "element N" and the golden walker already does.
- Zig 0.17: `@truncate` is needed to take 2 bits out of a `u8` into a `u6` (a plain `& 0b11` on a
  `u8` does not fit a `u6`); a `for (0..n) |i|` index is a `usize`, so shifts into a `u3` take an
  `@intCast`. Both are in the code below.
- No `@mulAdd`, no reassociation: `d * scale * quant` in the order the C writes it. It happens to
  be exact either way (11 significant bits of `d` times an integer of at most 7 bits times one of
  at most 6 bits is at most 24 bits, all inside f32's 24), and the doc comment says so.

## 3. Files

| File | Change |
|---|---|
| `src/quant/k_quants.zig` | 15 new `q6_*` constants and 9 new `comptime` layout asserts; `pub fn dequantize_q6_k`; 3 new tests. The Q4_K and Q5_K code is not touched. |
| `src/quant/dequantize.zig` | `.q6_k` arm in the dispatch; `.q6_k` size-mismatch cases (209 bytes and 211 bytes for a 256-element row); `.q6_k` joins the empty-row list, and `.iq4_nl` replaces it as the refused format there; `fixture_block_bytes` grows to `block_bytes_max + 1` so a row can be handed one byte *over* its price. |
| `tests/golden/dequantize_test.zig` | `@embedFile("quant/q6_k.bin")`, its length assert, one row in the `golden` table, `golden.len == 8`, and the file's doc comment and test name say eight walked formats. |

`src/gguf/tensor_type.zig`, `tests/golden/framing_test.zig`, `tests/golden/quant/*` and
`src/main.zig` do not change (`k_quants.zig` is already imported by the test block in `main.zig`,
so the new tests run).

## 4. Design

Signature, exactly:

```zig
pub fn dequantize_q6_k(blocks: []const u8, out: []f32) void
```

Same shape and same precondition wording as `dequantize_q4_k` and `dequantize_q5_k` in the file: a
row, whole blocks only, every element of `out` written. `blocks` is borrowed from the caller and
copied into nothing; `out` is the caller's buffer.

Constants (file scope, next to the Q4_K/Q5_K ones, each with its unit last):

| Name | Value | Unit / meaning |
|---|---|---|
| `q6_k_block_bytes` | 210 | bytes in one block, `sizeof(block_q6_K)` |
| `q6_ql_bytes` | 128 | bytes of `ql`, the 4 low bits of every element, `QK_K/2` |
| `q6_qh_bytes` | 64 | bytes of `qh`, the 2 high bits, `QK_K/4` |
| `q6_scale_count` | 16 | signed scales per block, one per 16 elements, `QK_K/16` |
| `q6_group_elements` | 16 | elements that share one scale, `QK_K/16` |
| `q6_positions` | 32 | the `l` of the ggml loop, 0..31 |
| `q6_halves` | 2 | the two rounds of that loop's `n` |
| `q6_half_elements` | 128 | elements of one half |
| `q6_ql_half_bytes` | 64 | `ql += 64` between the rounds |
| `q6_qh_half_bytes` | 32 | `qh += 32` between the rounds |
| `q6_scale_half_count` | 8 | `sc += 8` between the rounds |
| `q6_quants_per_position` | 4 | quants one `qh` byte holds, 2 bits each |
| `q6_low_bits` | 4 (`u3`) | bits of a code that come from `ql` |
| `q6_bias` | 32 (`i8`) | the `- 32`: code 0 is -32, code 63 is 31 |

(`half_bytes`, `block_elements` and `unwritten` already exist in the file; `half_bytes` is the
f16 `d`'s 2 bytes and `unwritten` is the NaN no product of these formats can produce.)

Layout, from `ggml-common.h`'s `block_q6_K`, in that header's own field order: `ql` at block bytes
0..127, `qh` at 128..191, `scales` at 192..207, `d` at 208..209. Reading one element:

```
element = 128 * half + 32 * quarter + position      half in 0..2, quarter in 0..4, position in 0..32
ql byte index  = 64 * half + 32 * (quarter % 2) + position   low nibble if quarter < 2, else high
qh byte index  = 128 + 32 * half + position                  bits 2*quarter .. 2*quarter + 1
scale index    = 8 * half + 2 * quarter + position / 16      signed i8
code           = (high2 << 4) | low4                         0..63
quant          = code - 32                                   -32..31
value          = (d * scale) * quant                         ggml's order, left to right
```

`quarter % 2` picks the `ql` byte and `quarter < 2` picks the nibble; getting those two the same
way round is the classic Q6_K port bug, and test 2 below is what pins them apart.

Assertions. The two runtime ones are preconditions on caller-supplied ranges, so both can fire,
and both are the same guards `dequantize` already checks in `row_bytes` -- they are the file's
existing pattern for the other two formats:

- `assert(out.len % block_elements == 0);` -- fires on a 257-element row.
- `assert(blocks.len == @divExact(out.len, block_elements) * q6_k_block_bytes);` -- fires on the
  209-byte and 211-byte fixtures of the size test below.

Nine `comptime` asserts, added at the end of the existing `comptime { ... }` block, each fireable
by editing one constant: the four field widths add to the whole block; `q6_k_block_bytes` agrees
with `tensor_type_module.block_bytes(.q6_k)`; each of the three sections splits evenly between the
two halves; one `qh` byte's 4 quants x 32 positions x 2 halves is the 256 elements; 16 elements x
16 scales is the 256 elements; and the largest scale index the loops can reach,
`8 * (q6_halves - 1) + 2 * (q6_quants_per_position - 1) + 1`, is `q6_scale_count - 1`, the last
byte of the section, so the index expression cannot run off the end.

Every 6-bit code is read as `code - 32`, so `quant` is `i8` in -32..31 and the scale is `i8` via
`@bitCast` -- Q6_K has no unsigned scale, unlike Q4_K's and Q5_K's 6-bit scales.

## 5. Template and exact code

Template to copy the structure of: `src/quant/k_quants.zig:dequantize_q5_k` (precondition asserts,
one loop over blocks, `const scales: *const [N]u8 = blocks[base + off ..][0..N]`, the f16 `d` read
with `std.mem.readInt(u16, blocks[off..][0..half_bytes], .little)` through `float.f16_to_f32`), and
for the tests, `dequantize_q5_k`'s three tests: a marker test, an arithmetic test and a row test.
The new code below is complete and was compiled and run; apply it verbatim. Its four insertion
points in `src/quant/k_quants.zig` are, in file order: after the `const subblocks_in_a_byte`
declaration, at the end of the existing `comptime { ... }` block, after the closing brace of
`dequantize_q5_k`, and at the end of the file.

### 5.1 `src/quant/k_quants.zig`

=====HUNK @@ -48,6 +48,41 @@
-----INSERT
/// Bytes in one Q6_K block. Units: bytes. `sizeof(block_q6_K)` of `ggml-common.h:361`.
const q6_k_block_bytes: u32 = 210;
/// Bytes of a Q6_K block's `ql`: the low 4 bits of every element, two elements to a byte. It is
/// the struct's first field, so it starts at byte 0 of the block. Units: bytes. `QK_K/2`.
const q6_ql_bytes: u32 = 128;
/// Bytes of a Q6_K block's `qh`: the high 2 bits of every element, four elements to a byte, so it
/// starts at byte 128. Units: bytes. `QK_K/4`.
const q6_qh_bytes: u32 = 64;
/// Signed scales of one Q6_K block, one per 16 elements, stored right after `qh` at byte 192.
/// Units: scales. `QK_K/16`.
const q6_scale_count: u32 = 16;
/// Elements that share one Q6_K scale. Units: elements. `QK_K/16`.
const q6_group_elements: u32 = 16;
/// Element positions of one Q6_K half: the `l` of `dequantize_row_q6_K` runs 0..31, and `qh[l]`
/// holds the high bits of the four quants read at that position. Units: positions.
const q6_positions: u32 = 32;
/// Halves of one Q6_K block, the two rounds of that loop's `n`. Units: halves per block.
const q6_halves: u32 = 2;
/// Elements of one Q6_K half. Units: elements.
const q6_half_elements: u32 = 128;
/// Bytes of `ql` that one half covers: the `ql += 64` between the two rounds. Units: bytes.
const q6_ql_half_bytes: u32 = 64;
/// Bytes of `qh` that one half covers: the `qh += 32` between the two rounds. Units: bytes.
const q6_qh_half_bytes: u32 = 32;
/// Scales that one half covers: the `sc += 8` between the two rounds. Units: scales.
const q6_scale_half_count: u32 = 8;
/// Quants that one Q6_K position's `qh` byte holds, two bits each, their elements landing 32
/// places apart in the row. Units: quants per position.
const q6_quants_per_position: u32 = 4;
/// Bits of a Q6_K element's 6-bit quant that come from `ql`. Units: bits. The other 2 come from
/// `qh` and are shifted up by this much, which is the `& 0xF` and the `<< 4` of that loop.
const q6_low_bits: u3 = 4;
/// Bias of a Q6_K quant code. Units: quant steps. The `- 32` of that loop: code 0 is -32 and code
/// 63 is 31, so a Q6_K quant is signed, unlike Q4_K's and Q5_K's.
const q6_bias: i8 = 32;
=====HUNK @@ -66,6 +101,25 @@
-----INSERT

    // is that header's `static_assert(sizeof(block_q6_K) == sizeof(ggml_half) + QK_K/16 +
    // 3*QK_K/4)`: the four widths above are the whole block, so the byte the quant loop stops at
    // is the byte the next block starts at.
    assert(q6_k_block_bytes == q6_ql_bytes + q6_qh_bytes + q6_scale_count + half_bytes);
    assert(q6_k_block_bytes == tensor_type_module.block_bytes(.q6_k));
    // The two rounds of the `n` loop split every section of the block evenly, and their strides
    // are what the row function adds per half.
    assert(q6_ql_bytes == q6_halves * q6_ql_half_bytes);
    assert(q6_qh_bytes == q6_halves * q6_qh_half_bytes);
    assert(q6_scale_count == q6_halves * q6_scale_half_count);
    // One `qh` byte's four quants, at 32 positions, fill one half of the block, and the two
    // halves fill it: 4 x 32 x 2 = 256.
    assert(q6_quants_per_position * q6_positions * q6_halves == block_elements);
    assert(q6_group_elements * q6_scale_count == block_elements); // one scale per 16 elements
    // The largest scale index the loops can reach, `8 + 6 + 1`, is the section's last byte: the
    // index expression cannot run off the end of the 16 scales.
    assert(q6_scale_half_count * (q6_halves - 1) + 2 * (q6_quants_per_position - 1) + 1 ==
        q6_scale_count - 1);
=====HUNK @@ -206,6 +260,68 @@
-----INSERT
/// Every element of one contiguous row of Q6_K blocks: 16 scale groups of 16 elements, each with
/// its own signed 8-bit scale, and no min anywhere -- Q6_K stores `x = a * q`. The block is
/// `ggml-common.h:361`'s `block_q6_K` in its own field order: `ql` at bytes 0..127, the 4 low
/// bits of each element with two elements to a byte; `qh` at 128..191, the 2 high bits of each
/// element with four to a byte; the signed `scales` at 192..207; and the f16 `d` at 208..209. It
/// is read as the two 128-element halves of `dequantize_row_q6_K`'s `n` loop: the element at
/// `128 * half + 32 * quarter + position` takes its 4 low bits from
/// `ql[64 * half + 32 * (quarter % 2) + position]` and its 2 high bits from bits
/// `2 * quarter .. 2 * quarter + 1` of `qh[128 + 32 * half + position]`, so one `qh` byte splits
/// its four elements 32 places apart; its scale is `scales[8 * half + 2 * quarter +
/// position / 16]`, and the 16 elements that share those two terms are one scale group. A code is
/// read as `code - 32`, so both factors of the product are signed. `out` has `out.len` elements
/// and every one of them is written.
pub fn dequantize_q6_k(blocks: []const u8, out: []f32) void {
    assert(out.len % block_elements == 0); // a cut last block is a wrong row, not a short one
    assert(blocks.len == @divExact(out.len, block_elements) * q6_k_block_bytes); // the price

    const block_count = @divExact(out.len, block_elements);
    for (0..block_count) |block_index| {
        const base = block_index * q6_k_block_bytes;
        const scales: *const [q6_scale_count]u8 =
            blocks[base + q6_ql_bytes + q6_qh_bytes ..][0..q6_scale_count];
        const d_offset = base + q6_ql_bytes + q6_qh_bytes + q6_scale_count;
        const stored_d: u16 = std.mem.readInt(u16, blocks[d_offset..][0..half_bytes], .little);
        const d: f32 = float.f16_to_f32(stored_d);

        for (0..q6_halves) |half| {
            const ql_base = base + half * q6_ql_half_bytes;
            const qh_base = base + q6_ql_bytes + half * q6_qh_half_bytes;
            const row_base = block_index * block_elements + half * q6_half_elements;

            for (0..q6_positions) |position| { // the `l` of the ggml loop, 0..31
                const first_byte = blocks[ql_base + position]; // ql[l]
                const second_byte = blocks[ql_base + q6_positions + position]; // ql[l + 32]
                const extra_bits = blocks[qh_base + position]; // qh[l], two bits per quant
                const group = position / q6_group_elements; // the `is` of the ggml loop
                for (0..q6_quants_per_position) |quarter| {
                    const scale_byte = scales[half * q6_scale_half_count + 2 * quarter + group];
                    const scale: i8 = @bitCast(scale_byte); // signed, unlike Q4_K's and Q5_K's
                    // ggml's own order: `d` times the scale first, then the quant. Every factor
                    // is exact in f32 and the f16 `d` carries at most 11 significant bits, so the
                    // product needs at most 11 + 7 + 6 = 24 of f32's 24 and never rounds.
                    const d_scaled: f32 = d * @as(f32, @floatFromInt(scale));
                    // `ql[l]` carries the quants of elements `l` and `l + 64`, `ql[l + 32]` those
                    // of `l + 32` and `l + 96`: the byte follows `quarter % 2`, not the nibble.
                    const quant_byte = if (quarter % 2 == 0) first_byte else second_byte;
                    const low: u4 = if (quarter < 2)
                        @truncate(quant_byte)
                    else
                        @truncate(quant_byte >> q6_low_bits);
                    const shift: u3 = @intCast(2 * quarter);
                    const pair: u6 = @truncate((extra_bits >> shift) & 0b11);
                    const code: u6 = (pair << q6_low_bits) | low; // 0..63
                    const quant: i8 = @as(i8, @intCast(code)) - q6_bias; // signed: -32..31
                    out[row_base + quarter * q6_positions + position] =
                        d_scaled * @as(f32, @floatFromInt(quant));
                }
            }
        }
    }
}

=====HUNK @@ -510,3 +626,223 @@
-----INSERT

test "a Q6_K element's value names its own index: 256 different products of scale and quant" {
    // One block with `d` at f16 1.0, 16 group scales that are distinct odd primes of at least 43,
    // and 16 quants that are +/- a power of two times 1 or 3. A product factors back into exactly
    // one scale (its odd prime part) and one quant (what is left of it), because 3 times the
    // smallest scale here, 129, is past any int8 scale: no two of the 256 products are equal,
    // which the comptime block below checks rather than argues. Element `16 * group + offset`
    // decodes to `scales[group] * quants[(offset + group) % 16]`, a number no other element of
    // this block has: a mixed-up index does not just change a value, it puts a value that belongs
    // somewhere else here.
    const scales = [16]i8{ 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109 };
    const quants = [16]i8{ 1, -2, 4, -8, 16, -3, 6, -12, -1, 2, -4, 8, -16, 3, -6, 12 };
    comptime {
        assert(scales.len == q6_scale_count);
        assert(quants.len == q6_group_elements);
        for (quants) |quant| assert(quant + q6_bias <= 63); // every code fits 6 bits
        for (scales, 0..) |scale, first| {
            assert(scale >= 43); // and odd, so a product's odd part names its scale
            assert(scale % 2 == 1);
            for (scales[first + 1 ..]) |other| assert(other != scale);
        }
    }

    // No two of the 256 products are equal, which is what makes a value name one element: each
    // one factors back into exactly one scale (its odd prime part) and one quant (what is left of
    // it), because 3 times the smallest scale here, 129, is past any int8 scale. Checked, not
    // argued: `seen` is indexed by the product itself.
    var seen: [4096]bool = @splat(false);
    var distinct: u32 = 0;
    for (0..block_elements) |element| {
        const group = element / q6_group_elements;
        const product: i32 = @as(i32, scales[group]) *
            @as(i32, quants[(element % q6_group_elements + group) % q6_group_elements]);
        assert(product > -2048 and product < 2048); // inside the window `seen` covers
        if (!seen[@intCast(product + 2048)]) {
            seen[@intCast(product + 2048)] = true;
            distinct += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, block_elements), distinct);

    var blocks: [q6_k_block_bytes]u8 = @splat(0);
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count] = 0x00;
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count + 1] = 0x3C; // d = f16 1.0
    for (scales, 0..) |scale, group| {
        blocks[q6_ql_bytes + q6_qh_bytes + group] = @bitCast(scale);
    }
    // The bytes are written from the element's own index, by the layout the row function reads:
    // the 4 low bits of its code go into `ql[64 * half + 32 * (quarter % 2) + position]`, in the
    // low nibble for quarters 0 and 1 and in the high nibble for quarters 2 and 3; the code's 2
    // high bits go into bits `2 * quarter` of `qh[128 + 32 * half + position]`.
    for (0..block_elements) |element| {
        const half = element / q6_half_elements;
        const group = element / q6_group_elements;
        const quarter = (element % q6_half_elements) / q6_positions;
        const position = element % q6_positions;
        const shift: u3 = @intCast(2 * quarter);
        const code: u8 = @intCast(quants[(element % q6_group_elements + group) % quants.len] +
            q6_bias);
        const quant_byte = q6_ql_half_bytes * half + (quarter % 2) * q6_positions + position;
        if (quarter < 2) {
            blocks[quant_byte] |= code & 0x0F; // the code's 4 low bits, low nibble
        } else {
            blocks[quant_byte] |= (code & 0x0F) << q6_low_bits; // the same 4 bits, high nibble
        }
        const extra_byte = q6_ql_bytes + q6_qh_half_bytes * half + position;
        blocks[extra_byte] |= (code >> q6_low_bits) << shift;
    }

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q6_k(&blocks, &values);
    for (0..block_elements) |element| {
        const group = element / q6_group_elements;
        const product: i32 = @as(i32, scales[group]) *
            @as(i32, quants[(element % q6_group_elements + group) % quants.len]);
        // `d` is 1.0, so the value is that integer exactly: `1.0 * scale` is the scale, and the
        // product of two int8 values needs at most 15 of f32's 24 bits.
        const want: u32 = @bitCast(@as(f32, @floatFromInt(product)));
        try std.testing.expectEqual(want, @as(u32, @bitCast(values[element])));
    }
}

test "a Q6_K block's two halves, four element groups and 16 scales stay in their own bytes" {
    // Every scale is 1 and every quant code is 0, so every element starts at 1.0 * 1 * (0 - 32) =
    // -32.0 and each marker below is one byte that moves exactly the elements that read it. The
    // markers sit where the strides of `dequantize_row_q6_K`'s two rounds put them: 64 bytes of
    // `ql` and 32 bytes of `qh` between the two halves, 8 scales between them, and 32 elements
    // between the four element groups that one `qh` byte and one `ql` byte serve.
    var blocks: [q6_k_block_bytes]u8 = @splat(0);
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count] = 0x00;
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count + 1] = 0x3C; // d = f16 1.0
    for (0..q6_scale_count) |group| blocks[q6_ql_bytes + q6_qh_bytes + group] = 1;
    // One `qh` byte's four pairs belong to one position and four element groups: bits 0-1 of
    // `qh[l]` are element `l`, bits 2-3 element `l + 32`, bits 4-5 element `l + 64`, bits 6-7
    // element `l + 96`. So 0x03 at `qh[0]` lifts element 0 to 16.0 and leaves 32, 64 and 96 at
    // -32.0; 0x0C at `qh[1]` lifts 33 and not 1, 65 or 97; 0x30 at `qh[2]` lifts 66; 0xC0 at
    // `qh[3]` lifts 99.
    const marks = [_]struct { at: u16, value: u8 }{
        .{ .at = 128, .value = 0x03 }, // qh[0] of the first half
        .{ .at = 129, .value = 0x0C },
        .{ .at = 130, .value = 0x30 },
        .{ .at = 131, .value = 0xC0 },
        .{ .at = 160, .value = 0x30 }, // qh[0] of the second half, 32 `qh` bytes later
        .{ .at = 161, .value = 0xC0 },
        .{ .at = 191, .value = 0x33 }, // qh[31] of the second half, the section's last byte
        .{ .at = 7, .value = 0x5A }, // ql[7] of the first half
        .{ .at = 71, .value = 0x55 }, // ql[7] of the second half, 64 `ql` bytes later
        .{ .at = 205, .value = 3 }, // scales[13], the scale of elements 208..223
    };
    comptime {
        assert(marks.len == 10);
        for (marks, 0..) |mark, first| {
            assert(mark.at < q6_ql_bytes + q6_qh_bytes + q6_scale_count); // never one of the `d`
            for (marks[first + 1 ..]) |other| assert(other.at != mark.at); // one claim per byte
        }
    }
    for (marks) |mark| blocks[mark.at] = mark.value;
    // The same shapes 32 bytes into `qh`, in the second half: 0x30 at its `qh[0]` lifts element
    // 192 while element 128, another quarter of that same byte, stays at -32.0 -- an
    // implementation that read the first half's `qh[0]` here would find 0x03 and lift it to 16.0
    // -- and 0x33 at its last byte, `qh[31]`, lifts element 159 (bits 0-1) and 223 (bits 4-5) but
    // not 191 (bits 2-3) or 255 (bits 6-7).
    // `ql[7]` carries element 7 in its low nibble (10, so -22.0) and element 71 in its high one
    // (5, so -27.0). The same `l` in the second half sits 64 bytes later and carries 5 in both
    // nibbles, so elements 135 and 199 are both -27.0: an implementation that left out the half's
    // 64-byte stride would read 0x5A there and make element 135 -22.0.
    // Scale group 13 covers elements 208..223, all of them in the second half, 13 bytes into the
    // scale section: only that half's own 8-byte stride reaches it. Element 207 belongs to group
    // 12 and element 224 to group 14, and both stay at -32.0.

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q6_k(&blocks, &values);

    const want = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x41800000 }, //   16.0, bits 0-1 of the first half's `qh[0]`
        .{ .at = 1, .bits = 0xC2000000 }, //  -32.0, another position, another `qh` byte
        .{ .at = 7, .bits = 0xC1B00000 }, //  -22.0, low nibble 10 of `ql[7]`
        .{ .at = 32, .bits = 0xC2000000 }, // -32.0, bits 2-3 of `qh[0]` are 0b00
        .{ .at = 33, .bits = 0x41800000 }, //   16.0, bits 2-3 of `qh[1]`
        .{ .at = 64, .bits = 0xC2000000 }, // -32.0, bits 4-5 of `qh[0]` are 0b00
        .{ .at = 66, .bits = 0x41800000 }, //   16.0, bits 4-5 of `qh[2]`
        .{ .at = 71, .bits = 0xC1D80000 }, //  -27.0, high nibble 5 of `ql[7]`
        .{ .at = 99, .bits = 0x41800000 }, //   16.0, bits 6-7 of `qh[3]`
        .{ .at = 101, .bits = 0xC2000000 }, // -32.0, bits 6-7 of `qh[5]` are 0b00
        .{ .at = 128, .bits = 0xC2000000 }, // -32.0, the second half reads `qh[32]`, not `qh[0]`
        .{ .at = 135, .bits = 0xC1D80000 }, // -27.0, low nibble 5 of `ql[71]`
        .{ .at = 159, .bits = 0x41800000 }, //   16.0, bits 0-1 of `qh[63]`
        .{ .at = 160, .bits = 0xC2000000 }, // -32.0, bits 0-1 of `qh[32]` are 0b00
        .{ .at = 192, .bits = 0x41800000 }, //   16.0, bits 4-5 of `qh[32]`
        .{ .at = 199, .bits = 0xC1D80000 }, // -27.0, high nibble 5 of `ql[71]`
        .{ .at = 207, .bits = 0xC2000000 }, // -32.0, scale group 12
        .{ .at = 208, .bits = 0xC2C00000 }, // -96.0, scale 3 of group 13 on a quant of -32
        .{ .at = 223, .bits = 0x42400000 }, //   48.0, that same scale 3 on a quant of 16
        .{ .at = 224, .bits = 0xC2000000 }, // -32.0, scale group 14
        .{ .at = 225, .bits = 0x41800000 }, //   16.0, bits 6-7 of `qh[33]`
        .{ .at = 255, .bits = 0xC2000000 }, // -32.0, bits 6-7 of `qh[63]` are 0b00
    };
    comptime {
        assert(want.len == 22);
        for (want, 0..) |one, first| {
            assert(one.at < block_elements);
            for (want[first + 1 ..]) |other| assert(other.at != one.at); // one element per row
        }
    }
    for (want) |one| {
        try std.testing.expectEqual(one.bits, @as(u32, @bitCast(values[one.at])));
    }
}

test "a Q6_K scale is signed and its quant code carries a bias of 32" {
    // `d` is f16 2.0, every scale is 0xFD = -3, and every quant code is 0b111111 = 63, so every
    // element is 2.0 * (-3) * 31 = -186.0. Reading the scale byte as unsigned would make that
    // 2.0 * 253 * 31 = 15686.0, and reading the code without its bias 2.0 * (-3) * 63 = -378.0.
    var blocks: [q6_k_block_bytes]u8 = undefined;
    @memset(blocks[0..(q6_ql_bytes + q6_qh_bytes)], 0xFF); // every 6-bit code is 63
    @memset(blocks[(q6_ql_bytes + q6_qh_bytes)..][0..q6_scale_count], 0xFD); // every scale is -3
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count] = 0x00;
    blocks[q6_ql_bytes + q6_qh_bytes + q6_scale_count + 1] = 0x40; // d = f16 2.0
    // One `qh` byte whose four pairs are 0b00, 0b01, 0b11 and 0b11, over the two `ql` bytes whose
    // nibbles are all 0b1111: the four codes of position 0 are then 15, 31, 63 and 63, and their
    // elements 0, 32, 64 and 96 are 102.0, 6.0, -186.0 and -186.0. Element 1 reads `ql[1]` and
    // `qh[1]`, neither of which that byte touches, and so stays at -186.0.
    blocks[q6_ql_bytes] = 0xF4;
    // A code of exactly 32 is a quant of 0: element 3 decodes to 2.0 * (-3) * 0, the negative
    // zero 0x80000000, which no unwritten slot of the output buffer is. Element 35 reads the low
    // 4 bits of `ql[35]` and element 67 the high 4 bits of that same byte, both at -186.
    blocks[3] = 0xF0;
    blocks[q6_ql_bytes + 3] = 0xFE;
    // Scale group 9, elements 144..159, is 0x80 = -128: those elements are 2.0 * (-128) * 31 =
    // -7936.0, while element 143 of group 8 and element 160 of group 10 stay at -186.0.
    blocks[q6_ql_bytes + q6_qh_bytes + 9] = 0x80;

    var values: [block_elements]f32 = @splat(unwritten);
    dequantize_q6_k(&blocks, &values);

    const want = [_]struct { at: u32, bits: u32 }{
        .{ .at = 0, .bits = 0x42CC0000 }, //   102.0, code 15 against a scale of -3
        .{ .at = 1, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 3, .bits = 0x80000000 }, //   -0.0, the zero of a quant of 0 and a scale of -3
        .{ .at = 32, .bits = 0x40C00000 }, //     6.0, code 31
        .{ .at = 35, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 64, .bits = 0xC33A0000 }, //  -186.0, code 63
        .{ .at = 67, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 96, .bits = 0xC33A0000 }, //  -186.0
        .{ .at = 143, .bits = 0xC33A0000 }, // -186.0, scale group 8
        .{ .at = 144, .bits = 0xC5F80000 }, // -7936.0, scale group 9 is -128
        .{ .at = 159, .bits = 0xC5F80000 }, // -7936.0, the last element of that group
        .{ .at = 160, .bits = 0xC33A0000 }, // -186.0, scale group 10
    };
    comptime {
        assert(want.len == 12);
        for (want, 0..) |one, first| {
            assert(one.at < block_elements);
            for (want[first + 1 ..]) |other| assert(other.at != one.at); // one element per row
        }
    }
    for (want) |one| {
        try std.testing.expectEqual(one.bits, @as(u32, @bitCast(values[one.at])));
    }
}

### 5.2 `src/quant/dequantize.zig`

=====HUNK @@ -41,6 +41,7 @@
-----INSERT
        .q6_k => k_quants.dequantize_q6_k(blocks, out),
=====HUNK @@ -57,12 +58,13 @@
-----REMOVE
/// Bytes of the widest row buffer a test here needs: one block of the widest block in the table,
/// which holds a whole row of any format whose rows are one block long. Units: bytes.
const fixture_block_bytes: u32 = tensor_type_module.block_bytes_max;
    assert(fixture_block_bytes == 210); // Q6_K, the widest block of the 13
-----INSERT
/// Bytes of the widest row buffer a test here needs: one block of the widest block in the table
/// plus one byte, so the refusals can hand that format's row one byte over its price as well as
/// one byte under it. Units: bytes.
const fixture_block_bytes: u32 = tensor_type_module.block_bytes_max + 1;
    assert(fixture_block_bytes == 211); // Q6_K's 210 bytes, the widest block of the 13, plus one
=====HUNK @@ -116,23 +118,29 @@
-----REMOVE
    // One whole block of each of the six formats with no dequantizer: elements and bytes come
        .{ .kind = .q6_k, .elements = 256, .bytes = 210 },
        assert(cases.len == 6); // every format of the table with no arm in the switch above
-----INSERT

    // Q6_K: those 256 elements price 210 bytes, the widest block of the 13 and 34 more than
    // Q5_K's, so 209 of them and 211 of them are both refused for that row.
    const q6_k_short = dequantize(.q6_k, blocks[0..209], values[0..256]);
    const q6_k_long = dequantize(.q6_k, blocks[0..211], values[0..256]);
    try std.testing.expectError(error.SizeMismatch, q6_k_short);
    try std.testing.expectError(error.SizeMismatch, q6_k_long);
    // One whole block of each of the five formats with no dequantizer: elements and bytes come
        assert(cases.len == 5); // every format of the table with no arm in the switch above
=====HUNK @@ -166,12 +174,12 @@
-----REMOVE
    inline for ([_]TensorType{ .f32, .f16, .bf16, .q8_0, .q2_0, .q4_k, .q5_k }) |tensor_type| {
        try dequantize(tensor_type, &no_blocks, &no_values);
    const refused = dequantize(.q6_k, &no_blocks, &no_values);
-----INSERT
    inline for ([_]TensorType{ .f32, .f16, .bf16, .q8_0, .q2_0, .q4_k, .q5_k, .q6_k }) |kind| {
        try dequantize(kind, &no_blocks, &no_values);
    const refused = dequantize(.iq4_nl, &no_blocks, &no_values);

### 5.3 `tests/golden/dequantize_test.zig`

=====HUNK @@ -1,6 +1,6 @@
-----REMOVE
//! `q2_0.bin`, `q4_k.bin` and `q5_k.bin` is walked, its block bytes run through
-----INSERT
//! `q2_0.bin`, `q4_k.bin`, `q5_k.bin` and `q6_k.bin` are walked, their block bytes run through
=====HUNK @@ -18,6 +18,7 @@
-----INSERT
const samples_q6_k = @embedFile("quant/q6_k.bin");
=====HUNK @@ -37,7 +38,7 @@
-----REMOVE
    // The seven files, at the lengths they have on disk: a sample section is 16 header bytes plus
-----INSERT
    // The eight files, at the lengths they have on disk: a sample section is 16 header bytes plus
=====HUNK @@ -50,6 +51,9 @@
-----INSERT
    // 3360 block bytes is 16 Q6_K blocks of 210 bytes, the same 4096 elements of 16_384 value
    // bytes as the other five quantized files.
    assert(samples_q6_k.len == 39_520); // 16 + 3360 + 16384, then 16 + 3360 + 16384
=====HUNK @@ -158,10 +162,11 @@
-----REMOVE
    assert(golden.len == 7);
-----INSERT
    .{ .bytes = samples_q6_k, .kind = .q6_k, .samples = 2, .elements = 8_192 },
    assert(golden.len == 8);
=====HUNK @@ -170,7 +175,7 @@
-----REMOVE
test "all samples of the seven walked formats dequantize to the values ggml wrote, bit for bit" {
-----INSERT
test "all samples of the eight walked formats dequantize to the values ggml wrote, bit for bit" {

## 6. Steps

1. Copy the three code blocks of 5.1 into `src/quant/k_quants.zig` at the four anchors above. Do
   not edit the Q4_K or Q5_K code, and do not shorten a comment: every line is already at most 98
   columns, which `zig fmt` cannot enforce.
2. In `src/quant/dequantize.zig`, add the `.q6_k` arm to the switch (before `else`), and apply the
   three other hunks: `fixture_block_bytes` and its assert, the two new `SizeMismatch` cases in
   the size test, and the refused-format test that now uses `.iq4_nl`. Keep the empty-row loop's
   parameter as `|kind|` -- with `|tensor_type|` that line is 102 columns and `line-length` fails.
3. In `tests/golden/dequantize_test.zig`, add the `@embedFile`, the length assert, the table row,
   `assert(golden.len == 8)`, and the two comment/test-name changes.
4. `zig fmt src tests` then `zig build test --summary all`: expect
   `Build Summary: 7/7 steps succeeded` and, on the test step, `154 pass (154 total)` for the
   `k_quants` binary -- 151 before this task, plus the 3 new tests -- `9 pass` and `4 pass` for the
   other two binaries, `167/167 tests passed` in total. Read the exit code, not the
   `--listen=-` line.
5. `zig build test >"$TMPDIR/test.log" 2>&1; grep -c '^sample ' "$TMPDIR/test.log"` must print
   `0` (and the `grep` itself exits 1 at zero, which is expected). The golden walker prints one
   `sample ...` line per mismatching value: if the count is not 0, each line names the sample, the
   element index and both bit patterns, and the index alone says which of `ql`, `qh`, `scales` or
   `d` was read at the wrong offset.
6. `fitness/run.sh . "$TMPDIR/fit"`: every gate passes. Compare against the numbers in 8.
7. `fitness/run.sh` reports `mutation_score` as `track`; do not run a mutation pass yourself.

## 7. Tests

Nothing here reads the real model; the golden file is 39520 bytes of embedded bytes.

Existing tests that gain a case (no new test, new negative space):

- `src/quant/dequantize.zig`, the row-size test: `dequantize(.q6_k, blocks[0..209], values[0..256])`
  and `dequantize(.q6_k, blocks[0..211], values[0..256])` both `error.SizeMismatch` -- one byte
  under and one byte over the 210 bytes those 256 elements price. That is why `fixture_block_bytes`
  becomes `block_bytes_max + 1 == 211`; the assert on 211 pins the fixture, not the constant.
- The same file's refused-format test loses `.q6_k` (6 cases to 5, assert updated) and the
  empty-row test gains `.q6_k` while `.iq4_nl` takes over the refused case: an empty row of a
  supported format must still dequantize to nothing rather than be refused.
- `tests/golden/dequantize_test.zig`: the one `golden` table row makes the golden walk, the
  flipped-value-byte test and the flipped-block-byte test all run over `q6_k.bin`: 2 samples,
  4096 elements each, 16 blocks of 210 bytes each, compared by `@bitCast`. Flipping one byte of a
  Q6_K sample block must change at least one of the 8192 values, which is what the second test
  checks; a dequantizer that ignored `qh`, or ignored the scales, would pass a value comparison and
  still fail these.

New tests in `src/quant/k_quants.zig`:

1. `test "a Q6_K element's value names its own index: 256 different products of scale and quant"`
   -- the task's acceptance test. One 210-byte block, `d` at f16 1.0, scales 43 47 53 59 61 67 71
   73 79 83 89 97 101 103 107 109 (distinct odd primes, all >= 43) and quants 1 -2 4 -8 16 -3 6
   -12 -1 2 -4 8 -16 3 -6 12; element `16 * group + offset` decodes to
   `scales[group] * quants[(offset + group) % 16]`. It asserts, before building anything: that the
   16 quants all fit a 6-bit code once biased, that the 16 scales are distinct, odd and >= 43, and
   that the 256 products are pairwise different (a 4096-slot `seen` array indexed by the product
   itself, shifted by 2048, with `assert(product > -2048 and product < 2048)` pinning that the
   window covers them: `distinct` must come out at 256). Then the block is written from each
   element's own index -- `ql` nibble, `qh` bit pair, scale byte -- and all 256 outputs are
   compared by bit pattern against `@floatFromInt(product)`, with `out` prefilled with `unwritten`
   so an element that is never written fails as the NaN rather than as a plausible zero. This
   catches every index mistake in the function, because all 256 values differ: `ql` vs `qh`, the
   nibble-vs-byte swap, the half stride, the scale group, and the element order inside a half.
2. `test "a Q6_K block's two halves, four element groups and 16 scales stay in their own bytes"`
   -- every scale 1 and every code 0, so every element starts at `-32.0` (0xC2000000), and 10
   single-byte markers, listed in a table with a `comptime` block asserting they are 10 different
   bytes of the block and none of them one of the two `d` bytes. Each marker moves only the
   elements named beside it: bits 0-1 of `qh[0]` lift element 0 to 16.0 while 32, 64 and 96 stay
   -32.0; `qh[1]` 0x0C lifts 33 only; `qh[2]` 0x30 lifts 66 only; `qh[3]` 0xC0 lifts 99 only; the
   same three shapes 32 `qh` bytes later lift 192, 225 and (0x33 at the section's last byte,
   `qh[63]`) 159 and 223 but not 191 or 255, so an implementation that forgot the half's 32-byte
   `qh` stride reads the first half's bytes and gets 128 wrong; `ql[7]` 0x5A makes element 7
   -22.0 (low nibble 10) and element 71 -27.0 (high nibble 5), and the same `l` 64 `ql` bytes
   later, 0x55, makes 135 and 199 both -27.0, so an implementation that left out the 64-byte `ql`
   stride reads 0x5A and makes 135 -22.0; and scale byte 13 (block byte 205) is 3, which lifts
   element 208 to -96.0 and 223 to 48.0 while element 207 of group 12 and element 224 of group 14
   stay -32.0 -- the 8-byte scale stride between the halves, checked on both sides of the boundary.
   Negative space: 22 entries in the table, each element index distinct (`comptime` asserts it) and
   each pair "lifted / not lifted" so a wrong operand -- `position / 16` instead of `position`, the
   wrong `quarter` for the nibble, `2 * quarter` instead of `quarter % 2` -- changes a listed value.
3. `test "a Q6_K scale is signed and its quant code carries a bias of 32"` -- `d` at f16 2.0, every
   scale byte 0xFD and every `ql`/`qh` byte 0xFF, so every element is 2.0 * (-3) * 31 = -186.0
   (0xC33A0000). Reading a scale byte as unsigned would give 2.0 * 253 * 31 = 15686.0; dropping the
   bias would give 2.0 * (-3) * 63 = -378.0; both are named in the test's comment and neither is
   what it asserts. One `qh` byte of 0xF4 makes the four codes of position 0 be 15, 31, 63 and 63,
   so elements 0, 32, 64 and 96 are 102.0, 6.0, -186.0, -186.0 -- the two halves of the byte pair
   separated. `ql[3]` 0xF0 with `qh[3]` 0xFE gives element 3 a code of exactly 32, a quant of 0, so
   its value is the negative zero 0x80000000 -- reachable, and not equal to any unwritten slot.
   Scale byte 9 is 0x80 = -128: elements 144..159 are 2.0 * (-128) * 31 = -7936.0 while element 143
   (group 8) and 160 (group 10) stay -186.0. A scale of -128 is the int8 extreme no positive scale
   reaches.

New tests total: 3. Tests before: 164; after: 167.

## 8. Fitness risks

- `line-length` (<= 100, the tree is at 98): the three files' new lines are all <= 98 columns, but
  `zig fmt` will not wrap a long comment or a long `inline for`. The one trap is step 2.
- `function-length` (<= 70): `dequantize_q6_k` is 48 lines from its signature to its closing
  brace, and the tree's `fn_lines_max` stays at 48, which is what it already is.
- `assertion-density` (>= 2): the new function adds 2 runtime asserts and the `comptime` block adds
  9; density moves 2.24 -> 2.2376, and the test blocks' asserts are not counted.
- `no-vacuous-asserts` (must stay 0): none of the new asserts restates an assignment or a constant's
  own definition. The size-mismatch cases and the `marks`/`seen` tables carry the fixture-shape
  claims, which is where those belong. `assert(fixture_block_bytes == 211)` pins a constant derived
  from another module's `block_bytes_max`, so it fires if that changes.
- `explicit-int-sizes` (`usize_count` must not increase from 0): the marker tables use `u32`/`u16`
  indices, not `usize`; `position / 16` and `@intCast(2 * quarter)` keep the loop's `usize` inside
  the expressions.
- `no-history-comments` (must stay 0): no comment names a task id, a mutant, a factory role, a
  former name, or a `pub fn`/`pub const` declaration. Citing `ggml-common.h` and
  `dequantize_row_q6_K` by their own names is what the file already does for Q4_K and Q5_K.
- `tests-never-shrink`: 164 -> 167.
- `build`/`tests`/`format`: verified by applying this plan in a scratch copy of the tree and
  running the full `fitness/run.sh` -- every gate passed. `real-model-inspect` is unaffected: no
  CLI path changes, and `dequantize` is not on the `inspect` path.
- The one thing the golden test alone would not have caught -- a Q6_K arm that was never reached --
  is caught by the size test's `.q6_k` cases and by the walk's 8192 comparisons.

Measured on a scratch copy with this plan applied (`fitness/run.sh`, all gates pass):

```fitness-prediction
{"loc": 8335, "tests": 167, "fn_lines_max": 48, "line_length_max": 98, "assert_density": 2.2376, "asserts": 226, "functions": 119, "usize_count": 0, "vacuous_asserts": 0, "history_refs": 0, "allocation_sites": 2, "todo_count": 0}
```

Baseline of this tree, measured the same way before the change:
`loc 7986, tests 164, fn_lines_max 48, line_length_max 98, assert_density 2.24, asserts 224,
functions 118, usize_count 0, vacuous_asserts 0, history_refs 0, allocation_sites 2, todo_count 0`.
Product code added: 116 lines in `src/quant/k_quants.zig` above its first `test`, plus 17 added and
9 removed in `src/quant/dequantize.zig`; the rest of the +349 `loc` is tests.

## 9. Out of scope

- Do not touch `src/gguf/tensor_type.zig`: Q6_K's id, `block_bytes`, `row_bytes` and
  `dequantizer_exists` are already right, and the new `comptime` assert ties them to this file.
- Do not add Q6_K to `tests/golden/framing_test.zig`: its table pins the framing of the files that
  existed when it was written, and the task's acceptance asks only that the dequantize golden walk
  cover `q6_k.bin`. Its tests pass unchanged.
- Do not add a quantizer, `bench/`, a real-model CLI command, or any `quant/dequantize_tensor`
  change: reading tensor bytes is a later task.
- Do not port `ggml`'s `dequantize_row_q6_K` reference variants (`_ref`, the AVX/NEON paths), and
  do not add `@mulAdd`.
- Do not change Q4_K or Q5_K behaviour, their tests, or their comments.
- Do not run a mutation pass, and do not write a report file.
