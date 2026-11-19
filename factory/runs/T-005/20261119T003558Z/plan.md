PLAN

## 1. Goal

Add `src/gguf/tensor_info.zig`: one GGUF tensor info (`docs/GGUF.md`, "Layout" — name, dimension
count, dimensions, type id, offset), parsed through the existing `Cursor` and validated in file
order, plus the two arithmetic helpers T-008 onward need (`element_count`, `byte_count`) and
`data_start`, which says where the data section begins after the last tensor info.

## 2. Assumptions

- `alignment` is a **precondition** of `parse` and `data_start`, not input to validate here. T-007
  reads `general.alignment` from metadata and rejects anything that is not a power of two in
  1..4096 before calling either. Both functions assert `alignment > 0` (a zero alignment divides by
  zero in the `%` below). The task says nothing about validating it; adding a `general.alignment`
  read or an `error.InvalidAlignment` here is out of scope.
- The struct field list and the public API are exactly the task's; nothing else is public except
  the two limits named below.
- `byte_count` measures the tensor's bytes with **no** inter-tensor padding: `docs/GGUF.md` pads
  each tensor to the alignment, and adding that padding is T-009's job.
- A tensor with `dimensions[0] == 0` is only reachable from a hand-built struct (`parse` refuses
  it). `row_bytes` accepts 0 (0 is a multiple of every block size), so `byte_count` returns 0 for
  it; `element_count` asserts it away. Do not add a guard for it.
- `element_count_max` is a new public limit (the task does not name one, but TigerStyle's "put a
  limit on everything" and `element_count`'s unchecked `u64` multiply require it). It reuses
  `error.TooManyElements`, already declared by `cursor.zig`, rather than a new error tag.

## 3. Files

- `src/gguf/tensor_info.zig` (new, ~740 lines incl. tests): the struct, `parse`, `read_dimensions`
  (private), `element_count`, `byte_count`, `data_start`, four test helpers, 13 tests.
- `src/main.zig` (2 lines): append the reachability block so the new file's tests compile —

  ```zig
  test {
      _ = @import("gguf/tensor_info.zig");
  }
  ```

Nothing else changes. `src/gguf/cursor.zig`, `tensor_type.zig`, `metadata.zig`, `header.zig`,
`build.zig` are read-only inputs.

## 4. Design

Imports and aliases (same shape as `metadata.zig`):

```zig
const std = @import("std");
const assert = std.debug.assert;

const gguf_cursor = @import("cursor.zig");
const gguf_tensor_type = @import("tensor_type.zig");

const Cursor = gguf_cursor.Cursor;
const TensorType = gguf_tensor_type.TensorType;
const row_bytes = gguf_tensor_type.row_bytes;
```

### Constants (every reader named)

| name | value | units | read by |
|---|---|---|---|
| `dimension_count_max` (pub) | `4` | dimensions | `parse`'s upper guard; `element_count`'s upper precondition assert; comptime pairing below |
| `info_dimensions_len` (private) | `4` | dimensions | `TensorInfo.dimensions`, `read_dimensions`' return type, `parse`'s spare-slot assert, comptime pairing |
| `element_count_max` (pub) | `1 << 45` = 35_184_372_088_832 | elements | `read_dimensions`' product cap; comptime proofs below |

`element_count_max` is 687x the model's largest tensor (`per_layer_token_embd.weight`
[160, 320001536] = 51_200_245_760 elements) and is what makes `element_count`'s unchecked multiply
safe. `info_dimensions_len` is not inert: it is the array length in the struct and in
`read_dimensions`' return type, so `dimension_count_max == info_dimensions_len` is the assert that
makes "a count of 5 is refused before it indexes anything" true rather than lucky.

Container-scope proofs (write as `comptime { assert(...); }`, per the lessons):

```zig
comptime {
    assert(dimension_count_max == info_dimensions_len);
    assert(element_count_max > 160 * 320_001_536);
    assert(element_count_max % gguf_tensor_type.block_elements_max == 0);
    assert(element_count_max <= gguf_tensor_type.row_elements_max);
    assert(element_count_max > std.math.maxInt(u64) / element_count_max);
}
```

Each is fireable: raising `dimension_count_max` to 5 breaks the first (measured: it kills the
build); the model's largest tensor growing past the limit breaks the second; a new quant type with
more than 256 elements per block breaks the third; raising `element_count_max` past
`row_elements_max` breaks the fourth (it is the fact that makes "`byte_count` sees
`TooManyElements` only for a hand-built info" true); and the fifth is why `byte_count` still needs
its own overflow guard.

### Struct

```zig
pub const TensorInfo = struct {
    name: []const u8,
    dimensions: [info_dimensions_len]u64,
    dimension_count: u8,
    tensor_type: TensorType,
    offset: u64,
};
```

Contract, and the reason for the spare-slot asserts: the slots the file did not declare hold **1**,
never 0 and never leftover bytes. `dimensions[0]` is the row (fastest-varying) dimension. `name`
aliases the caller's buffer (`read_string` copies nothing). `offset` is relative to the start of
the data section and is a multiple of the `alignment` that was passed in.

### `parse`

```zig
pub fn parse(cursor: *Cursor, alignment: u32) !TensorInfo
```

Order is `docs/GGUF.md`'s field order, and the guards run in that order so the reported error is
the first broken field:

```zig
    assert(alignment > 0); // Precondition, checked by T-007's caller, never by the cursor.
    const before: u64 = cursor.position;
    errdefer {
        assert(cursor.position >= before); // The cursor moves forward only.
        cursor.position = before;
    }

    const name = try cursor.read_string();
    const dimension_count: u32 = try cursor.read_u32();
    if (dimension_count < 1 or dimension_count > dimension_count_max) {
        return error.InvalidDimensionCount;
    }
    const dimensions = try read_dimensions(cursor, @intCast(dimension_count));
    const type_id: u32 = try cursor.read_u32();
    const tensor_type: TensorType = try gguf_tensor_type.from_u32(type_id);
    const offset: u64 = try cursor.read_u64();
    if (offset % alignment != 0) return error.MisalignedTensor;

    const info: TensorInfo = .{
        .name = name,
        .dimensions = dimensions,
        .dimension_count = @intCast(dimension_count),
        .tensor_type = tensor_type,
        .offset = offset,
    };
    const info_size: u64 = 8 + name.len + 4 + 8 * dimension_count + 4 + 8;
    assert(cursor.position == before + info_size);
    if (info.dimension_count < info_dimensions_len) {
        assert(info.dimensions[info.dimension_count] == 1); // the contract, first spare slot
    }
    return info;
```

- `error.InvalidDimensionCount` is checked **before any dimension is read**. The `errdefer` makes
  the rewind one mechanism for the cursor's errors *and* these validation errors, which is what
  makes the "consumes nothing" tests pass for all five validation errors. (Verified: deleting the
  `errdefer` fails them.)
- Keep `parse` at or under 45 lines (the current tree's `fn_lines_max` is 45 and `parse` *is* it):
  the dimension loop lives in `read_dimensions`, not here.
- The `info_size` sum is 8 (name length) + `name.len` + 4 (count) + 8 per dimension + 4 (type id)
  + 8 (offset). Drop the `name.len` term and this assert fires on the first successful parse — that
  is the mutant that was measured.

### `read_dimensions` (private)

```zig
fn read_dimensions(cursor: *Cursor, dimension_count: u8) ![info_dimensions_len]u64
```

```zig
    assert(dimension_count >= 1); // Precondition: `parse` refuses a count of 0 first.
    assert(dimension_count <= info_dimensions_len); // Paired: a count of 5 would index past the end.

    var dimensions: [info_dimensions_len]u64 = @splat(1);
    var product: u64 = 1; // every dimension is >= 1, so the product never shrinks
    for (0..dimension_count) |index| {
        const dimension: u64 = try cursor.read_u64();
        if (dimension == 0) return error.ZeroDimension; // before the offset, in file order
        if (dimension > element_count_max / product) return error.TooManyElements;
        product *= dimension;
        dimensions[index] = dimension;
    }
    for (dimensions[0..dimension_count]) |dimension| assert(dimension >= 1);
    return dimensions;
```

- The cap is a **division before the multiply** (never after), so no arithmetic here can overflow,
  and it caps the *product*, not one dimension: `{element_count_max/2 + 1, 2}` is refused although
  each dimension is under every single-dimension limit. (Verified: capping each dimension instead
  of the product survives nothing — it fails that case.)
- `@splat(1)` establishes the contract. Changing it to `@splat(0)` fires the postcondition loop
  here and `element_count`'s precondition loop (measured: it crashes the tests).
- The postcondition loop is `dimensions[0..dimension_count]`, so it is not a restatement of the
  guard a few lines above: it also covers slots the loop never touched.

### `element_count`

```zig
pub fn element_count(info: *const TensorInfo) u64
```

Asserts `info.dimension_count >= 1` and `<= dimension_count_max`, then `dimension >= 1` for each
of the four slots; then

```zig
    const product: u64 = info.dimensions[0] * info.dimensions[1] *
        info.dimensions[2] * info.dimensions[3];
    var declared: u64 = 1;
    for (0..info.dimension_count) |index| declared *= info.dimensions[index];
    assert(declared == product);
    return product;
```

The multiply deliberately ignores `dimension_count`; the `declared == product` assert is what pays
for that: the two agree only because the undeclared slots hold 1. No overflow check here — that is
`read_dimensions`' cap, and the comptime proof in §4 is what says the cap fits.

### `byte_count`

```zig
pub fn byte_count(info: *const TensorInfo) !u64
```

```zig
    assert(info.dimension_count >= 1); // Precondition: dimensions[0] exists.
    const row: u64 = try row_bytes(info.tensor_type, info.dimensions[0]);
    var bytes: u64 = row;
    for (info.dimensions[1..]) |factor| {
        assert(factor >= 1); // Precondition: a zero factor would divide by zero below.
        if (bytes > std.math.maxInt(u64) / factor) return error.Overflow;
        bytes *= factor;
    }
    assert(bytes >= row); // Postcondition: the factors are >= 1, never 0.
    return bytes;
```

The row is priced **first** and the product is guarded one factor at a time (division form, so the
guard cannot itself overflow). Order matters and is tested: `{row_elements_max + 1,
element_count_max, 1, 1}` must give `TooManyElements`, not `Overflow`, and `{255,
element_count_max, 1, 1}` must give `NotBlockAligned`, not `Overflow`. (Verified: multiplying the
dimensions first and pricing the row second fails both.)

### `data_start`

```zig
pub fn data_start(position: u64, alignment: u32) u64
```

```zig
    assert(alignment > 0); // Precondition: the same one `parse` has.
    assert(position <= std.math.maxInt(u64) - @as(u64, alignment)); // rounding up cannot overflow
    const remainder: u64 = position % alignment;
    const padding: u64 = if (remainder == 0) 0 else @as(u64, alignment) - remainder;
    const aligned: u64 = position + padding;
    assert(aligned >= position); // Postcondition: rounding up never moves an offset backwards.
    assert(aligned - position < alignment); // Paired: the nearest multiple, not the next one.
    assert(aligned % alignment == 0); // And it is a multiple at all.
    return aligned;
```

`@as(u64, alignment)` is required: `std.math.maxInt(u64) - alignment` with a bare `u32` coerces the
whole expression to `u32` and fails to compile in Zig 0.17.

### Test helpers (private, all four carry a precondition assert plus a paired byte assert)

Byte-level writing goes through `std.mem.writeInt`, which needs a compile-time-width array: from a
runtime-length slice, `target[a..a + 4]` will not coerce — write into a `var id_bytes: [4]u8` and
`@memcpy` it. (Measured: `std.mem.writeInt(u32, target[a..][0..4], ...)` from a slice is a compile
error in Zig 0.17 when the slice length is runtime.)

```zig
fn write_info_head(target: []u8, name: []const u8, dimension_count: u32) u64   // -> 12 + name.len
fn write_dimensions(target: []u8, dimensions: []const u64) u64                  // -> dimensions.len * 8
fn write_info_tail(target: []u8, type_id: u32, offset: u64) void                // 12 bytes
fn write_info(target: []u8, name: []const u8, dimensions: []const u64, type_id: u32, offset: u64) u64
```

`write_info` composes the other three (count taken from `dimensions.len`) and returns the total;
each helper asserts its own precondition on `target.len` and then pins the first byte it wrote
against the value it was given (`target[body] == @as(u8, @truncate(type_id))` in `write_info` is
what catches a caller skipping the name prefix). Sizes the tests rely on, for a one-byte name
`"k"`: 1 dim = 33 bytes, 2 dims = 41, 3 dims = 49, 4 dims = 57; head = 13 for `"k"`.
