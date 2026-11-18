VERDICT: APPROVE

## 1. Plan conformance

Diff is exactly two files: `src/gguf/metadata.zig` (new, 607 lines) and `src/main.zig` (+4).
`src/gguf/metadata.zig` is **byte-identical to plan §5** (`diff` against the plan's code block is
empty), and the declaration order follows step 1. All six steps ran; §9's exclusions hold: no
section loop, no element decoding, no `ArrayList`, the only allocation in the file is the limit
test's `std.testing.allocator` paired with `defer free` (:499-500). Nothing outside the plan was
added — no scope creep.

The one reported deviation is correct: `src/main.zig` has one `test {}` block per area file, so the
new import went into a third block (:29-31) rather than merged into another. Same effect, matches
the surrounding shape. `zig build run` prints `app: nothing built yet`, i.e. `main` unchanged.

The public API is the task's: `ValueType` with the 13 ids of `docs/GGUF.md:37-51`, `Value` union,
`Array{element_type, count, bytes}` undecoded, `Entry`, `parse_entry`, `error.InvalidValueType`,
`error.NestedArray`, `error.ArrayTooLong` at `1 << 24`. Every acceptance item in the task has a
test: every scalar type, a string, an array of u32 and of strings with `count` and exact `bytes`,
position after every entry, unknown id, nested array, truncation inside a string array.

## 2. Correctness (read the code, not the gates)

- **Tables match the spec.** `type_from_id`'s 13 cases and `parse_array`'s width table
  (`1/1/2/2/4/4/4/1/-/-/8/8/8`) match `docs/GGUF.md` id for id. Refusing an array as an element
  type matches the reference reader (`gguf.cpp` throws on a nested array), and `u32` element type +
  `u64` count is the v3 layout.
- **Arithmetic traced by hand.** Scalar test: key `"k"` → `read_string` 0..9, type id 9..13, value
  at 13 → position 14; next entry 14..22 prefix, key 22..23, id 23..27, i8 at 27 → 28; and so on
  to 186 with `bytes[186] = 0x2a` unconsumed. All eleven asserted offsets are right, and the
  `comptime { assert(bytes.len == 187); }` pins the literal independently of the reads.
- **Truncation grid is real, not decorative.** I walked each of the 11 lengths (18, 21, 22, 29, 30,
  37, 38, 46, 48, 56, 59) through `parse_array`: each one lands on a specific short read (element
  id, count, an element prefix, an element payload), and the fixed-size trio (27, 39, 43) hits the
  count read and the `skip(16)`. The offset-6 case rewinds to 6, not 0, which is what T-007 needs.
- **Guards precede the arithmetic.** `count > array_count_max` is checked before `count * width`
  (max `2^24 × 8 = 2^27`, no overflow) and before the walk; the walk is the only loop and is bounded
  by `array_count_max` and, per element, by the cursor's `string_length_max`. `errdefer` makes the
  entry all-or-nothing for the metadata errors and the cursor's alike. The minimum-entry-length
  postcondition (13) is exactly the shortest entry that can parse, so it cannot fire on valid input.
- `switch` over ids instead of `@enumFromInt` is right for Zig 0.17 (no checked int→enum; an
  out-of-range tag read would be UB), so corrupt input is an error and never an assertion.

**Mutation evidence** (scratch copy in `$TMPDIR`, `zig build test` per mutant; 25 planted, 19
killed): wrong width `uint16/int16 → 3` **killed**; `bool → 2` **killed**; `skip(count+width)`
**killed**; `count` read as `u32` and element id as `u64` **killed**; limit made exclusive (`>=`)
**killed**; limit removed **killed**; limit moved after the walk / after the slice **killed**;
`errdefer` rewind removed **killed**; rewind to 0 instead of `before` **killed**; nested-array
refusal removed **killed**; `bytes` extended over the header **killed**; string walk replaced by
`skip` **killed**; walk to end-of-buffer instead of `count` **killed**; id 12 dropped **killed**;
wrong union variant (`int8 → .uint8`) **killed**; `float64` read as `f32` **killed**. So the
limits, the width table, the offsets, the rewind and the error kinds are genuinely pinned. The
six survivors are listed below; three are assert-only weakenings (no behaviour change) and two are
the low-impact gaps in nit 3 and nit 4.

## 3. TigerStyle

Bounds are named constants (`array_count_max`, `value_type_id_max`, `element_size_bytes_max`,
`entry_size_min_bytes`) with units last; explicit int widths throughout (`usize_count` still 0);
no recursion (nesting is refused rather than recursed into); errors, not asserts, for corrupt
input; public API at the top, helpers below, tests last; comments are sentences about *why*. The
load-bearing asserts are the right ones: `@backingInt(value_type) == id` ties the id switch to the
enum's tags (kills a swapped id), `activeTag(value) == value_type` ties the value switch to the
union (kills a wrong variant), and the comptime loop ties `ValueType`'s names to `Value`'s fields.
Tests cover the negative space hard: unknown ids at 4 magnitudes, unknown element ids, nesting,
count above and exactly at the limit, truncation at every field boundary of both array kinds,
non-canonical bool, over-long string element, and entries that do not start at offset 0.

## Nits (non-blocking)

1. `src/gguf/metadata.zig:65` — `array_header_size_bytes` is declared and documented but
   referenced nowhere (the parser reads the header through the cursor; the tests hard-code 12).
   Delete it, or use it in an assert about where `first` sits relative to the array header.
2. `src/gguf/metadata.zig:231-233` — three asserts restate the two lines above them: `bytes.len ==
   cursor.position - first` and `bytes.ptr == cursor.bytes.ptr + first` follow from
   `bytes = cursor.bytes[first..cursor.position]`, and `count <= array_count_max` restates the
   guard at :206. None can ever fail. The independent one is :234 (`bytes.len == count * width`);
   the properties themselves are pinned properly by the tests (`buffer + 28`, the literal element
   bytes). Replace the two tautologies with something independent — e.g. assert `first` equals the
   entry head plus the array header, computed from `key.len` — or drop them.
3. `src/gguf/metadata.zig:456-469` — the test says nesting is refused "whatever its count says",
   but both cases hand the cursor a complete 8-byte count, so moving the `NestedArray` check after
   `read_u64` **survives** my mutation run. Add a case whose buffer stops right after the element
   type id (21 bytes for key `"k"`): `NestedArray`, not `Truncated`.
4. `src/gguf/metadata.zig:586,593` — the comment claims bool array elements are not validated, but
   the buffer is `@splat(0)`, so an implementation that validated them (`read_bool` per element)
   also passes (survives). Fill that buffer with `0xff` instead.
5. Comment accuracy — `src/gguf/metadata.zig:10` and `:387` say a string array costs "twelve bytes
   of parsing": true for fixed-size elements (one `skip`), but a string array costs one length read
   per element (~2 MB of reads for the 248,320-token array; still trivial, just not twelve bytes).
   And `:268`'s comment says "the low byte of the length is 0" while the assert compares against
   `@truncate(length)`, which is 1 for `string_length_max + 1`.
