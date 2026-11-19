# T-005 implementer, round 1

## Summary

Added the tensor-info layer the plan describes: `src/gguf/tensor_info.zig` with `TensorInfo`,
`parse`, `element_count`, `byte_count`, and `data_start`, plus the four test helpers the plan's
§4 code uses (`write_info_head`, `write_dimensions`, `write_info_tail`, `write_info`). One line
in `src/main.zig` so the new file's tests are compiled.

- `parse` reads the five fields in file order and validates each as it is read: a dimension count
  outside 1..4 is refused before any dimension byte is read, a zero dimension before the type id
  and the offset, the offset's alignment last. `alignment` is a precondition (`assert`), not a
  corruption case.
- All-or-nothing comes from one `errdefer` that rewinds `cursor.position` to where `parse` found
  it, so a cursor error and a validation error rewind the same way. Postconditions inside `parse`:
  the position advanced by exactly the info's size, and the first spare dimension slot holds 1.
- `read_dimensions` fills the four-slot array with `@splat(1)` before reading, rejects a zero
  dimension, and caps the running **product** with `dimension > element_count_max / product` —
  one division before each multiply, so nothing here can wrap. `element_count_max` is `1 << 45`,
  the same ceiling as `tensor_type.row_elements_max`, and that equality is a comptime assert.
- `element_count` multiplies the four slots unchecked (the parse-time cap plus the spare-slot
  contract is what makes that safe) and asserts the declared product equals the whole-array one.
- `byte_count` prices the row through `tensor_type.row_bytes` **first**, then multiplies the
  remaining dimensions one guarded factor at a time; the guard is the division form, so the
  guard itself cannot overflow.
- `data_start` rounds up to the nearest multiple of the alignment, and asserts the precondition
  that keeps `position + padding` from wrapping (`position <= maxInt(u64) - alignment`), the
  rounding-up postcondition, and that it is the *nearest* multiple, not the next one.

13 test declarations, matching the plan's list; suite grew 42 → 56.

## Files changed

- `src/gguf/tensor_info.zig` (new, 669 lines): 5 public items, 2 private functions
  (`read_dimensions`), 4 test helpers, 13 tests, 1 comptime invariant block.
- `src/main.zig`: added `test { _ = @import("gguf/tensor_info.zig"); }`.

Nothing else. No new error values beyond the plan's four (`InvalidDimensionCount`,
`ZeroDimension`, `MisalignedTensor`, `Overflow`; `UnsupportedTensorType`, `Truncated`,
`TooManyElements`, `NotBlockAligned` come from `tensor_type.zig` and `cursor.zig`).

## Deviations from the plan

Three of the plan's own test cases were arithmetically wrong; I implemented the closest correct
thing and am flagging each, because they are plan bugs the next round's plan should not repeat.

1. **The `byte_count` overflow factor.** The plan used `493_297` as the factor that pushes a
   `Q8_0` row of `element_count_max` past `maxInt(u64)`. It does not: `row = 37_383_395_344_384`
   and `maxInt(u64) / row = 493_447`, so `493_297` fits and the expected `Overflow` never
   happens (the test failed). Replaced with the boundary pair `493_447` (fits, asserted equal to
   `row * 493_447`) and `493_448` (`Overflow`), which pins the guard to the boundary instead of
   to "big". The third case, factors `{element_count_max, 4, 493_448}`, still shows the guard
   running per factor rather than on a pre-formed product.
2. **`element_count`'s "same four values, only the count differs" infos.** As written those infos
   held non-`1` values in the undeclared slots, which breaks the very contract the function
   asserts, so calling it panics (`assert(declared == product)` fires) rather than returning the
   expected product. The infos now hold `1` in every slot their count does not declare, and the
   comment says that an info holding `0` or a leftover byte there trips the precondition assert
   instead of returning a wrong number.
3. **`data_start`'s residue loop.** The plan expected every position in `4096..4111` to round to
   `4096`; rounding *up* sends the fifteen non-zero residues to `4112`. Expectations corrected
   (`4096` only for residue 0), and the assertion still distinguishes rounding up from rounding
   down or to nearest.

Smaller ones, all in the plan's favour:

4. The plan's test-helper signatures passed `.type_id` / `.offset` struct fields; they take plain
   `u32`/`u64` so the tests can write an unsupported id (2, 3, 43, `maxInt(u32)`) and a
   misaligned offset (7, 33, 1) without a cast at every call site. Parameter names are otherwise
   the plan's (`target`, `name`, `dimensions`, `type_id`, `offset`).
5. `write_dimensions` writes through a `[8]u8` temporary instead of `std.mem.writeInt` into
   `target[written..written + 8]`: at a runtime offset the slice is not a fixed-size array, so the
   plan's line does not compile in Zig 0.17. `write_info_head`/`write_info_tail` keep the plan's
   direct form (`target[0..8]`) because their offsets are comptime-known.
6. The plan's single "byte count overflows / bad row" test is split into two
   (`"byte_count prices the row first…"` and `"byte_count guards each factor…"`), both with the
   plan's cases. Declaration count is still 13.
7. `dimension_count_max` and `info_dimensions_len` are both `4` and comptime-equal, as the plan
   specifies; `info_dimensions_len` backs the array type and the `read_dimensions` precondition,
   so neither constant is inert.

Verified the tests are load-bearing, not decorative, by mutating the file in place and re-running
`zig build test` (each mutant restored immediately; the file is clean — `diff` against the
pre-mutation copy reports no change). All 10 mutants were killed: dropping the `errdefer` rewind;
`@splat(0)` instead of `@splat(1)`; capping each dimension instead of the product; multiplying the
dimensions before pricing the row; dropping `name.len` from the consumed-size assert; moving the
dimension-count guard after the reads; checking the offset before the type id; `data_start`
padding by `alignment - remainder` even at remainder 0; removing the zero-dimension guard;
removing the `byte_count` factor guard.

## Fitness

`zig build` ok, `zig build test` ok (56 tests), `zig fmt src build.zig` clean, and
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` reports **all gates pass**:

| gate | value | threshold |
|---|---|---|
| build_ok | 1 | == 1 |
| test_ok | 1 | == 1 |
| fmt_ok | 1 | == 1 |
| fn_lines_max | 40 | <= 50 |
| line_length_max | 98 | <= 100 |
| assert_density | 2.903 | >= 2.2 |
| recursive_fns | 0 | <= 0 |
| dependencies | 0 | <= 0 |
| parse_errors | 0 | <= 0 |
| tests | 56 | no_decrease (42) |
| usize_count | 0 | no_increase (0) |
| todo_count | 0 | no_increase (0) |
| loc | 2199 | track |

## Concerns

- **`alignment == 0` is a panic, not an error.** Both `parse` and `data_start` `assert` it, per
  the plan. T-007 must refuse a zero/non-power-of-two `general.alignment` before calling; if it
  does not, a corrupt file crashes the process instead of reporting corruption. The module
  comment says this in as many words, and nothing here enforces the caller's half.
- **`error.Overflow` is shared with `tensor_type.row_bytes`.** One error value for "the row times
  the factors does not fit a u64" and "the row itself does not fit"; the acceptance asks for one
  error value, so this is deliberate, but an error message printed from it will not say which.
- **`element_count_max` lives here and equals `tensor_type.row_elements_max`.** Two names for one
  ceiling in two files; the comptime assert (`element_count_max <= row_elements_max`) keeps them
  from drifting apart silently, but if T-009 needs a limit on *bytes* rather than elements, it
  will need its own constant and this one will not be enough.
- **`byte_count` excludes inter-tensor padding**, as the plan says; `docs/GGUF.md` pads every
  tensor to the alignment. A sum of `byte_count`s will be smaller than the data section of a real
  file until T-009 adds the padding. Worth remembering when the layout check is built.
- `parse` rewinds to the start of the failed info, so a caller cannot learn how far into the info
  the file got. That is the contract the plan chose (and what the truncation tests pin), but it
  means the "bad tensor info at offset N" message T-007 wants has to carry N itself.
