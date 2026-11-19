# T-006 round 1 — implementer report

## Summary

Added `src/gguf/builder.zig`: an allocation-free GGUF writer (`pub const Builder`) that builds a
complete small GGUF file inside a caller-provided `[]u8` and returns `error.BufferFull` when the
buffer runs out. Implemented exactly the plan's §4.1/§4.3 design: `put`, `put_int`, `put_string`,
`put_entry_head`, `put_zeros` (private), and `init`, `add_u32`, `add_string`, `add_string_array`,
`add_tensor`, `finish` (public), with the comptime block (field widths against
`header.header_size_bytes`, `zeros_chunk_bytes > 0`) and the module asserts the plan names. All
eight tests of §7 are in the file, plus the `example_data` / `build_example` helpers and the
example constants; `src/main.zig` got the one `test { _ = @import("gguf/builder.zig"); }` block so
the file's tests are compiled. Nothing else changed — no `build.zig`, no other `src/gguf/*.zig`,
no `tests/`, no `bench/`, no golden files, no allocation, no new value types.

Tests are the acceptance round-trip (3 metadata entries, one a string array, 2 tensors, through
`header.parse`, three `metadata.parse_entry`, two `tensor_info.parse`, with `byte_count` 288/68 and
the data section starting at 288 = a multiple of 32), the raw little-endian byte-offset test, the
nearest-multiple alignment loop (1…4096, incl. two zero-padding cases), `error.BufferFull` at
*every* length 0…643 with the byte past the caller's view still the fill pattern, the refused-write
cursor test, the empty string array, the empty file, and the too-small-header test.

## Files changed

- `src/gguf/builder.zig` (new, 508 lines: 226 up to the end of `Builder`, 282 test helpers/tests)
- `src/main.zig` (one added `test { _ = @import("gguf/builder.zig"); }` block)

## Deviations from the plan

- `build_example` passes `example_tensor_count` / `example_metadata_count` to `Builder.init`
  instead of the plan's literals `2, 3`, and calls `finish(alignment, data)` instead of
  `finish(example_alignment, data)`. The plan declared both counts and the `alignment` parameter;
  with the literals they were inert (dead code per the "nothing declared may be inert" rule). No
  behaviour change: the values are the same.
- Where the plan wrote `expectEqual(example_file_bytes, file.len)` etc., I wrote
  `@as(u64, file.len)`: `std.testing.expectEqual` takes both operands at one peer type, and
  `file.len` is `usize`. Casts only, no assertion weakened.
- Comments were worded to keep every line ≤ 98 columns (`awk 'length($0)>98'` prints nothing for
  `src/**`); `zig fmt` never wraps. This is why `loc` is 2725 rather than the plan's predicted
  2757. Every other predicted metric matched the plan exactly.

## Feedback addressed

Not applicable — round 1, no feedback file.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**.

| gate | value | threshold |
|---|---|---|
| build | 1 | == 1 |
| tests | 1 (65 tests) | == 1 |
| format | 1 | == 1 |
| function-length | 40 | <= 45 |
| line-length | 98 | <= 100 |
| assertion-density | 2.738095238095238 | >= 2.2 |
| no-recursion | 0 | <= 0 |
| zero-dependencies | 0 | <= 0 |
| parse-errors | 0 | <= 0 |
| tests-never-shrink | 65 (was 56) | no_decrease |
| usize_count / todo_count | 0 / 0 | no_increase (advisory) |

`zig build`, `zig build test`, `zig fmt --check src build.zig` all clean from a cold cache
(`.zig-cache`/`zig-out` removed first).

Mutation spot-checks, run in a scratch copy (`$TMPDIR/mut`), each verified to make
`zig build test` exit 1: endianness flipped to `.big`; `>=` instead of `>` in `put`'s fit check
(refuses an exact fit); dimension count written as `u64`; array count written before the element
id; `finish` returning `self.buffer` instead of the used prefix; the header's two counts swapped;
`put` advancing the cursor on a refused write; `put_zeros` moving the cursor instead of writing
zeros; padding a full `alignment` when already aligned; `offset` as `u32`; string length prefix as
`u32`; dimensions written before the name; copying the bytes that fit before the fit check;
tensor type id +1; `version_supported + 1`.

## Concerns

- The precondition asserts in `init` (count maxima), `put_entry_head` (ordering, entry bound),
  `add_tensor` (dimension range, entries-before-infos) and `finish` (count equality) abort the
  process, so no test observes them — the plan §7.10 states this and forbids a death-test harness
  or converting them to errors. Deleting any one of them leaves all 65 tests green; that is
  expected, not a gap to "fix" here.
- `example_file_bytes` (644) and the byte offsets in the endianness test are pinned to the example
  keys/values. Any future change to those literals (e.g. T-007 reusing the helper) requires
  recomputing that offset table; the sizes are derived in the constants' comments to make that
  cheap.
- The builder has no product caller yet; per the plan it is product code exercised only by tests
  until T-007/T-009 need it.
