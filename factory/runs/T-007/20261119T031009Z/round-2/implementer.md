# T-007 round 2 — implementer

## Summary

Round 1's implementation stands unchanged; round 2 adds the two test cases the evaluation named,
each aimed at one surviving mutant. Nothing in `parse`, `read_alignment`, `check_data`,
`find_*`, `tensor_data` or `deinit` was touched — the feedback traced that arithmetic and called
it right, and both survivors were missing inputs, not wrong code.

81 tests pass (was 80); all fitness gates pass.

## Files changed

- `src/gguf/file.zig` (+74 lines, tests only):
  - New test **"the two arrays are sized by their own header counts, whichever count is larger"**
    with its derived byte-map constants (`many_entry_bytes` 17, `many_info_bytes` 34,
    `many_infos_end` 143, `many_data_bytes` 98). `Builder.init(&buffer, 3, 1)`: 1 entry, 3
    Q8_0 tensors of 32 elements at offsets 0/32/64, so `tensor_count > metadata_count` — the
    direction no round-1 fixture covered. Asserts `entries.len == 1`, `tensors.len == 3`, the
    single entry's key/value, `data_start` by the residue rule (143 → 160), and each tensor's own
    34 bytes both by content (`data[offset..offset+34]`) and by pointer
    (`bytes.ptr + data_start + offset`). The third tensor's bytes end on the file's last byte, so
    the bound is past the end, not at it. No patched fields, therefore no new byte maps.
  - One more clone in **"tensor_data re-checks the bounds of a hand-built info"**: `bias` with
    `dimensions[0] = 96, dimension_count = 1` → three Q8_0 blocks, `byte_count` asserted to be
    102, `> capacity` (68 left after offset 288) and `<= acceptance_data_bytes` (356), expecting
    `error.TensorOutOfBounds`.
- No other file changed (`git status`: `M src/gguf/file.zig` only).

## Deviations from the plan

None new. The plan's 14 tests, aliases, guard orders, constants and asserts are as §4 has them;
the added test is required by the round-1 feedback and is outside the plan's list of 14. All
numbers in the new fixture are derived from field widths (`24 + many_entry_bytes +
3 * many_info_bytes`) and pinned twice over — `comptime { assert(many_infos_end % 32 == 15); }`
and the runtime `assert(builder.position == many_infos_end)` — never from mental arithmetic.

## Feedback addressed

1. **`tensor_data`'s capacity bound (file.zig:210) pinned by no test.** Added the
   `fits_buffer` clone above. Verified in a scratch copy: mutating that line to
   `const capacity: u64 = length;` now dies —
   `panic: index out of bounds: index 678, len 644`, "80/81 tests passed (1 crashed)". Against
   the committed file the same case passes.
2. **"Sized by the header's counts" pinned one direction only.** Added the 1-entry/3-tensor
   fixture. Verified in a scratch copy: with
   `alloc(TensorInfo, smaller)` where `smaller = @min(header.tensor_count, header.metadata_count)`
   the new test fails on `tensors.len`; both round-1 mutants of that pair still die in the older
   fixtures, so both directions are now covered.
3. **Nits — deliberately not acted on** (the feedback files them "for the retro, not for a revise
   round", and acting on each would break plan conformance or a gate):
   - The six tautological asserts (§4-mandated, `:123`, `:142`/`:143`, `:215`,
     `:229`/`:230`) stay. Deleting any lowers `assert_density` (2.604 now, gate floor 2.5), and
     replacing them with independent postconditions is a plan edit the evaluator assigned to the
     retro.
   - `tensor_data`'s alignment precondition is still an `assert`, not `error.MisalignedTensor`;
     §4 states it as an assert and only that version was measured. If round 3 wants it as an
     error, it needs a plan line and a test, not a unilateral change.
   - "Exactly two allocations" is still unpinned by a counting allocator; the feedback called it
     a missing claim, not a defect. Skipped — a counting allocator wrapper is more code than the
     claim is worth this round.

## Fitness

`zig build`, `zig build test` (81/81), `zig fmt --check`, and `/home/erik/factory/fitness/run.sh`
all green: build 1, tests 1, format 1, fn_lines_max 40 (≤ 45), line_length_max 98 (≤ 100),
assert_density 2.604 (≥ 2.5), recursive_fns 0, dependencies 0, parse_errors 0, tests 81
(no_decrease from 65), usize_count 0 (no_increase), todo_count 0, loc 3535. No line over 98
columns; zero `usize` tokens. No test deleted, weakened or guarded out; no dependency added.

## Concerns

- `tensor_data`'s alignment-precondition assert is the one place in this file where a hand-built
  `File` can panic rather than error (also with `alignment == 0`, a division by zero), next to the
  module doc's "corrupt input is an error, never an assertion". Round 1 measured this assert as
  killable only by dropping it, so it is not a correctness hole for parsed files; it becomes one
  the moment a later task hands `tensor_data` a hand-assembled `File`. Wants a plan decision:
  `error.MisalignedTensor` plus a test, or a doc comment saying a hand-built `File` must obey
  `parse`'s rules.
- The new counts fixture keeps `tensor_count` (3) and `metadata_count` (1) far apart so the
  `@min` mutant shows up as a length mismatch; a mutant that sized one array by the *other*
  array's count alone was already killed by round 1's fixtures, and still is.
