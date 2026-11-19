# T-007 round 1 — evaluation

VERDICT: REVISE

Plan conformance is complete (only `src/gguf/file.zig` + the one `src/main.zig` test import;
all 14 plan tests present; the aliases, guard orders, constants and byte maps are as §4 has
them; the three documented deviations are improvements). I traced the arithmetic
(`capacity = length - data_start`, `offset > capacity` before the subtraction,
`size > capacity - offset`, `first = data_start + offset`) and it is right, and 38 of 40
mutants I ran in a scratch copy die. Two survive; the first is a hole in the very property the
test claims.

1. **`src/gguf/file.zig:210` pinned by no test — the surviving mutant turns the documented
   error into a panic.** Mutating `tensor_data`'s bound from
   `const capacity: u64 = length - file.data_start;` to `const capacity: u64 = length;`
   passes all 80 tests; the hand-built-info test (file.zig:676-712) only ever grows a tensor
   past the *whole buffer* (`far.offset = 1_048_576`, `big.dimensions[0] = 2_048` → 2176 B),
   so both cases refuse under the mutant too, and the mutant then slices
   `file.bytes[data_start + offset ..][0..size]` out of bounds. Verified in a scratch copy:
   `panic: index out of bounds: index 678, len 644`. Fix: add one more clone in that test, a
   size that fits inside `bytes` but not inside what the data section still holds after the
   offset — `big`-style clone of `bias` with `dimensions[0] = 96, dimension_count = 1`
   (three Q8_0 blocks = 102 B; 102 > the 68 B left after offset 288, and ≤ 356 = 644 − 288)
   expecting `error.TensorOutOfBounds`. I ran that case: it passes against the committed file
   unchanged and kills the mutant. (`check_data`'s identical bound at :154 *is* pinned — the
   same mutation there crashes 12 tests — so this is one missing case, not a redesign.)

2. **`src/gguf/file.zig:106` — "sized by the header's counts" is pinned in one direction
   only.** Every fixture is built with `tensor_count ≤ metadata_count` (`init(_, 2, 3)`,
   `(1, 1)`, `(1, 1)`, `(1, 1)`, `(2, 4)` at :258, :430, :611, :620, :642), so sizing the
   tensor array by `@min(header.tensor_count, header.metadata_count)` survives all 80 tests
   (measured: SURVIVED), while the swapped-count mutants do die. Add one fixture with more
   tensors than entries — no patched fields needed, so no new byte maps — and assert
   `entries.len == 1` and `tensors.len == 3` with each tensor's `tensor_data` returning its
   own bytes.

## Mutation evidence (scratch copy, `zig build test` per mutant)

Killed: `check_data` not called / skipped first tensor / bound ignoring the offset;
`data_start > length` guard dropped; offset guard dropped (underflow crash); alignment read
after the infos (with the default in hand); declared alignment ignored; type, zero, power-of-two
and ceiling guards dropped; last-wins in `find_entry` and in `find_tensor`; prefix-match and
case-insensitive comparison; `tensor_data` guards dropped, ignoring `info.offset`, capacity
ignoring `data_start`; `data_start` unpadded, rounded down, using the default alignment; both
`errdefer` frees dropped (leaks); `deinit` not zeroing the lengths, freeing one array;
off-by-one `size >= capacity - offset`; both swapped array sizes; `find_metadata` returning the
wrong variant; `read_alignment`'s default changed. Survived: item 1 and item 2 above, plus
dropping `tensor_data`'s alignment precondition assert (see nits).

## Nits (non-blocking; for the retro, not for a revise round)

- Tautological asserts, all four mandated by plan §4 and counted by the density gate (2.60
  against a 2.50 floor, so the implementer could not delete them without failing a gate):
  `file.zig:142`/`:143` restate the guards three lines above; `:229`/`:230` restate the two
  assignments immediately above; `:123` restates `check_data`'s `data_start > length` guard one
  line above; `:215` cannot fire because the guards above bound `offset ≤ capacity`. Test 14 and
  the `check_data` guards are what actually pin those behaviours. The plan should replace them
  with independent postconditions rather than have the implementer re-add them next round.
- `tensor_data`'s `assert(info.offset % file.alignment == 0)` (:206) panics on a hand-built
  misaligned info, and on a hand-built `File` with `alignment == 0` it divides by zero, next to
  this file's own doc promise ("corrupt input is an error, never an assertion") and its stated
  reason for re-checking ("a caller can assemble one by hand"). Either make it
  `error.MisalignedTensor` (then a test can pin it) or say in the doc comment that a hand-built
  `File` must come from `parse`'s own rules.
- Test 1 asserts `entries.len`/`tensors.len` but nothing pins "exactly two allocations"
  (a counting allocator would); the code visibly has two `alloc`/two `free` and the errdefers
  are leak-tested, so this is only a missing claim.
