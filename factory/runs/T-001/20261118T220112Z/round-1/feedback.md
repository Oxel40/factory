VERDICT: APPROVE

## Plan conformance

- Only the two files the plan allows changed: `src/gguf/cursor.zig` (new) and `src/main.zig`
  (+4: the `test { _ = @import("gguf/cursor.zig"); }` hook). `build.zig`, `build.zig.zon`,
  `fitness/`, `docs/` untouched. No scope creep: no `init`, no `remaining`/`seek`, no extra
  public surface. Public API is exactly the 13 named methods plus `Error` and
  `string_length_max`; `limit`/`available`/`view`/`advance`/`read_int` are private.
- §4 design implemented as written, including the check-before-the-sum ordering in
  `read_string` (cursor.zig:141-147) and the container-scope `comptime assert` guard
  (cursor.zig:22-25). All 10 test blocks of §7 are present, in order.
- The two declared deviations are real and harmless. The mid-buffer case
  (`cursor.zig:263`, `&buffer` with `position = 3` instead of `buffer[0..5]`) leaves
  `available() == 5` against an 8-byte read, so the same truncation and the same position
  assertion are exercised.

## Correctness (traced by hand, not inferred from green tests)

- I hand-checked the 57-byte layout table of test 1 against the assertions: offsets
  0/1/3/7/15/16/18/22/30/34/42/43/51/56 sum correctly, `0x3fc00000` = 1.5f,
  `0x4004000000000000` = 2.5, `0x80ffffff` = -2_130_706_433 for the `i32` at offset 2 of the
  signed buffer. The `comptime assert(bytes.len == 57)` pins the table.
- Overflow: every bounds decision is `count > available()` where `available = length - position`
  (cursor.zig:39-45), so no u64 addition is ever compared against a length. In `read_string` the
  only sum, `8 + length`, is reachable only after `length <= string_length_max`, and that
  constant is comptime-fenced. `std.math.maxInt(u64)` as a length is rejected as
  `StringTooLong`, not wrapped — pinned by test 8.
- Position-preservation is structural, not a cleanup path: `view` bounds-checks without advancing,
  and `read_bool`/`read_string` validate before the single `advance`. Verified against the code,
  and the retry in test 9 (truncated payload → same cursor succeeds after fixing the prefix) only
  passes because that holds.
- Slices `bytes[before + 8 .. before + total]` are provably in range (`total <= available`), and
  the empty-string case (`total == 8`, one-past-end pointer) is covered by test 6.

## Test quality (would they pass on a broken implementation?)

No. I copied the tree to `$TMPDIR/eval` and mutated the implementation 11 ways; all 11 were
killed: `.little` → `.big`; `length > string_length_max` → `>=`; `count > left` → `>=` in `skip`;
`count > available()` → `count > available() + 1` in `view`; `byte > 1` → `byte > 2`;
advance-before-validate in `read_bool`; `advance(8)` before the payload bounds check in
`read_string`; moving the cap check after a wrapping `8 +% length`; returning a copy instead of a
slice into the buffer; `read_int(i32)` → `read_int(u32)`; `skip` silently clamping instead of
erroring. Baseline re-verified at 12/12 after each. Assertions are real (`expectError` plus a
position assertion after every failure case; the no-copy test compares `@intFromPtr` against the
caller's buffer).

Negative space required by the acceptance criteria is all covered: every width one byte short,
mid-buffer truncation, empty buffer, bool 0/1/2 and 127/128/255, empty string, exactly
`string_length_max`, one over, `maxInt(u64)`, string truncated in payload, `skip(0)`, `skip` to
the exact end, `skip` past it.

## TigerStyle

Bounded control flow only (no loops in the cursor, no recursion); named limit `string_length_max`;
invariants stated positively; errors for bad input, asserts for programmer error; doc comments on
everything and they explain *why* ("Checked before adding", "Still nothing advanced to undo").
The `view`/`advance`/`read_int` split is a real single-place-bounds-check decomposition, not a
split to dodge the length gate (`fn_lines_max` 15). The only allocation is the 1 MiB buffer in
test 7, which the plan specified and which is right for a test. Assertion density 2.375 comes
from preconditions, postconditions and paired checks, not padding.

## Nits (non-blocking)

1. `cursor.zig:44` — `assert(left <= length)` is implied by the assert on the line above plus
   unsigned arithmetic; it is the weakest of the set. It reads as the style's "pair the
   assertion", so keep it, but do not treat this pattern as license for more of the same in
   T-002+.
2. `cursor.zig:39-41` — `available()` asserts `position <= bytes.len`. Today `position` is only
   ever moved by the cursor itself, so that is a programmer-error assert and is correct. It
   becomes a panic path the moment T-002/T-003 set `position` from an offset read out of the
   file. Whatever helper does that must validate first (or the cursor must return
   `error.Truncated`); carry this forward in the T-002 plan rather than changing it here.
3. `cursor.zig:52,148` — slicing with `u64` indices relies on u64 being the target's index
   width. The implementer flagged it and the target is one x86_64 machine; if a 32-bit build ever
   matters, this is where it breaks.
