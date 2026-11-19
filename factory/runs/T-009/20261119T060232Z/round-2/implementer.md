# T-009 round 2 — implementer

## Summary

Round 1's product code stands unchanged; this round is the two items the feedback named, both in
the test harness of `src/model/config.zig`.

1. `parse_fixture` no longer owns the fixture's bytes. It takes the buffer from its caller
   (`fn parse_fixture(allocator, buffer: []u8, fixture: Fixture) !gguf.File`) and all 20 call
   sites now declare `var …_buffer: [fixture_buffer_bytes]u8 = undefined;` in their own frame, as
   test 2 already did. The doc comment's false claim ("a caller keeps `buffer` alive…") is replaced
   by the real contract: `gguf.parse` copies nothing, so the returned `File` views the caller's
   buffer and the caller's frame has to outlive it. A new test pins that contract, and it kills the
   old shape deterministically (see Fitness).
2. The four unfireable asserts are gone: `maxInt(u32) == 4_294_967_295`,
   `maxInt(u32) + 1 == 4_294_967_296` (`:79-80` in round 1) and
   `fixture_infos_end % 32 == 18`, `fixture_bytes == fixture_infos_end + 14` (`:338-339`). Kept, as
   instructed: `fixture_entry_count == fixture_specs.len` (`:333`),
   `fixture_infos_end < fixture_buffer_bytes` (`:334`), and the runtime
   `builder.position == fixture_infos_end` (`:405`). The padding arithmetic the two deleted asserts
   described is now checked on bytes rather than on constants: `parse_fixture:421` asserts the
   unmodified fixture is exactly `fixture_bytes` long.

Nit fixed: "a GGUF file attacker-controlled data" → "a GGUF file is attacker-controlled data".
Nits deliberately left alone, per the feedback: `get_u32`'s `assert(widened <= 4_294_967_295)` and
`builder.zig`'s two `add_int` asserts. The §9 wording nit lives in the plan file, outside the paths
I may change.

## Files changed

- `src/model/config.zig` (+78 / −36, tests only). No line of product code
  (`Config`, `from_metadata`, `check_architecture`, `get_u32`, `widen_signed`, `get_f32`,
  `validate`, `divides`, `is_full_attention`) differs from round 1.
  - `parse_fixture:415` — new signature, caller-owned buffer, rewritten doc comment.
  - `parse_fixture:421` — new assert: the default fixture's bytes are exactly `fixture_bytes`.
  - `:429` — new test "the parsed fixture's keys and values view the caller's own buffer": every
    entry key and the architecture string's payload must lie inside
    `[&buffer, &buffer + fixture_buffer_bytes)`, bounds computed from the buffer's own address.
  - `:79-80`, `:335-336` (round-1 lines) — the four tautological asserts deleted.
  - Tests-section banner comment states the buffer rule for the next person to add a test.
  - All 20 `parse_fixture` call sites: buffer declared in the test's frame.
- Nothing else. `src/gguf/builder.zig`, `src/main.zig`, `build.zig`, `bench/` untouched.

## Deviations from the plan

- Plan §4 specified `parse_fixture(allocator, fixture)` with the buffer inside the helper, and the
  four container-scope asserts quoted in §4 ("Container-scope asserts") and §4's fixture paragraph.
  Round-1 feedback ordered both changed, so this round follows the feedback over the plan. The
  boundary pair `4_294_967_295`/`4_294_967_296` is still pinned — by test 5's accepted/refused
  pair, not by an assert (verified: `>` → `>=` and bound → `maxInt(u64)` both die).
- The feedback's suggested `assert(@as(u64, buffer.len) == fixture_buffer_bytes);` inside
  `parse_fixture` was **not** added: `build_fixture:382` — the shared helper `parse_fixture` calls
  first, and which test 2 also calls directly — already asserts exactly that, so a second copy one
  frame up can never fire, which is the shape feedback item 2 removes. The precondition is checked
  once, where both callers route through it.

## Feedback addressed

1. **Dangling `File`.** Done as prescribed (buffer passed in, per-test frames, doc comment
   corrected), plus a regression test for the invariant, because the fix is only worth keeping if
   it cannot silently regress: the new test fails with the round-1 shape restored. In a scratch
   copy I re-inserted `var local: [fixture_buffer_bytes]u8 = undefined;` inside `parse_fixture`
   and the suite fails on `key_start >= low`. I chose pointer bounds over the evaluator's
   frame-clobber demo because the demo depends on the compiler reusing the freed frame; the bounds
   check does not.
2. **Four unfireable asserts.** Deleted; the byte arithmetic they described is now asserted against
   built bytes at `:421`. Density *rose* rather than fell (2.5385 → 2.5538) because the deleted
   asserts were at container scope (the analyzer counts asserts inside function bodies only) and
   `:421` is inside one.

## Fitness

`zig build`, `zig build test` (95 tests), `zig fmt --check`: pass.
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass**:
`fn_lines_max 40`, `line_length_max 98`, `assert_density 2.5538` (≥ 2.5), `tests 95`
(no decrease from 81), `usize_count 0`, `recursive_fns 0`, `parse_errors 0`, `dependencies 0`,
`loc 4370` (tracked).

Operand mutants re-run in a scratch copy (`/dev/shm/t009r4`), 34 mutants, **32 killed**:
bound `>` → `>=`, bound → `maxInt(u64)`, bound guard deleted, `widen_signed`'s sign guard deleted,
both `validate` comparisons (`>` → `>=`, counts swapped), `divides`' arguments swapped at both call
sites, its zero guard deleted, `groups * group == count` → `<=`, `groups = count`,
`is_full_attention`'s `+1` dropped, `+1` in `u32`, zero guard deleted, `get_f32` accepting
`float64`, its positivity guard (`>` → `>=`) and finiteness guard deleted, two typo'd `key_*`
constants, two field/key read swaps, fixture spec value 48 → 49, `fixture_entry_count` 26 → 27,
`fixture_infos_end` 1_202 → 1_194, `fixture_bytes` 1_216 → 1_202 (dies on the new `:421`),
`finish(gguf.alignment_default)` → `finish(8)` (dies on `:421`), the round-1 buffer shape (dies on
the new test), a no-op entry drop in `build_fixture`, and four `builder.zig` writer mutants
(`.bool` → `.uint8` type id, `.float32` → `.float64` type id, `i32` → `.uint32` type id,
`u16`'s `bits` → `u32`).

Two survivors, both shown equivalent rather than gaps:

- `build_fixture`'s `assert(entries == fixture_entry_count - …)` → `assert(entries <= …)`: a
  miscounted `entries` (counting loop switched to the other key) is caught either way — by that
  assert with the code as it is, and by `Builder.finish`'s own count assert with it weakened. No
  behaviour is left unpinned; verified by running both mutants.
- The new test's upper bound widened 64×: the realistic fault (bytes in a finished frame) sits
  *below* the test's frame and dies on the lower bound.

## Concerns

- `assert_density` is 2.5538 against a floor of 2.5. Every function of 5+ lines in this file now
  carries asserts; the next task adding one assertion-free function of 5+ lines to the tree drops
  the average below the gate. That is a real constraint on T-010, not a defect here.
- `build_fixture`'s entry-count assert partly duplicates `Builder.finish`'s count assert
  (mutants above). It is a paired postcondition on the two duplicated counting/writing loops in
  `build_fixture`, so I kept it, but a future cleanup could drop one of the pair without losing
  detection.
- The new test pins the fixture harness's borrowing contract, not product behaviour: if a later task
  makes the fixture build its bytes into a heap buffer, that test moves with it. It is test-only.
- The `usize` gate is untouched (`usize_count 0`): the pointer bounds use `@intFromPtr` into `u64`.
