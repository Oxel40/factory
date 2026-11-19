VERDICT: APPROVE

## 1. Plan conformance

Every step of plan §6 is present, and only those. Diff touches `src/gguf/tensor_type.zig` (new)
and one `test { _ = @import("gguf/tensor_type.zig"); }` block in `src/main.zig` — nothing else in
`src/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon`. The 13 tags and ids, the five named
limits, all four signatures, all nine runtime asserts, and all 20 comptime asserts of §4 are there
verbatim, including the instruction not to add `assert(blocks * elements_per_block == elements)`.
All six tests of §7 with the specified inputs and literals. Nothing out of scope: no decoder, no
`to_string`, no extra types, no error-set constant, no allocation.

The three reported deviations are each the right call, not drift:
1. `assert(@backingInt(TensorType.q2_0) == tensor_type_id_max)` (tensor_type.zig:58) fixes a real
   hole in the plan — the plan's table claimed `tensor_type_id_max` was "read by a from_u32
   postcondition" that its own `from_u32` code never contained, so the constant's only reader
   would have been the un-firable `assert(tensor_type_id_max == 42)`. Paired with that literal, the
   new assert can fire (change a tag id, or change the constant). Kept density at the predicted 58/22.
2. `comptime { assert(cases.len == 13); }` is the 0.17 container block form, matching header.zig.
3. The shortened `iq2_s` trailing comment is exactly the field list ggml uses (see §2).

## 2. Correctness

Table checked against the source, not against the plan: every value matches `docs/GGUF.md:60-74`,
and every comptime decomposition matches `ggml-common.h`'s own `static_assert`s —
q8_0 `2+QK8_0`=34 (l.256), q2_0 `2+QK2_0/4`=18 (l.192), q4_K `2*2+K_SCALE_SIZE+QK_K/2`=144 (l.338),
q5_K `+QK_K/8`=176 (l.356), q6_K `2+QK_K/16+3*QK_K/4`=210 (l.368), iq3_xxs `2+3*(QK_K/8)`=98 (l.411),
iq3_s `2+13*(QK_K/32)+IQ3S_N_SCALE`=2+64+8+32+4=110 (l.422, `IQ3S_N_SCALE = QK_K/64`),
iq2_s `2+QK_K/4+QK_K/16`=2+64+8+8=82 (l.402, fields `qs/qh/scales` as commented),
iq4_nl `2+QK4_NL/2`=18 (l.452), iq4_xs `2+2+QK_K/64+QK_K/2`=136 (l.460). Element counts
(1/32/64/256) match `QK_*` in the same header. The `q4_k` "two 2-byte fields, never one 4-byte
field" comment is right: ggml has `d` and `dmin`.

Arithmetic traced by hand: `row_bytes(.q4_k, 2560)` → limit passes → 2560 % 256 = 0 → blocks 10 →
1440; `.q8_0` 2560/32=80 → 2720; `.q2_0` 2560/64=40 → 720. Boundary test values re-derived:
2^45/256 × 144 = 19_791_209_299_968, −1 block = 19_791_209_299_824, 2^45 × 4 = 140_737_488_355_328.
`aligned_max = 2^64−32` really is a multiple of 32 (2^64 mod 32 = 0). Overflow: the limit runs
before the multiply, and `blocks ≤ 2^45`, `block_bytes ≤ 210` → 7.79e15 ≪ maxInt(u64); the
`elements * element_bytes_max` operand is at most 2^47. `elements == 0` gives 0 bytes and the
bits-per-element assert holds as equality. No unbounded loop; no ignored error; corrupt input is an
error, never an assert (TigerStyle "operating errors").

## 3. Tests kill the mutants (run in a `$TMPDIR` copy, `zig build test` in Debug, asserts live)

Baseline 42 tests pass. Each mutant applied alone; "killed" = the suite fails:

| mutant | result |
|---|---|
| `block_bytes .q6_k 210 → 209` | killed |
| `block_elements .q2_0 64 → 32` | killed |
| `from_u32 arm 12 => .q5_k` | killed |
| enum tag `q4_k = 12 → 11` | killed |
| unknown id accepted (`else => .f32`) | killed |
| drop the `TooManyElements` guard | killed |
| limit `>` → `>=` | killed |
| drop the alignment guard | killed |
| alignment test inverted (`== 0`) | killed |
| `element_bytes_max 4 → 8` | killed |
| `+1` byte per block in `row_bytes` | killed |
| a literal typo in test 1's table (`elements 256 → 255`) | killed |
| `@divExact → @divFloor` | survived — equivalent mutant, the remainder guard precedes it |
| limit check moved after the alignment check | survived — see nit 1 |

Test 2 is not decoration: ids 2, 3, 6, 41 sit *inside* [0, 42], so a range check would let them
through and only the switch refuses them. Test 4 pins the guard is the remainder, not the size
(q2_0 at 64 and f32 at 1/7 accepted). No vacuous assertion, no function split to dodge the length
gate (four functions, each one concern, longest 40 lines, tree unchanged at 40).

## 4. TigerStyle

Limits named and all five read by live code; asserts paired (`from_u32`'s `@backingInt` round-trip
against the id read; each `*_max` paired with a value from the table itself); snake_case with units
last (`row_elements_max`, `elements_per_block`); no `usize`, no recursion, no allocation, no
abbreviation; comments are sentences explaining why (the "a size wrong by a factor of two is a
tensor read from the wrong offset" framing is the good kind). Inferred error sets follow the task
text and differ from `cursor.zig`/`metadata.zig`, which the plan justifies. Longest line 98.

## Nits (non-blocking)

1. `tensor_type.zig:161-165` — the plan makes guard order (limit, then divisor, then remainder) a
   design point, but no test distinguishes it: moving the `TooManyElements` check after the
   alignment check survives the suite (verified). One line in test 6 would pin it:
   `row_bytes(.q4_k, row_elements_max + 1)` must be `error.TooManyElements`, not
   `error.NotBlockAligned`. Cheap insurance for T-005, which will reorder this code.
2. `tensor_type.zig:243` — test name says "for every type" but the loop covers 8 of 13 types
   (plan-specified). Either name it `"... for the types with 1, 32, 64 and 256 element blocks"` or
   loop all 13; the current title overclaims slightly, and comments are supposed to be true.
3. `tensor_type.zig:40,43,47` — `block_elements_max`, `block_bytes_max`, `element_bytes_max` are
   `pub` but have no reader outside this file; `metadata.zig:60` sets the precedent of making the
   analogous internal bound (`element_size_bytes_max`) private. Make them `pub` when T-005 wants
   them.
4. `tensor_type.zig:253` — `aligned_max` doesn't say what it counts; `aligned_max_elements` would
   follow the units-last rule.
5. `tensor_type.zig:163-164` — the two `elements_per_block` asserts restate `block_elements`'s own
   pair. Defensible as pair-across-a-boundary, but they are the least independent asserts here.
