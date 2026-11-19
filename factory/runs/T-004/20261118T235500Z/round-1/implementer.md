# T-004 round 1 — implementer

## Summary

Added `src/gguf/tensor_type.zig`: `TensorType` with exactly the 13 ids of the `docs/GGUF.md`
table, the five named limits, `from_u32` / `block_elements` / `block_bytes` / `row_bytes` with the
nine runtime assertions and the container-scope `comptime { … }` block that decomposes every size
into the ggml struct it comes from, plus the six tests of plan §7. Added the one
`test { _ = @import("gguf/tensor_type.zig"); }` block to `src/main.zig` so those tests are
compiled and run (AGENTS.md). Nothing else touched.

Verified the numbers, not just the arithmetic: the field-by-field decompositions match
`/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-common.h` and its own
`static_assert`s — `block_iq3_s` is `d + qs[QK_K/4] + qh[QK_K/32] + signs[QK_K/8] +
scales[QK_K/64]` = 2+64+8+32+4 = 110, `block_iq2_s` is `sizeof(ggml_half) + QK_K/4 + QK_K/16` =
82, `block_iq4_xs` is `2 + 2 + QK_K/64 + QK_K/2` = 136, `block_q2_0` is
`sizeof(ggml_half) + QK2_0/4` = 18. All agree with the doc table, which stays the source of truth
in the code.

Confirmed the new tests really run (not merely compile): perturbing one expected literal in the
`row_elements_max` test made `zig build test` fail inside
`test "an element count over row_elements_max is refused before the multiply"`, then restored.

## Files changed

- `src/gguf/tensor_type.zig` (new, 269 lines) — `TensorType`, `tensor_type_id_max`,
  `block_elements_max`, `block_bytes_max`, `element_bytes_max`, `row_elements_max`, `from_u32`,
  `block_elements`, `block_bytes`, `row_bytes`, the comptime block, six tests.
- `src/main.zig` — appended only `test { _ = @import("gguf/tensor_type.zig"); }`.

No changes to `build.zig`, `build.zig.zon`, `bench/`, `tests/`, or any other `src/` file.

## Deviations from the plan

1. **`tensor_type_id_max` is read at comptime scope, not as a `from_u32` postcondition.** Plan §4's
   constants table lists that constant as read by "from_u32 postcondition, comptime block", but
   §4's `from_u32` code contains only the two asserts it quotes (and the plan's density math
   assumes exactly nine runtime asserts). I kept §4's function bodies verbatim — so density is
   exactly the predicted 58/22 — and made the constant's reader real at comptime scope: next to
   the plan's `assert(tensor_type_id_max == 42)` there is
   `assert(@backingInt(TensorType.q2_0) == tensor_type_id_max)`, which pairs the limit with the
   enum and would fire if a tag's id changed or a wider type were added. The plan's bare
   `== 42` alone cannot fire, so it is kept only as the pairing's second half.
2. **`comptime { assert(cases.len == 13); }` block form** in test 1 rather than
   `comptime assert(...)`, matching `header.zig`'s tests and the Zig 0.17 form AGENTS.md and the
   lessons require. Both compile inside a test body; the block form matches the surrounding code.
3. **One trailing comment shortened** to keep every line ≤ 98 columns (`zig fmt` never wraps a
   trailing comment): the `iq2_s` decomposition says `// d, qs[QK_K/4], qh, scales[QK_K/32]`; the
   plan's full `qh[QK_K/32]` spelling puts the line at 100 columns. The `iq3_s`, `iq4_xs`, `q4_k`,
   `q5_k` and `q6_k` comments are the plan's text.

## Feedback addressed

Not applicable — round 1.

## Fitness

All gates pass (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-final"`):

build 1, tests 1, format 1, `fn_lines_max` 40 (≤ 50), `line_length_max` 98 (≤ 100),
`assert_density` 2.6364 (≥ 2.2), `recursive_fns` 0, `dependencies` 0, `parse_errors` 0,
`tests` 42 (up from 35). Advisory: `usize_count` 0 (unchanged), `todo_count` 0, `loc` 1526.

Every number matches the plan's §8 prediction except `loc` (1526 vs 1524, from the two extra
comment lines in the comptime block) — advisory only. `zig build`, `zig build test` and
`zig fmt --check` are clean.

## Concerns

- `row_bytes`'s `error.TooManyElements` is one guard beyond the task text, as the plan argued (a
  corrupt `u64` dimension would otherwise wrap in `blocks * block_bytes`). T-005 must name it in
  its own error set, alongside `UnsupportedTensorType` and `NotBlockAligned`; nothing here declares
  an error set yet, per the plan.
- The `row_elements_max` limit is per row, not per tensor: it allows 2^45 elements regardless of
  how many rows a tensor declares. T-005 will need its own bound over `dimension_count` and the
  product of the dimensions if it wants to cap a whole tensor's bytes.
- Nothing in `src/` calls this file yet beyond the test import, so the comptime block and the
  assertions have no caller-side exercise; T-005's tensor-info parse is what makes them load-bearing.
