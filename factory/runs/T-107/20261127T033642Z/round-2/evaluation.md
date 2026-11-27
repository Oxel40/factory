VERDICT: APPROVE

Both round-1 REVISE items are fixed and I measured each fix in a copy; all three round-1 nits were
taken up. What is left is one unpinned half of a new fixture prefill and one comment sentence that
assigns a test the wrong job.

All measurements below ran in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with one
shared `ZIG_LOCAL_CACHE_DIR`, never in the worktree. Baseline in that copy: `zig build test` exit 0,
`zig build -Doptimize=ReleaseFast` exit 0, `-Doptimize=ReleaseSmall` exit 0.

## Round-1 feedback, item by item

1. **Overflow (item 1) — fixed, and pinned.** `src/model/config.zig:401-403` now reads
   `size == 0 or offset > ple_head_range_max or size > ple_head_range_max or offset + size >
   ple_head_range_max`, which is the reference's four conjuncts in the reference's order
   (`qwen4exp.cpp:116,117,118,119` — I read `:115-124` in
   `third_party/strata-llama/src/models/qwen4exp.cpp` to check the doc comment's claim that "its
   size test at `:118` running before the sum at `:119`": true). The false half of the old comment
   ("the addition cannot wrap") is gone. The pinning test at `config.zig:2352-2367` reaches the
   guard directly with the pair the fixture cannot express.
   Measured: delete the `size > ple_head_range_max` conjunct → `zig build test` exits 1 with
   `'model.config.test.a PLE head size past the row index is refused before that sum is taken'
   terminated with signal ABRT … panic: integer overflow`. The fix is the reason that test passes.
   Widening the new half to `size >= ple_head_range_max` is killed the other way too, by the accepted
   case at `config.zig:2304-2308` (exit 1, `…a head's offset and row count fit the row index the
   gather addresses' failed). So the new conjunct is pinned on both sides of its bound.
2. **Build modes (item 2) — fixed.** The three `Ple` array defaults are plain `= @splat(0)`
   (`config.zig:202, 208, 209`) and no `std.debug.runtime_safety` remains anywhere in
   `src tests build.zig` (grep: no hits). `ReleaseFast` and `ReleaseSmall` both exit 0 in the copy.
   The doc-comment addition at `:181-183` ("Every field defaults to zero … the same starting point
   `read_ple` gives the struct") is true — `read_ple:349` starts from `std.mem.zeroes(Ple)` — and
   `config.zig:2362` pins it independently of the field defaults' spelling.

Nits taken up: the two constant compares moved into `comptime { … }` at `config.zig:827-833`; the
length assert became a `comptime assert` at `:216-218`; `assert(@sizeOf(field.bits) == @sizeOf(T))`
and its sibling became `comptime` blocks at `src/gguf/builder.zig:160-163` and `:213-215`; the
broken-row scratches are prefilled with the markers at `config.zig:839-840, 875, 879` and read back
by the test at `:2056-2083`.

## Correctness of the round-2 delta

- The marker test at `config.zig:2056-2083` asserts real, independent things about the parsed file:
  element type `int32`, count 16, payload `16 * 4` bytes, and every element `2_147_483_647` — a
  value the fixture's own `array_specs` rows never hold, so an unwritten slot cannot pass for a
  written one. Deleting `@memset(int32_scratch, fixture_unwritten_i32)` at `:879` fails it
  (measured: `expected 2147483647, found 1` — the leftover `ple.layers` element), so the check is
  not decorative.
- The direct-call test at `:2359-2366` is sound: `ple.head_count = 1` with the offset at the bound
  and the size at `maxInt(u64)` is exactly the pair whose sum traps, and its comment's claim that
  the fixture cannot express it holds — a `uint64` row element comes from `Element_at.value`
  (`i64`) with `assert(element.value >= 0)` at `:905`, so the largest element a broken row can carry
  is `maxInt(i64)`, and `ple_head_range_max + maxInt(i64) = 9_223_372_039_002_259_454`
  < `maxInt(u64)`, so no such pair traps.
- Nothing else in the delta changes behaviour: the `comptime` wrappers, the `@splat(0)` defaults and
  the prefill are all invisible to a correct file, and `app inspect` still matches
  `fitness/holistic/inspect.expected` (the `real-model-inspect` gate).

## Plan conformance

This round left no `round-2/implementer.md` (the implementer was idle-stopped at 08:21), so there is
no `## Deviations from the plan` section to audit; I diffed the round-1 → round-2 delta against
`plan.md` myself. It touches only `src/gguf/builder.zig`, `src/model/config.zig` and
`tests/equivalent_mutants.jsonl`, all inside plan §3. Two parts of the delta contradict plan text,
and both are the round-1 feedback's own instructions, so they are correct deviations rather than
creep — quoting the plan as written:

- plan.md:1323, :1330, :1332 dictate `if (std.debug.runtime_safety) @splat(0) else
  @compileError("… unset"),`; the tree has `= @splat(0)`. plan.md:180 and :1517 dictate the
  three-conjunct guard `if (size == 0 or offset > ple_head_range_max or offset + size >
  ple_head_range_max)`; the tree has four conjuncts. The added test at `config.zig:2352` is likewise
  not in §7's list. All three follow from feedback items 1 and 2.
- No new files, no new area, no `src/cli/` change. `tests/equivalent_mutants.jsonl` went 13 → 15
  lines: one claim rewritten in place, one appended, no earlier claim lost.

## Mutation (measured this session)

Tool's pass on this tree: 75 generated, 62 planted, 60 killed, 13 did not compile, 2 claimed
equivalent, 0 survived — the gate carried information (unlike a rename-only diff).

I judged both claims, and confirmed each by planting it in the copy:

- `config.zig:402` boundary `>` → `>=` on the offset half: plant exits 0 with every test passing,
  and the reason holds for all `u64` inputs — at `offset == ple_head_range_max` either `size == 0`
  (first conjunct) or `size ≥ 1`, and `size` is already bounded by the third conjunct so the sum
  cannot trap and answers through the fourth. **Claim sound.**
- `config.zig:759` `fixture_buffer_bytes 3_072` → `3073`: plant exits 0. **Claim sound**, though its
  reason enumerates only two of the constant's four uses; the two it omits (`:1067`
  `assert(buffer.len == fixture_buffer_bytes)`, whose buffer the caller sizes from the same
  constant, and `:1215` `high = low + fixture_buffer_bytes`, a containment bound that only gets
  looser) also survive. I re-measured with the earlier `2_048`/`2049` claim still in the file, so the
  family is now pinned twice over with the same reasoning.

Hand plants the operators cannot reach (each one bash call, one scratch copy): delete
`@memset(int32_scratch, …)` → killed; delete `@memset(uint64_scratch, …)` at `:875` → **survives,
exit 0** (nit 1); widen the new size half to `>=` → killed; delete the whole new conjunct → killed
(panic); delete the fixture-shape sweep at `:856-860` → survives (it asserts a fact about a
constant table that no test can violate — nit 2 says where it belongs). 6 plants, 3 killed, and each
survivor accounted for.

## Nits (non-blocking)

- `src/model/config.zig:875`: the marker prefill is pinned in only one of its two directions.
  Deleting `@memset(uint64_scratch, fixture_unwritten_u64);` from the `.int32_array` branch leaves
  `zig build test` at exit 0 (measured this session, copy with warm cache), so an `int32` row broken
  to `uint64` — `qwen4exp.rope.dimension_sections` or `qwen4exp.ple.layers` — still carries another
  row's leftovers, which is the very non-determinism round 1's nit 3 was raised about. Do: extend
  the test at `:2056` (or a sibling that shares its body) with a second `parse_fixture` using
  `.broken_array_key = "qwen4exp.rope.dimension_sections"`, `.broken_array = .wrong_element_type`,
  and assert the parsed array's element type is `int64`, its count is `4`, its payload is `4 * 8`
  bytes, and each of its four elements read back as `18446744073709551615`
  (`std.math.maxInt(u64)`), so both `@memset`s are pinned.
- `src/model/config.zig:2300-2303`: the comment assigns the two tests the wrong jobs. It says "the
  test below … is what keeps it from being a guard that only ever refuses", but the test below
  (`:2352`) is a *refusal* case — what shows the `size >` half ever fires. What shows the half does
  not over-refuse is this case at `:2304`, which is exactly what a `>=` widening trips (measured:
  that mutant fails `'a head's offset and row count fit the row index the gather addresses'`).
  Do: split the sentence — this file pins "the half does not refuse at the bound", the test at
  `:2352` pins "the half refuses before the sum traps".
- `src/model/config.zig:856-860`: the sweep asserting that no `array_specs` row holds either marker
  runs at runtime over a compile-time table, so no test can pin it — deleting the whole loop leaves
  `zig build test` at exit 0 (measured). That is the same class of fact this round moved into
  `comptime { … }` at `:827-833` and `:216-218`. Do: move it to a `comptime { for (array_specs) … }`
  block directly under `fixture_unwritten_i32` / `fixture_unwritten_u64` (`:839-840`), which keeps
  the check and stops asserting at runtime what the compiler can refuse.

## Notes

- The gate gap behind round-1 item 2 is still open and is a fitness gap, not a product one: nothing
  in `fitness/manifest.json` compiles `ReleaseFast` or `ReleaseSmall`, so a `runtime_safety`-keyed
  default (or anything else that only breaks in a shipping mode) returns undetected — the base tree
  built in those modes by luck, not by a check. Closing it means a manifest row, which is outside
  the paths a `## Nits` bullet may ask an implementer to touch, so it goes no further than here.
- Acceptance item 3 (`app inspect` unchanged) rests on the `real-model-inspect` gate plus a diff
  that touches no `src/cli/` file and no formatter; items 1 and 2 rest on round 1's real-shard probe,
  and this round changed no `array_specs` value, so those fixture rows are still the shard's
  elements element for element.
- `assert_density` fell 2.0189 → 2.0072 against a floor of 2.0 while `loc` grew 1 000 lines; that is
  a fact about the gate's margin, not a finding on this change.
