VERDICT: APPROVE

## Plan conformance

Checked against `plan.md` and `task.md`, with every §4/§7 item grepped rather than remembered.

- §4.1: `pub fn validate(config: *const Config) Error!void` (`src/model/config.zig:551`) holds the
  nine guards in the order §4.1 numbers them (1-3 the old relations unchanged, 4 the
  `head_count == 0` marker at `:558`, 5 `check_ple_lengths`, 6 n-gram `2 .. ple_ngram_size_max`,
  7 `head_count > ple.head_offsets.len` at `:566`, 8 `ple.layers >= config.block_count` at `:567`,
  9 `check_ple_head_ranges`), then the three postconditions at `:570-572`. `read_ple` lost its
  `try check_ple_head_ranges(&ple);` line and gained the "not checked here" comment
  (`:371-372`); `from_metadata`'s call keeps its place last with the §4.1 comment (`:303`).
  No new constant, no new error name.
- §4.2: `weights.Error` = the four names `|| model_config.Error` (`:57-62`); `derived` opens with
  `try model_config.validate(config);` (`:327`) before the first `dimension_range`; the head-count
  guard is gone; `ple_rows_min` has no error set, adds in `u64`, no `u128`; the `comptime` block
  (`:706-711`) holds both §4.2 asserts and is not inert.
- §7: all 14 enumerated tests exist — 12 new `test` declarations in `config_test.zig`
  (`git diff a62479b -- src/model/config_test.zig | grep -c '^+test '` → 12) and 2 in
  `weights.zig`; both helpers marked `/// Test helper:`.
- Acceptance: hand-built configs get named errors, never a panic, for both measured inputs
  (`head_count = 100` → `PleHeadCountInvalid`; `head_offsets[0] = maxInt(u64)` →
  `PleHeadRangeInvalid`, `config_test.zig` "the PLE head pair is bounded before its sum"), plus
  65 heads, `layers = block_count`, the wrapping sum, and all three relations with both sides of
  each bound. `derived()` answers `validate`'s names and `refused.trace.name_of()` is `""`
  (`weights.zig:1517`) — the "never reached in the binder" item, and it is not vacuous:
  `name_of` returns `name[0..name_length]` and ten older tests show it non-empty after a lookup.
- Diff scope: exactly `src/model/config.zig`, `src/model/config_test.zig`, `src/model/weights.zig`,
  `tests/equivalent_mutants.jsonl`. Nothing created or deleted.

Deviations audited against the plan (all six, by grep of the text each cites): 1, 2, 3, 5, 6 are
real and each is verified below; the seven comment corrections of Deviation 4 are all corrections
of plan-dictated text — `plan.md:819` ("tiling relations first, because their two divisors…"),
`:2734` ("runs first, over every count below"), `:2132` ("Every count differs from every other"),
`:2334` ("more KV heads than heads"), `:3915` ("the walk below would read rows"), `:646` ("reads
the whole `Config`"), `:499` ("only ever comes out of `from_metadata`"). None of the seven is a
fiction; the shipped replacements are true (I re-checked the corrected `hand_config` doc's ten
count pairs against the fixture).

Deviation 1 is load-bearing, measured: deleting `if (config.ple.head_count != 0) {` in `derived`
(→ the plan's unconditional pricing) fails
`a config with no PLE heads binds no per-layer table` (`372/373 tests passed (1 failed)`, exit 1).
The plan's text does regress a model with no `qwen4exp.ple.layers` key, and Deviation 2 is what
exposed it by making the fixture the config `read_ple` actually returns.
Deviation 6 is right: `plan.md:177` says "13 new tests in `src/model/config_test.zig`", its fence
holds 12.

## Correctness

Traced by hand: `check_ple_head_ranges` bounds `size == 0`, `offset`, `size` and then `offset + size`
in that order, so the `u64` sum cannot trap; `validate` bounds `head_count` by the array length
before the walk in `ple_rows_min`, and the `comptime` asserts hold
(`2 * 2 147 483 647 < 18 446 744 073 709 551 615`; `2 147 483 647 < element_count_max = 1 << 45`,
`src/gguf/tensor_info.zig:45`), so dropping `ple_rows_min`'s own `u128` guard is safe. `for (0..64)`
in the new weights test writes `head * 10`, highest pair 630 + 7 = 637, matching the pinned 637.
No `@intCast` was added on a config count; two were removed. Citation `src/models/qwen4exp.cpp:175`
is the `ple_rows = std::max(ple_rows, (int64_t) offsets[h] + vocab_sizes[h]);` line in both
reference copies, and `ple_rows_min`'s sentence says exactly that. No exhaustive `switch` over the
old four `weights.Error` names exists (`src/cli` prints errors by name).

Hand plants in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR`, one per bash call, one
reused `ZIG_LOCAL_CACHE_DIR`; baseline `zig build test` exit 0:

1. delete the `head_count != 0` marker guard in `derived` → **killed** (1 test failed, exit 1).
2. delete `try model_config.validate(config);` from `derived` → **killed**
   (`a PLE block of no taps or no width…` fails and `panic: index out of bounds: index 64, len 64`,
   the task's own measured panic).
3. swap `validate` steps 7 and 8 → **killed** by
   `the PLE guards refuse each other's neighbour, in the order validate runs them`.
4. delete `try check_ple_lengths(ple);` from `validate` → **killed** by 3 tests.
5. delete `try check_ple_head_ranges(ple);` from `validate` → **killed** by 4 tests.

5/5 killed. The tests are not decorative: a guard moved along the chain, a guard deleted, or a
binder that stops calling `validate` each fails a named test.

## Mutants

The round's pass was informative (19 planted, 0 invalid, 18 killed, 1 claimed equivalent — the
footer is not the "nothing compiled" case), and I added the five plants above, which the operators
do not reach (a whole reordering, three deleted calls, the marker guard).

The one claim, `tests/equivalent_mutants.jsonl:22`
(`if (sum > least)` → `if (sum >= least)`): **accepted**. Assigning `least` a value it already
holds is a no-op, so no input separates the two — and it holds whatever `least` is seeded to. Its
stated reason is however wrong about the code (see Nits), which is why it still needs the fix.

## Nits (non-blocking)

- `src/model/config_test.zig:1271` — `config.ple.heads_per_ngram = 3; // the count `read_ple` would
  derive 6 heads from` is false, and is copied from `plan.md:2164`. `check_ple_counts` derives
  `(ngram_size - 1) * heads_per_ngram` (`src/model/config.zig:478`), and this fixture's
  `ngram_size` is 4, so 3 derives **9** heads, not the 6 the helper sets two lines below: the
  baseline config is not one `read_ple` could produce, while its comment says it is. Set
  `heads_per_ngram = 2` (`(4-1)*2 = 6`, comment kept true) — I applied exactly that in the scratch
  copy and `zig build test` exits 0 with no other test touched — or drop the derive claim.
- `tests/equivalent_mutants.jsonl:22` — the claimed-equivalent reason says
  "`ple_rows_min` seeds least to `maxInt(u64)`". It does not: `src/model/weights.zig:697` is
  `var least: u64 = 0;`, and the bound argument that follows (no sum reaches the seed) is not what
  makes the mutant equivalent. Rewrite the reason to the argument that does hold: in a running-max
  walk, `least = sum` when `sum == least` writes the value already there, so no config answers
  differently; keep the file's one-line JSONL shape and append in place of that line.

## Notes

- The round's `no-surviving-mutants` gate carried information here (19 planted on the changed
  lines), so it is not the vacuous case; the five hand plants are still what prove the new tests
  survive a *reordering* rather than only a deletion.
- `validate`'s three postcondition asserts (`config.zig:570-572`) are restatements of the guards a
  few lines above: deleting all three leaves `zig build test` exit 0. That is the house "paired
  with the guard above" shape (`check_ple_lengths`, `divides`, `read_ple` all do it) and
  TigerStyle's own example does it, so I am not charging it — recording it so the retro knows the
  three cost nothing observable, and that `vacuous_asserts` cannot see that family.
- Deviation 3's stated reason is misattributed. I measured both variants with the fitness
  analyzer: as shipped `fn_lines_max` 69 and `line_length_max` 100; with the plan's
  `dimension_range(@intCast(config.ple.embedding_length_per_layer_input))` inside the new guard
  (indent 12, `zig fmt` wraps nothing) `fn_lines_max` stays **69** and `line_length_max` becomes
  **101**, which fails the gate. So the deviation was needed — for line length, not function
  length — and the report's "derived measures 74 lines and `fn_lines_max` fails" is not a number
  any run prints. A named local (`const ple_width = config.ple.embedding_length_per_layer_input;`)
  would have kept the `@intCast` its 16 sibling `dimension_range` calls carry inside 100 columns.
- `dimension_range` on a `u32` config count can never refuse: `maxInt(u32)` is
  4 294 967 295 and `element_count_max` is 35 184 372 088 832, and `value < 1` is already refused
  by `validate` for a block with heads. That is why the `head_count != 0` guard was needed at all,
  and it makes the new `Derived.ple_dim` sentence ("what `dimension_range` refuses … is a count
  past what a stored dimension can hold") true but unreachable, like the 16 pre-existing siblings.
  House pattern, not charged here.
- `validate` still does not check the derived relation
  `head_count == (ngram_size - 1) * heads_per_ngram`, so a hand-built config may carry an
  inconsistent pair (the fixture above does, harmlessly: `weights.zig` walks `head_count` slots and
  `src/ops/ple_rows.zig:88-89` re-derives its own count and refuses a bad one). The task named
  exactly four checks and §9 keeps `check_ple_counts` out of `validate`, so this is not a
  deviation; it is a real gap for the PLE tasks T-100…T-103 that will index by these counts.
- `plan.md` §9 says "`tests/` … untouched" while the task's own acceptance allows
  `tests/equivalent_mutants.jsonl`, which the mutation gate requires a claim to be written in. The
  implementer appended the one line and did not list it as a deviation; the plan sentence, not the
  tree, is wrong.
- `plan.md:160` predicts `grep -c '^test ' src/model/config_test.zig` → 42; the base holds 41 and
  the shipped file 53 (41 + 12). A plan-side arithmetic error, and the third such count in one plan
  (§7's 13, §6's 42, §6's `wc -l` 609/1533).
