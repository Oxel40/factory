# Retro — T-035 (Dequantize IQ3_XXS, with checked lookup tables), attempt 20261120T064542Z

## Outcome

Approved in one round: every fitness gate was green on the first run (`first_round_fitness_pass:
true`), the mutation tool killed 23/23 planted mutants and the evaluator's 15 valid hand-planted
mutants (1 invalid, 0 survivors), including one entry flip in each of the five lookup tables. 1 044
product diff lines — the biggest task so far — in 113 min (planner 3 107 s, implementer 2 687 s,
evaluator 946 s).

## What went well

- The plan's central decision paid for itself: the 1 792 grid entries were **generated** from the
  bytes `tests/golden/gen/run.sh` writes, never transcribed, and `first_difference` compares every
  Zig entry with ggml's own array. That is why the acceptance test ("the table test fails if any one
  entry is changed") was killable for tables no product code reads yet: 23/23 tool mutants and 5/5
  of the evaluator's table-data mutants (`iq3xxs_grid[99]`, `iq3s_grid[300]`, `iq2s_grid[500]`,
  `ksigns_iq2xs[40]`) died.
- The `no-vacuous-asserts` gate caught the plan's own `assert(256 == block_elements)` during the
  implementer's fitness run, and the implementer replaced it with a fixture claim
  (`assert(at[2] == block_elements)`) instead of copying it verbatim. The lesson that says "fix them
  in the plan" did not hold; the mechanical gate did, at a cost of zero rounds.
- Reproducibility was checked twice, independently: the implementer md5summed all 18 files under
  `tests/golden/quant/` before and after re-running `run.sh`, the evaluator re-ran it in a scratch
  copy. The ten pre-existing samples are byte-identical.
- The evaluator's hand-plant list covered exactly what the tool cannot reach — endianness, block
  stride, float grouping, shift amounts, table data — and named the killing test for each.

## What went wrong

Root causes, all in the plan; the implementation was clean.

1. **Plan numbers and citations were written, not pasted.** Seven defects reached the implementer:
   three `ggml-quants.c:NNNN` citations recalled from memory (up to 4 lines off, the lesson "grep it,
   do not recall it" exists but says nothing about a `file:line` in a comment you dictate); §5.4's
   block captioned "Measured output" was retyped after running — one line wrong (`ksigns[126..128] =
   [254, 255]`; the script printed `[126, 255]`) and hex values shown in a width its own `%#x` format
   cannot print (`0x04040404` vs `0x4040404`); §6 step 1's `git diff --numstat` prediction `4 2`
   (real `3 3`); §7's "the main step runs 180 tests" (it runs 170, and there are three test steps,
   not two); §8's `line_length_max: 99` (measured 100). None cost a round, because none was copied
   into code — but the implementer spent a seven-item Deviations section and the evaluator a
   conformance section re-checking each, and `[254, 255]` would have become a comment or an assert if
   anything had pinned those two bytes. The rule the plan broke is not "compute it" (it did) but
   "paste stdout verbatim": a reformatted or retyped paste is a fresh claim, and this one was wrong
   on one line and impossible on three.
2. **`fitness-prediction` keys that the analyzer does not measure.** `alloc_sites` and `todo` instead
   of `allocation_sites` and `todo_count`: 2 of 9 predicted metrics recorded `null` (T-022 lost
   four). The guidance names `fitness/manifest.json` as the source but never gives the command, and
   the manifest is not the full key set.
3. **A dead anchor, dictated by the plan.** `iq_tables.zig:439-442`
   `test { _ = &first_difference; _ = &iq2s_grid; }` pins nothing — the file is already reachable
   from product code (`iq3_xxs.zig` reads the tables), so no anchor was needed at all — and it is now
   one of the 185 `tests` that `tests-never-shrink` keeps as a floor forever. The lesson says "an
   anchor is not a test"; it never forbade writing the anchor *as* a `test {}`.
4. **The tree now sits exactly on the line-length gate**: `line_length_max` 98 → 100. The plan
   dictated 99-column lines for the generated `u32` grids (entries-per-line was its choice) and the
   implementer padded prose to 100, while the lesson says keep every line ≤ 98. The implementer then
   explained it with a false toolchain claim — `zig fmt` "re-wraps the `//!` prose". It does not
   (checked: `zig fmt` leaves a 139-column `//!` line untouched), so a future agent could trust a
   wrong fact about the formatter.

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/lessons.md` (All roles, Zig bullet) | `zig fmt` wraps nothing — not long calls, trailing comments or `//!` prose — so every line is as long as you typed it; the ≤ 98 rule covers generated table bodies, whose width is the entries-per-line you dictate | §4.1's 99-column grids and prose padded to the 100 gate; the "`zig fmt` re-wrapped it" excuse |
| `factory/lessons.md` (All roles, anchor bullet) | never write an anchor as `test { _ = &f; }`: it is a declaration `tests` counts forever, asserts nothing, and pins nothing once the caller lands in the same change | the dead `iq_tables.zig` anchor that became a nits follow-up |
| `factory/lessons.md` (Planner, comments-are-claims bullet) | a dictated `file:NNN` citation is that claim too: copy the number `grep -n` prints for the cited text | three `ggml-quants.c` citations 4 lines off |
| `factory/lessons.md` (Planner, numbers bullet) | paste the command's output **verbatim** — a retyped or reformatted paste is a new claim, and `%#x` cannot print `0x04040404` | §5.4's `[254, 255]` and its impossible hex |
| `factory/lessons.md` (All roles, asserts bullet) | the nitted-shape list gains "a total the length asserts above it already give" (`a.len + b.len + c.len == 1792`); "three shapes" → "four" | the near-vacuous 1792 assert the gate cannot see |
| `factory/lessons.md` (Implementer) | a Deviation that explains a tool's behaviour is a claim: run the tool on a two-line file and paste it | the false `zig fmt` re-wrap explanation |
| `factory/agents/planner.md` (Guidance) | `fitness-prediction` keys come from `jq -r '.metrics \| keys[]' round-N/fitness.json` (the manifest's `metric` fields are a subset); `tests` is a declaration count over `src/` + `tests/`, not a `zig build test` step's summary | the two `null` keys; "180 in the main step" for a 170-test step |
| `factory/lessons.md` (pruning) | dropped the T-005 `493_297` arithmetic tail, T-010's `argv.len == 0` detail, T-027's bf16 tail, T-030's `2⁻¹²⁶` aside and the harness-copy wording, and compressed the T-004/T-008 guard-order examples | the 150-line limit (file is at 150) |

`fitness/manifest.json`: **unchanged**. Nothing is tightenable: the metrics with slack
(`fn_lines_max` 48 of 70, `line_length_max`, `assert_density`, `usize_count`) are `"fixed": true`
style limits; every other gate already sits at its floor (`0` or `== 1`); and `mutation-score` /
`allocation-sites` could only be gated by an `op` change (`track` → `>=`), which `factory/ratchet.sh`
forbids me.

## Proposals

1. **Validate `fitness-prediction` keys in `factory/iterate.sh`.** `plan_actual` looks the predicted
   keys up in the round's `.metrics` and writes `null` for a name the analyzer does not measure, so
   the plan-vs-actual signal silently degrades: T-035 lost 2 of 9 keys (`alloc_sites`, `todo`),
   T-022 lost four. A one-line check that lists the unknown keys in the metrics row (or rejects the
   prediction block) costs nothing and makes the whole signal trustworthy.
2. **Make `mutation-score` a gate — a human decision.** The analyzer already measures
   `mutants_survived`, and it has been 0 for five straight tasks (15/15, 71/71, 37/37, 16/16,
   23/23), so a `mutants_survived <= 0` gate would hold today. It is not free: the only survivor so
   far (T-030, 4/5) was an equivalent mutant the evaluator rightly accepted, so a hard gate needs an
   escape hatch for a named equivalent mutant, and the retro may not change a `track` op.
3. **Backlog: "Follow up the evaluator nits from T-035".** Move `iq_tables.zig:439-442`'s two
   `_ = &…;` lines into the file's existing `comptime` block (or delete them — the file is reachable
   from product code), and consider moving `first_difference`, product code that only a test calls,
   into `tests/golden/dequantize_test.zig`, which drops `src/quant.zig`'s re-exports from five to
   three. The IQ3_S task edits both files anyway, so fold it in there rather than spending a cycle
   of its own.
