VERDICT: REVISE

Measurements in this session, all in a writable copy of `src tests build.zig build.zig.zon` at
`$TMPDIR/copy` with a shared warm `ZIG_LOCAL_CACHE_DIR` (the worktree is read-only, and there
`zig build test` either crashes on `std.testing.tmpDir` or prints `run test cached`). Clean copy:
`Build Summary: 31/31 steps succeeded`, exit 0, 499 tests run. The plan and the report were quoted
from `factory/runs/T-102/20261201T203446Z/plan.md` by line number.

## Items

1. **`src/cli/forward.zig:468` — the length guard of `keeps_same_experts` is pinned by nothing.**
   Deleting the whole line `if (ids.len != expected.len) return false; // a different number of
   experts kept` leaves the tree green: measured `Build Summary: 31/31 steps succeeded`, exit 0, 499
   tests run. The mutation tool cannot reach it — `fitness/analyzer/src/mutants.zig`'s `deletable`
   (line ~437) accepts only `defer`/`errdefer`/`try`/calls/builtin calls/assignments, never an `if`
   statement — and its guard operator only flips `!=` to `==`, which the existing cases do catch.
   The plan's own case list (plan:130-132) only ever hands the helper a **longer** `ids` than
   `expected` (`{0,1}` against `{0}`), where the loop's own `findScalar` answers `false` with or
   without the guard, so the guard is doing no work in any shipped case.
   Do: add the opposite-length case to the helper test (`src/cli/forward.zig:1664-1669`), e.g.
   `try std.testing.expect(!keeps_same_experts(&.{0}, &.{ 0, 1 })); // fewer kept here than recorded`.
   Measured with the guard **deleted** and that line added: `the ids of the experts a gate kept,
   against the ids the capture recorded` fails, `29/31 steps succeeded (1 failed); 498/499 tests
   passed`, exit 1. With the guard present it passes. No walk-level case can pin this: both call-site
   slices (`forward.zig:533-534`) are `[0..used]` windows of `blocks * used` lists, so a walk never
   reaches the helper with unequal lengths — the helper test is the only input that can.
2. **`src/cli/forward.zig:546` — `assert(verdict == .differ or ids.len == expected.len);` can never
   fire.** `ids` and `expected` are windows of one `used` taken from lists of `blocks * used`
   (lines 533-534), so `ids.len == expected.len` holds by construction and the disjunction is true on
   every path; the checklist's "none are tautologies" fails here. Do not delete it: `assert_density`
   is `2.0022371364653244` = 895 density asserts over 447 functions (this round's `fitness.json`),
   one assert above the `>= 2` floor, and 894/447 is exactly `2.0`. Rewrite it as
   `assert(ids.len == expected.len);` — same assert count, same density, and it fires the moment the
   two window expressions stop agreeing, which is the fact `print_route`'s own assert (line 111)
   relies on downstream. Record the wording change against plan §4 (plan:83-85), whose parenthetical
   "(only a `differ` may come from lists of different counts)" is not what this function enforces:
   `used == 0` is the only way the two counts can differ here, and that path returns `.missing`.
   While there, correct the report's Concerns: the headroom is one assert, not three, and
   "Removing an assert from these files without a replacement fails that gate" is false (894/447 =
   2.0 meets the threshold). The report's 922 is the analyzer's raw `asserts` metric, not the density
   numerator; plan:41's "2.0022 (922 over 447)" and §2's "919 asserts over 446 functions" carry the
   same slip (922/447 = 2.0626, 919/446 = 2.0605).
3. **The report's `## Deviations from the plan` quotes three sentences that `plan.md` does not
   contain.** I grepped all three deviations against the plan it judges:
   - "No new product function: the guard is one `if` in the call, and the comparison lives in a …
     `fn` beside `read_route`" — `grep -n "No new product function" …/plan.md` finds no hit, and
     plan:77 orders exactly `fn keeps_same_experts(ids: []const u32, expected: []const u32) bool`,
     which is what shipped. Nothing was deviated from.
   - "The plan writes the guard as a statement following a `let`" — plan:73 writes the shipped form
     verbatim: "`if (used != 0) recorded = try read_route(...)`". The `var recorded: bool = false;`
     line is only where that assignment writes to; it is not a deviation.
   - "plan §7 names the walk test `a block whose gate keeps no expert kept its layer...`" — plan:134
     names `a block whose gate keeps no expert runs its layer and reads no routing file`, which is
     the shipped test name character for character.
   Replace the section with what actually differs from plan §4/§7 (if anything beyond item 2's
   assert), re-quoting from the file. These lines are copied into the approved record and read as
   fact by the next round.
4. **`src/cli/forward.zig:87` — the `missing` doc comment names two of the three ways it happens.**
   It reads "This build ran no FFN for the block, or the capture recorded no routing for it"; this
   round added a third, a gate that keeps no expert (`used == 0`, line 540), where the capture may
   hold `ffn_moe_topk-N.bin` and the command deliberately never reads it. Add that third case to the
   comment (`write_report`'s doc, line 152, already says "when either side has no ids").

## What passes (checked, not assumed)

- **Plan conformance.** §4's guard, verdict word and helper shipped as ordered; §7's six helper cases
  and the three walk tests are present; nothing beyond §4/§7 is in the diff (`git diff 426d27f --
  src tests build.zig build.zig.zon`: `forward.zig`, `equivalent_mutants.jsonl`, and the two
  appended claims). `layer.zig`/`reference.zig` in the diff against `426d27f` are the earlier attempt's
  work; the delta this round (`git diff 7c0f818`) is verdict words, the guard, the helper, and tests.
- **Acceptance, re-run here.** `zig build run -- forward --check /home/erik/.local/share/factory/reference/m3`
  in the copy: `ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered`,
  `layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2` — inside the guidance's
  `rel_l2 <= 2e-2`, `max_abs <= 5e-3`; `layer 1` and `layer 2` report numbers without being judged,
  `layer 3 missing`, `logits missing`; tally 32 `differ`, 4 `reordered`, 12 `missing`. I read the
  capture's `ffn_moe_topk-0.bin` (40 bytes, i32) as `[71,215,32,286,309,130,342,160,46,226]`: same
  set as ours, one pair transposed, all ids distinct — `reordered` is the right word.
- **Hand plants (the tool's operators do not reach these).** `if (used != 0)` deleted → `a block
  whose gate keeps no expert runs its layer and reads no routing file` fails with `reached
  unreachable code` (`read_route`'s `assert(expected.len > 0)`), 498/499: the guard is load-bearing.
  `.match`/`.reordered` arms swapped → 497/499. Helper's subset arguments swapped in its test →
  498/499, so the helper's parameter direction is pinned. Item 1's guard deletion is the survivor.
- **Both equivalence claims hold.** For `errdefer layer.deinit(gpa)` (forward.zig:405) I read the rest
  of `walk_runs`: lines 406-409 are asserts and 410 a struct literal — no `try`, call or allocation
  after the errdefer, and an assert failure is a panic, so no error path runs it. For
  `errdefer gpa.free(expected)` (forward.zig:325) I read `model_layer.Buffers.from_slice`
  (`src/model/layer.zig:107-116`): it fails only on `memory.len == 0` or a length mismatch, and
  `layer_run` allocates `shape.total_elements` while `from_slice` asserts `total == s.total_elements`
  and `shape()` asserts `total > row_elements` (layer.zig:76), so `total_elements >= 1` and the two
  lengths agree; the earlier `errdefer gpa.free(ids)` owns the failing-`alloc` path.
- The two claims were **appended**, not rewritten (33 lines at `426d27f`, 35 now).

## Notes (non-blocking, no action asked)

- The mutation gate was informative this round: 70 planted, 68 killed, 19 rejected by the build, 2
  claimed — unlike a comment-only diff, "0 planted" is not what happened here, so the green
  `no-surviving-mutants` carries weight except where item 1 says it does not.
- Swapping the two arguments at the call site (`forward.zig:545`) is unpinable and provably
  equivalent: the gating keeps each expert at most once (`src/ops/router.zig:90-91` asserts a repeat
  id never reaches `step`, whose `ids.len == logits.len` bound forces distinct ids), and with the
  length guard the two lists have equal length, so "every id of A is in B" and "every id of B is in
  A" answer alike for two equal-length sets of distinct ids. The helper test pins the direction of
  the parameters themselves (plant above).
- `block_checkpoint` is now the tree's longest function at 65 lines (forward.zig:496-560) against
  `fn_lines_max` threshold 70; five lines of headroom, worth knowing before T-103 adds to it.
- `tests` rose 646 → 667 statically; the `zig build test` binary count is 499 in this tree, and it
  ran (a plant changes it), so the `tests-never-shrink` gate is not resting on cached steps.
- `fuzz_edges` in this round's `fitness.md` reads 823 against the plan's predicted 887; it is a
  `track` metric and varies between runs, so I treat the difference as noise, not a regression.
