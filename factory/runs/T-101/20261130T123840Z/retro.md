# Retro T-101 — The DeltaNet mixer for one token (attempt 20261130T123840Z)

## Outcome

Approved on round 3 after two REVISEs; 12:38:46Z start, 18:18:30Z APPROVE, 5 h 40 m wall clock.
Planner 4 189 s in one attempt with `plan_problems: 0` and both appendices applied; implementer
13 478 s over three rounds, **rounds 1 and 2 killed at the 4 800 s cap with no report** (9
compactions); evaluator 2 012 s, run only in round 3. Round 3: every gate green, 71 of 72 mutants
killed, one `errdefer` mutant claimed equivalent and verified, `## Nits` **None**.

## What went well

- The fenced half of the task was free. `git diff 5430d4e..HEAD -- src/model/delta_net.zig` (the
  evaluator's own check) moves only comments, fixtures, tests and two new tests: Appendix A's 756
  fenced lines went into the tree as written and needed no round of their own.
- The evaluator was the round's real gate: 15 hand plants (the tool reaches no argument swap and no
  float constant — plants 2, 3, 4, 9, 11 all die only by hand), the `errdefer` equivalent claim
  verified by plant 15, and an audit of all five report Deviations that caught three false ones.
- Round 3 finished inside its cap (4 090 s) and both closed round 2's gates and wrote the two §7
  cases no fence held (items 5 and 6).

## What went wrong

1. **The plan fenced two of its three §3 rows.** `src/cli/forward.zig` went 661 → 1 208 → 1 702 →
   1 689 lines: +1 028 lines typed by hand, dictated by one §3 clause ("fill that block's layer
   line") and one §7 sentence (case 11). The two sessions that wrote it are the two that died at the
   cap; their last entries are work, not a stall — round 1's last call is a python patch at 15:08:34
   against a 15:08:44 cap, round 2's is the fitness runner at 16:32:28 against 16:33:03. Each capped
   round also spent itself on verification: 22 `zig build test`, 4 full `fitness/run.sh`, 1 mutation
   pass.
2. **§8's `allocation-failure-tests` row hid a missing prerequisite.** Its whole handling is "it
   already holds a `checkAllAllocationFailures` test; extend it". At the base `forward.zig` had no
   tensor-bearing image at all — the evaluator checked: its report tests drove `write_report`
   directly — and the tree's synthetic-GGUF writers each cover a different subset
   (`src/model/testing.zig:build_fixture` metadata only, `src/model/weights_test.zig:fix_file` a
   tensor table with no metadata entries, `src/quant/testing.zig:build_fixture_file`). Once the CLI
   lines changed, `no-surviving-mutants` planted ~40 mutants on them and each kill needed that
   image. A whole fixture was priced as one table row.
3. **Appendix A shipped a declaration nothing calls.** The fence declares `fn small_mixer(...)` at
   its line 468 and then drives the `Fixture` struct everywhere, so `small_mixer` occurs once in the
   fence and once in the applied tree (`git show f3d0f5b:src/model/delta_net.zig | grep -c
   small_mixer` → 1). Zig never analyzes an uncalled declaration, so every mutant on its nine
   parameter lines was unkillable: 18 of round 1's 27 survivors sit at `delta_net.zig:466-474`, and
   deleting the function in round 2 dropped `mutants_planted` from 91 to 72. Round 1 was a REVISE on
   its 9 remaining survivors anyway (6 in `forward.zig`, 3 real ones in `delta_net.zig`), so the dead
   function did not cost the round — it tripled the fix inside the round that then timed out.
   `appendix_problems` ran `zig ast-check`, which parses and compiles nothing: `plan_problems: 0`.
4. **The `fitness-prediction` block was typed, and the plan says so.** §8 ends "Fitness prediction
   (measured on the scratch tree with every appendix applied): not run yet", §3 says "Not run: the
   comment-line counts of each fence", and the block is still there with 16 typed numbers —
   `plan_prediction_off: 5` (`loc` 30 400 against 31 498, `tests` 626 against 630,
   `allocation_sites` 7 against 9, `comment_ratio` 0.308 against 0.304, `assert_density` 2.01
   against 2.0026). `prediction_problems` only compares a prediction with the **base** and needs a
   move above max(base/4, 20), so a 1 833-line delta from the base is inside its slack and it stays
   silent. This is T-116's shape, and the planner prompt already bans `not run` in a finished §8.
5. **§7's prose contradicts the plan's own fence**: "one small head (`group_count` 1,
   `time_step_rank` 1)" against Appendix A's two key heads and three value heads. The fence is right
   and the evaluator says so; nothing cost anything, but no checker sees plan-vs-plan disagreement
   (T-080's shape).
6. **Three of the round-3 report's five `## Deviations` cite text the plan does not hold.** All
   three blame the 12-line Appendix B (`src/model.zig`) for: a test name that is not in `plan.md`
   (and not in any appendix), `image_file_bytes_max = 12288` which was round 1's own line, and an
   assert the implementer wrote itself and then deleted for the gate. The real changes are genuine
   and the evaluator accepted them; the false sentences are the fourth run of this shape after
   T-062, T-085 and T-082-era reports, so it belongs as a checker, not as a fifth prompt paragraph.
7. **One file outside §3** — `src/model/reference.zig`, `const` → `pub const
   residual_name_bytes_max` — exists because the fenced file reads that constant across an area
   boundary. Smallest compiling change, accepted by the evaluator; the need was created inside a
   fence that was never compiled.
8. **`assert_density` 2.0026 against the 2.0 floor** is the contract and the gate arguing, not the
   implementer: §4's "at least two asserts in each" helper produced the length postconditions the
   evaluator names (`conv_out.len == s.conv_columns`, `zero_state`'s per-value `assert(value.* ==
   0.0)` after `@memset(value, 0.0)`). Deleting three fails the gate. The metric is `fixed: true`, so
   this is a human call (Proposals).
9. Context, for fairness: the builder pipeline (commit `6c6a938`, "one session plans and builds
   round 1") merged at 14:31Z, in the middle of round 1. The plan→apply→implement handoff that made
   this run expensive was being retired while it ran. I change no prompt for that.

## Changes made

| file | change | failure it prevents |
|---|---|---|
| `factory/lessons.md` (All roles, Zig) | "Zig compiles only what is referenced" now names the consequence: a declaration nothing calls also makes **every mutant on its lines unkillable** (T-018's anchoring rule kept; T-101's 18 of 27 cited). | A round spent on survivors no test in the repository could ever kill. |
| `factory/lessons.md` (Planner) | "Nothing declared may be inert" now says why the fence check did not catch it: `zig ast-check` parses, never compiles, and the example is the fence's own second fixture builder. | A plan that passes with `plan_problems: 0` while its fence ships a dead helper. |
| `factory/lessons.md` (Planner, new) | A §8 row that orders an existing test extended names the fixture that extension needs, grepped for at the base — T-101's `allocation-failure-tests` row needed a tensor-bearing model image the tree did not have, and the CLI file grew 661 → 1 689 unfenced lines over two capped sessions. | A one-line fitness-risk row turning into ~1 000 lines of hand-written fixture during a REVISE round. |
| `factory/lessons.md` (trims, to stay inside the cap: 1 796 words) | Removed the two Zig std traps now covered elsewhere (`std.mem.readInt` slicing, container-scope `comptime { assert(x); }`), the `symmetric counts` clause, the `_ = @import` hand-plant example, and the T-114/T-119/T-115/T-116 example fragments; short rewordings in the tolerance, Facts and validator lines. | Word-limit pressure, not a failure. |
| `factory/agents/planner.md` | Deleted the false fact "it does not run mutation passes (that is the evaluator's check on the real code)": the `no-surviving-mutants` **gate** runs one in round 1, on the applied tree. Pre-flight list now runs `zig ast-check` on the extracted fence **and compiles it in the scratch tree**. | A planner that never sees a fence defect the round will pay for, and a fence that parses but needs an unplanned `pub` in a file §3 does not list. |
| `factory/agents/builder.md` (Guidance) | Two bullets: call everything you declare (uncalled → never compiled → every mutant on it survives), and price the fixture before ordering a test extended — such a fixture goes in the shared test helper, not a fourth synthetic-GGUF writer in the file under test. | Both §3 costs above, in the pipeline that is now the default. |
| `fitness/manifest.json` | **No change.** Every margin this run left is a `fixed: true` style limit (`fn_lines_max` 65 against 70, `line_length_max` 100 against 100, `assert_density` 2.0026 against 2); the non-fixed margins (`comment_ratio` 0.304 against 0.315, `fuzz_edges` 845) are not what this run's cost came from, and tightening the comment cap would buy deleted comments, which is the wrong lesson. | — |

Hotspots considered (`factory/hotspots.sh report .`): `src/cli/forward.zig` is first by lines
changed (2 tasks, 1 761 lines, complexity 56, max 7 per function, "churning, simple" — not the
refactor quadrant), and the only 3+-task cross-area pair is `src/model.zig` ×
`tests/equivalent_mutants.jsonl`, which is registration plus the mutation ledger and is benign. The
refactor worth doing is over the fixture, not over the complexity — it is Proposal 5.

## Proposals

1. **Checker for unreferenced container-scope declarations, in the plan's fences.** Cheap form in
   `appendix_problems`, which already extracts each fence: for each `fn NAME(` in a whole-file
   block, count `NAME` inside that block; one occurrence means declared and never called. Stronger
   form: compile the extracted whole-file appendices in a scratch tree (`zig build test`) instead of
   `zig ast-check`. Price: T-101's fence put 18 survivors on `delta_net.zig:466-474` that no test
   could kill (deleting the function took `mutants_planted` 91 → 72), and the same compile would have
   surfaced the `residual_name_bytes_max` visibility need inside §3 instead of beside it.
2. **Two prediction checks in `plan_problems`.** (a) A finished plan that still says `not run` in §3
   or §8 while a ```fitness-prediction block is present. (b) Compare `plan_prediction` with
   `plan_actual` — both are already in the `metrics.jsonl` row — with a small per-metric slack,
   instead of only `prediction_problems`' base-vs-max(base/4, 20) rule, which needed a 7 416-line
   move to speak about a 1 833-line task. Also make the planner's block piped from the run's JSON,
   as the builder contract already requires.
3. **Report checker for Deviations that cite an appendix.** For each `Appendix X` in `## Deviations
   from the plan`, `grep -F` each backticked identifier and quoted sentence the Deviation attributes
   to it against that appendix's fenced block, and report a miss. Fourth run of this shape (T-062,
   T-085, T-082-era, T-101); per the lessons rule this is a gate, not a longer paragraph.
4. **`assert_density` that counts only killable asserts, or drop the "at least two per function"
   clause of the planner/builder contract.** The pair produced four postconditions the evaluator
   could name and no input can break, at density 2.0026 against a floor of 2. The manifest marks the
   metric `fixed: true`, so only humans may move it.
5. **Backlog, localizing refactor: one synthetic model-image builder.** Put metadata + tensor infos
   + aligned data in `src/model/testing.zig` beside `build_fixture`, drive `src/cli/forward.zig`'s
   tests and `src/model/weights_test.zig:fix_file` from it, and delete `image_file` from
   `src/cli/forward.zig`. Evidence: three writers with three meanings of "complete" (four counting
   `src/quant/testing.zig:build_fixture_file`), `forward.zig` first in the churn table, T-101's +1
   028 lines. Land it **before** the next M3 mixer wiring task, which will otherwise re-grow the same
   1 689-line file; that task must also recount `image_file_bytes_max` 7940, pinned by
   `expectEqual(@as(u64, image_file_bytes_max), image_bytes)`.
6. **M3 task sizing under the builder pipeline.** T-101 cost 4 189 s of planning plus 13 478 s of
   building — two sessions killed at the 4 800 s cap while working, 9 compactions — for a
   1 907-line diff whose product half is ~400 lines and whose fixture half is ~1 400. One builder
   session gets `TIMEOUT_BUILDER_S=7200`. Either split mixer tasks at the fixture boundary (mixer +
   unit tests | CLI wiring, with Proposal 5 landing first) or raise that cap: the contract's ~300
   changed-product-lines split rule covers the product half and counts fixtures as free, which this
   run shows they are not.
7. **Optional: a plan-vs-plan contradiction check** — grep each expression the plan's prose quotes
   against its own fenced blocks (§7's `group_count` 1 against the fence's two key heads here). It
   cost nothing in this run; it is the T-080 shape, and no existing checker sees it.
