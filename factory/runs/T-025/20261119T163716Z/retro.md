# Retro — T-025 (Follow up the evaluator nits from T-023), approved after 2 rounds

## Outcome

Round 1 applied the plan's five edits (four comments rewritten, two stray `192` literals named
`dup_data_start`, one decision recorded), passed every gate, and hit the plan's
`fitness-prediction` exactly (`loc` 6023, `tests` 124, `vacuous_asserts` 0). The evaluator still
revised it: one comment the **plan dictated** stated a false layout relation about the fixture it
had just renamed. Round 2 changed two comment lines and was approved; cumulative delta is 17
insertions / 13 deletions over the five files §3 names.

## What went well

- The plan predicted its metrics to the digit and moved nothing else: asserts 339 → 339, no test
  added, renamed or deleted, `assert_density` unchanged. Planner 646 s, implementer 585 s, no
  stalls, no path violations.
- The implementer caught two of the plan's own contradictions and repaired them as reported
  deviations rather than rounds: §4.6's dictated comment held the literal `alignment_max == 4_096`
  while §7 required `grep -n 'alignment_max == 4_096' src` to return nothing, and §4.3/§7's account
  of where "widest" appears was wrong about the tree. It also probed `dup_data_start = 193` in a
  scratch copy to show the renamed literal stays test-visible.
- The evaluator did exactly the job this task is made of. The mutation tool planted **0 of 0**
  mutants (every non-comment line touched sits inside a `test` or `comptime` block), so it
  hand-planted 11, judged all 3 survivors as equivalent with reasons, and found the blocker by
  reading the same test's `expectEqual(@as(u64, 0), t.offset); // not second_offset`. In round 2 it
  proved the replacement comment *true and pinned* by experiment (`data` 32 bytes longer fails the
  slice comparison) instead of by reading.

## What went wrong

1. **A dictated comment is a claim, and the plan verified it against nothing.** §4.5 wrote
   `const second_offset: u64 = dup_data_start; // the second tensor sits exactly at that start`.
   A tensor's `offset` is relative to `data_start`, so equal numbers put that tensor's bytes at file
   bytes 384..528; the tensor at the data start is the *first* one. The plan's prose carried the
   same belief ("the fixture deliberately puts the second tensor exactly where the data section
   starts"), so it never went to the line that contradicts it. Root cause: the scratch copy verifies
   compile + metrics, and no fitness function measures whether a comment states a fact — for a
   comment-only task, the plan is the only reader of both prose and code, and it read neither closely.
2. **Same class, second instance, shipped as a nit.** §4.6's comment says the alignment loop "would
   also fail on a bad ceiling, because `read_alignment` refuses what is not a power of two or is over
   the ceiling" — the loop walks only values ≤ the ceiling, so that clause can never fire, and an
   8_192 ceiling leaves it green. Two false facts in a task whose entire deliverable was true
   comments.
3. **§7's greps were predictions, not measurements.** §4.3 listed the other "widest" sites as
   `tensor_type.zig:38/42/45` and `metadata.zig:59` (that file has one `widest`, the one being fixed;
   `metadata.zig` has none), and §7 predicted "3 lines with `Units:`". Cost: deviations and
   re-verification, not a round — but §7 would also have reported a false failure to the evaluator.
4. Invisible in the metrics, worth knowing: `mutants_planted: 0` for comment-only tasks is expected
   (`fitness/analyzer/src/mutants.zig` mutates product code outside `test`/`comptime`), so
   `mutation-score` carries no signal for this task family. The evaluator covered it by hand.

## Changes made

- `factory/lessons.md` (Planner) — new lesson: a comment the plan dictates is a claim judged exactly
  like an assert; compiling the scratch copy proves nothing about it, so for each one name the line
  that makes it true and give a stated position its coordinate system (a tensor `offset` is
  `data_start`-relative). Prevents: round 1's blocker and any repeat in a comment/typo/nit task.
- `factory/lessons.md` (Planner) — merged into the "never write a number from mental arithmetic"
  lesson: §7's greps are predictions too — run each over the current tree, copy the real output, and
  never dictate text holding a string one of your own greps forbids. Prevents: this run's two
  deviations and §7's would-be false failure.
- `factory/lessons.md` — pruned the sweep lesson to point at the `history_refs` gate instead of
  restating its grep (the analyzer owns that pattern now); net file length 150 lines, the hard limit.
- `fitness/manifest.json` — nothing. This run moved no metric to ratchet, `history_refs` sits at 11
  under a `no_increase` gate pending T-026, and the remaining numeric gates are `fixed` style limits.

## Proposals

1. **Confirm `real-model-inspect` actually measures, then gate it.** It is `advisory` and T-025's two
   rounds recorded `inspect_real_ok: null` — the check landed in commit `5a91600` after round 1
   started, and neither round's run emitted the key. It is also the *only* coverage
   `model_files.open`/`close` and `deinit`'s two preconditions get (this task's nit 4, and the gap
   T-018's lesson records). First verify it runs green under `run_fitness`, whose `env -i` does not
   pass `FITNESS_MODEL` and whose `guard` allows only the zig cache, the analyzer and `$TMPDIR` —
   reading an 83 GB model through that sandbox is untested. Then raise it to a gate.
2. **Decide whether nit 4's "CLI-level holistic check" is a new backlog task or already covered** by
   `fitness/holistic/inspect.expected` once it runs. Both the implementer and the evaluator asked for
   it; `BACKLOG.md` is human-owned.
3. **No fitness function for comment truth.** Nothing the analyzer measures captures it, and counting
   comment prose would flag style, not falsity. Keep it the evaluator's judgment (it found this one)
   plus the new planner lesson.
4. **Report clarity, not a threshold:** make the mutation section say "no product lines changed" when
   the base diff touches only comments, `test` and `comptime` blocks, so a `0 of 0` row is not read as
   a missed run.
