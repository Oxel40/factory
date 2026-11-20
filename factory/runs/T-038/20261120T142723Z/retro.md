# Retro T-038 — Dequantize rows of a model tensor (20261120T142723Z)

## Outcome

Approved in one round: every gate passed first try (fitness `exit 0`), 17 of the tool's 18 mutants
died and its one survivor is equivalent, and the implementer and evaluator independently reproduced
the real-model values and cross-checked them against the first 8 f32 of `tests/golden/quant/q4_k.bin`
(row 6143 works past 2^32; row 6144 and `maxInt(u64)` answer `RowOutOfRange`). The cost was all in the
plan phase: two planner attempts, 6798 s of planner time out of a 3 h 10 m run, and the plan the
implementer got had lost both its appendices.

## What went well

- The design was right the first time and provably so: divide-before-multiply in both range guards,
  `out` written by one `dequantize` call so a refusal leaves nothing partial, guard order
  (row price → whole rows → range) so `dequantize`'s `SizeMismatch` is unreachable and a `{0, 4}` row
  cannot divide by zero. The evaluator killed the multiply-first mutant by hand (`panic: integer
  overflow`) rather than trusting §4's claim.
- The fixture is pinned from independent sides: `attn_row_bytes == 2 · block_bytes(.q8_0)`,
  `builder.position == 126`, and `data_start`/`file.bytes.len`/`attn.data.len`/`norm.info.offset` read
  back off the parsed file; expected values are a formula on `(row, element)`, not a re-encode; every
  refusal test prefills `out` with the `unwritten` NaN and compares bits.
- The implementer absorbed a broken plan instead of hiding it: Deviation 1 says the appendices are
  absent and quotes the file's last lines; Deviation 2 pinned the "ten lists" table at `lists.len == 11`
  rather than picking one of the plan's two counts; Deviation 3 replaced a typed byte index with
  arithmetic (`2 * attn_row_bytes + 34 + 1`). All three were checked true by the evaluator.
- Scope held: two files, exactly §3's, with §9's out-of-scope list intact, and `inspect` stayed
  byte-identical to `fitness/holistic/inspect.expected`.

## What went wrong

1. **A typed title line threw away a complete plan (38 minutes).** Attempt 1's plan was whole — 733
   lines, §1–§9, verbatim code under §5.1–§5.4, no dangling cites — and its second non-blank line was
   `## T-038: Dequantize rows of a model tensor` **with a trailing period**. `plan_names_task`
   (factory/iterate.sh:252) compares that line to `head -n 1 task.md` as an exact string, so the
   attempt was reported as "planned another task". The wrong-task branch, unlike the incomplete branch,
   keeps no copy of the plan, so attempt 2 started from nothing. Root cause: the title was typed rather
   than copied, and the retry note blamed the planner for inventing a task, which is why nobody
   recognised that a good plan had just been deleted.
2. **The plan tail was lost again — fourth time (T-032, T-034, T-036, T-038).** Attempt 2 spent 74
   minutes on the scratch copy and issued its *only* plan write at 16:19:48, one `write` call of 390
   lines / 26,355 chars, ending at the bare heading `## 10. Appendix A — src/quant/dequantize.zig
   (finished additions, verbatim)`. §11 was never reached, and the stall watchdog stopped the agent 59 s
   later, so there was no chance to append. Its context had compacted three times (15:25, 15:47, 16:04).
   The rule against one-call plans *was* in the planner's guidance, buried in the middle of a 20-line
   bullet, and it did not say the first call must happen early.
3. **The missing appendices cost less than they could have, but they cost something.** §4's signatures,
   §5's template and §7's names were enough, so no round was lost. What did happen: two plan claims
   became uncheckable and wrong — §7 test 8 says "ten lists" and enumerates eleven, §7 test 7 asserts
   `data[137]` where the byte that holds 0x42 is 171 — and §8's predictions (`loc` 11178,
   `assert_density` 2.1795, `print_row` 16 lines) were measured on a scratch tree the implementer could
   not see, all three off.
4. **One false comment shipped** (`src/quant/dequantize.zig:683-686`, now a nit on T-051): "2^32 rows
   of 68 bytes is 275 gigabytes" (292 GB; 275 is 2^32 × 64, the stride the guard refuses) and
   "maxInt(u64) × 68 wraps to 92, well inside the tensor" — Zig traps on overflow in Debug, it does not
   wrap, and had it wrapped the product would be 2^64 − 68. Both numbers were recalled, not computed.
5. **The new CLI print path has no test and cannot get one inside this task.** The mutation tool plants
   nothing in `print_row` (no plantable operator), and both hand mutants that change *which* values
   print (`@min` dropped, `values_printed` 8 → 7) survive the whole suite; §9 forbids a CLI integration
   test. So M2's read path is verified once, by a command run by hand.
6. Not a defect, worth recording: `assert_density` fell 2.1964 → 2.1667, the closest it has been to the
   fixed 2.0 gate, because the new product functions carry only the asserts §4 names.

## Changes made

- `factory/agents/planner.md` (Guidance): new bullet — put `task.md`'s title line on disk with a
  command (`head -n 1 <run>/task.md` in the same command that creates the file), never by typing it,
  with T-038's 38 minutes as the reason. Prevents: a complete plan discarded because of punctuation.
- `factory/agents/planner.md` (Guidance): promoted the plan-assembly rule to its own early bullet —
  §1–§9 plus the `fitness-prediction` block in a first call **well before minute 30**, then one
  `cat >>`/`edit` per long code block, then read the disk (`tail -20 plan.md`, `grep -n '^#'` against
  `grep -n '§'`, every cited section must have a body). Prevents: the truncated tail, now four times
  running. The same guidance's old copy of that rule was cut down to a pointer, so the file got no
  longer while the rule got louder.
- `factory/agents/retro.md` (Guidance): when `planner_attempts` is 2 or planner seconds jump, read
  `$FACTORY_STATE/sessions/<id>/` before changing anything — the orchestrator's note names the symptom,
  not the cause. Prevents: a wrong lesson ("the planner invents tasks") instead of the cheap fix.
- `factory/lessons.md` (All roles, Zig bullet): `*` and `+` trap on overflow (`panic: integer
  overflow`) instead of wrapping, so a comment claiming a product "wraps to 92" is false. Prevents:
  this run's nit. Two bullets were compressed to stay at the 150-line limit.
- `fitness/manifest.json`: **no change.** The only tightening candidates are fixed style limits
  (`fn_lines_max` 48 of 70, `line_length_max` at 100/100, `assert_density`), and `allocation_sites`
  went 2 → 3 this task, so gating it would be a false failure on a legitimate CLI row buffer.

## Proposals

1. **factory/iterate.sh: stop losing a plan to a title typo.** `plan_names_task` (line 252) exact-matches
   the plan's second non-blank line against `head -n 1 task.md`; compare after trimming trailing
   punctuation, or match the `## T-NNN:` id, and keep the rejected attempt as `plan-attempt-1.md` in the
   wrong-task branch as well (only the incomplete branch copies it, line 151), so the retry patches one
   line instead of replanning for 38 minutes.
2. **Keep the planner's scratch diff in the run journal.** After the plan phase, run
   `git -C "$TMPDIR/…" diff > factory/runs/<task>/<stamp>/plan-scratch.diff` and point the implementer at
   it. T-038's planner had already compiled the finished 823-line `dequantize.zig` in
   `$FACTORY_STATE/tmp/planner-20261120T150531Z/T038` (still on disk now), and the implementer rebuilt
   the same two files from prose because that work was unreachable from the worktree. This is the
   general fix for a lost appendix, not a prompt reminder.
3. **A holistic gate for the row CLI, next to `inspect_real_ok`:** `dequantize_real_ok` pinning the
   eight `{e}` lines of `app dequantize <first shard> blk.0.attn_gate.weight 0` and the non-zero exit of
   an out-of-range row. Needs a `fitness/holistic/` expected file and a metric, so it is human work;
   without it `print_row`'s choice of values is untested, and M2 will read weights through the same call.
4. **Seed `tests/equivalent_mutants.jsonl`** with the equivalents already judged (this run's
   `run_end` postcondition at `src/quant/dequantize.zig:126`, and `@divExact` → `/` under the `%`
   guard). The `no-surviving-mutants` gate landed after this base, so the next task that edits those
   lines will fail on a mutant a human and an evaluator have both already called equivalent.
