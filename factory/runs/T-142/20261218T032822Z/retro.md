# Retro T-142 — Split `src/cli/forward_test.zig` by concern (approved, 1 round)

## Outcome

One round, approved, every gate green first pass, `plan_prediction_off: 0`. The builder moved the
3 185-line test file into six files by concern (838 / 722 / 792 / 340 / 329 / 283 lines, all under
the 1 000 cap), 4 914 diff lines over 7 files in one area, and `tests` went 822 → 823 by the one
block the allocation gate forced. The mutation pass reached 11 of 13 mutants on 785 skipped lines,
so the evaluation rests on ten hand plants of the moved tables and writers, all killed, plus a
declaration-by-declaration diff proving the change is a move.

## What went well

- The plan was measured and stayed true by editing itself in place: three `Revised during the
  build:` notes (§4's signature, §7's block count, §8's `fn_lines_max`), and the report quoted all
  four deviations with words `plan.md` holds — the orchestrator's journal prints no
  `deviation_problems` line, which is the T-102/T-135 lesson holding on its third test.
- The `allocation-failure-tests` interaction was found inside round 1 and fixed there rather than
  shipped as a failed gate: splitting moved allocation sites into `forward_fixture.zig`, whose
  writers can only be starved if they name their allocator, so `capture` took one and §4/§7/§8
  carried the note. The added block has teeth: the evaluator's `deinit` → `clearRetainingCapacity`
  plant fails it.
- The evaluation measured the move instead of reading it (base declarations paired with their new
  homes, plus a line-multiset diff: no table value, literal, assert or comparison changed), refused
  `run test cached` as evidence, and covered the 785 lines the tool never mutates with hand plants
  chosen for what the operators cannot reach — endianness in the writers, `image_file_bytes_max`
  off by one, a swapped block-0/block-1 residual pair.
- The prediction was exact. The evaluator's three differing keys are not defects: `plan_prediction`
  drops non-numeric keys and excludes `fuzz_edges` and the mutation rows precisely because two runs
  of one tree differ (`iterate.sh:1511`).

## What went wrong

- **The plan had no headings, so the document check went blind.** `plan.md` wrote the nine sections
  as the contract's own `1. **Goal**:` list items, not `## 1. Goal`; the note reads
  `sections that have no heading: §1 … §9` and `plan_problems: 1` on a plan that was complete and
  accurate. Cost zero rounds, but it killed the §-citation half of the check and pushed the record
  into `plan.md:42`, `:80`, `:107`, `:109` — line numbers into a document no reader has, the same
  stale-citation class the style contract bans in the tree. Third run with that exact line
  (T-056, T-062, T-077, T-079, T-082, T-107, T-136, T-140, T-142) and the second in the builder
  pipeline, where the contract's numbered list is what the role copies. Fixed in the builder's
  Guidance.
- **Dead file-scope aliases came through the split again.** The round's one nit, measured here:
  `forward_image.zig:17,18` (`check_model`, `print_tokens_model`), `forward_fixture.zig:15`
  (`write_report`) with the `report_module` import at `:12` that exists only to feed it, and
  `forward_walk_test.zig:20` (`mixer_run`) — every other mention of each name in that file is a
  comment. Zig does not error on an unused file-scope `const`, and no gate counts one, so only
  deleting the lines proves them dead. This is the second failure of the class T-141's retro named
  two days ago (its `Array_elements` alias) with an analyzer proposal already open, so it goes back
  as a recurrence, not as a fourth paragraph.
- **The report quoted the plan's number for the round's row.** Concerns says "`fuzz_edges` tracked
  842 -> 846"; this round's `round-1/fitness.json` measures 844 and its own table prints
  `844 | track | 842`. A prediction is a measurement of the plan's run, not of the round's, and
  `fuzz_edges` moves between runs of one tree — so the sentence was false in the record and true
  nowhere. The existing implementer lesson ("every fact in your summary comes from a command you
  ran", T-145) already covers it and the evaluator measured it; no prompt change for a report line
  that shipped no code.
- Minor, all caught, all zero cost: §4's invariant "`fixture` and `image` import no `cli` file" was
  false of the base file being split (they need `report.zig` and `forward.zig`'s `top_count`,
  `reference_token`), and the shipped tree satisfies `layering` and `import_cycles` anyway; §8's
  "`function_length` max 80" mistyped the gate's own 70; Deviation 4 counted three re-wrapped
  lines where four moved lines were re-wrapped. The evaluation also says "Ten planted, ten killed"
  over an eleven-row table — its own count, not the tree's.

## Changes made

- `factory/agents/builder.md` (3 998 → 3 979 words) — in the bullet that already tells the builder
  that the document check reads `§N.M` as a heading reference: the nine sections themselves need
  `## 1. Goal` headings, because the contract's `1. **Goal**:` list items print `plan_problems: 1`
  and leave only `plan.md:42` line numbers to quote (T-136, T-142). Prevents: a complete, accurate
  plan reported as defective, and a §-citation check that sees no sections. Paid for by deleting
  two bullets the appended files already carry — "A reply with no tool call ends your session…"
  (implementer.md states it at length) and "Call everything you declare…" (lessons.md, *All
  roles → Zig 0.17*, keeps the T-101 example and the `_ = &f;` anchor).
- `factory/lessons.md` — no change. Both real defects already have lessons (inert declarations
  under Planner; report facts under Implementer), and the inert-declaration shape has an open
  checker proposal rather than needing more prose.
- `fitness/manifest.json` — no change. `comment_ratio` 0.303 against 0.302 measured is ~25 comment
  lines of headroom and tightening it would exclude no honest round; nothing else this run ran
  with margin worth locking in.

## Proposals

1. **Recurrence, no new decision: gate dead file-scope declarations.** T-141 proposal 1 (the
   analyzer counts file-scope declarations nothing in the file reads, then a gate at zero) is open
   and unbuilt; T-142 merged five more lines of exactly that class. Every split task re-imports
   them — `forward_test.zig` is now six files and T-147 adds more tests to the 792-line
   `forward_walk_test.zig` — so this will recur until the checker exists.
2. **Print `mutants_skipped_lines` in the round's table.** The analyzer already measures it
   (`fitness.json` `.mutation.mutants_skipped_lines`, and `metrics.jsonl` `mutation.skipped_lines`)
   but no row prints it: here 785 of the round's 4 914 changed lines were never mutable, and the
   pattern repeats (T-103 172, T-105 113, T-156 179). A tracked row would tell a human reading the
   gate table that this round's green `no-surviving-mutants` covers 11 mutants, i.e. that the
   evaluation's hand plants are load-bearing, not a bonus. Human call: whether the table should
   carry another mutation row.
3. **Recurrence, no new decision: `allocation-failure-tests` placement.** T-142 handled the
   per-file rule inside one round (a writer module that allocates must name its allocator and carry
   its own `checkAllAllocationFailures` block), and T-159 (move `src/model/reference.zig`'s tests
   out) is blocked on the same rule with no such fix available — the tests are what it moves. The
   decision is the one already open in T-145 proposal 4 and T-157 proposal 3; nothing new to queue.
4. No new refactoring task from `factory/hotspots.sh`: the split this run did is the localisation,
   and the churning file it leaves — `src/cli/forward.zig`, 11 of the last 20 tasks — is already the
   subject of T-145 proposal 1 (split `print_tokens_model`, exactly 70 lines against the fixed
   ceiling).
