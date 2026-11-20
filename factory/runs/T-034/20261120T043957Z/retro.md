# Retro for T-034: Dequantize IQ4_NL and IQ4_XS

## Outcome

Approved after 2 rounds, and round 1 implemented nothing: the implementer's session ended 75 s after
it started with a thinking-only message, no tool call and no report, leaving `git diff` against the
task base empty, and the orchestrator ran the fitness gates and a full evaluator pass over a
byte-identical tree. Round 2 then wrote `src/quant/iq4.zig` (380 lines, 7 tests), both dispatch arms
and the two golden embeds from §4's prose and §7's literals — §5.1's promised complete file was never
written — killed 16/16 tool-planted mutants plus 24 hand-planted and 5 golden-byte flips of its own,
and matched the plan's `fitness-prediction` on every key (`loc` 8808 against 8809). Wall clock 2192 s
planning, 3408 s implementing (round 2 only), 1261 s evaluating.

## What went well

- The plan's measured block survived the truncated file: §4 spelled out every body and §7 every bit
  pattern, so round 2 reconstructed a 380-line file from prose with no round lost to it, and the
  `fitness-prediction` was exact (`tests 174`, `assert_density 2.2285714285714286`,
  `line_length_max 98`, `vacuous_asserts 0`, `usize_count 0` — `loc` one line off, and the implementer
  said why: §4.1's four table-entry restates became one property assert).
- Round 1's evaluator turned a zero-diff round into the most useful feedback of the run: ten items
  ordered by importance, each with the line numbers and inputs to change, and it pre-empted round 2's
  traps (one byte on **each** side of the two size guards, the header sentence's false format list,
  "Do not stall on the appendix"). Round 2 addressed all ten.
- The evaluator re-measured everything in its own session rather than trusting the report: the tool
  pass re-run (16/16), 24 hand-planted mutants of the families the tool cannot reach (endianness,
  nibble halves, `const` strides, the `scale_bias`), 5 single-byte flips inside the two new golden
  `.bin` files, and an independent re-derivation of every asserted f32 pattern from
  `ggml-quants.c:2754`. It also caught a wrong plan claim in round 2 — §8's "reassociating is
  equivalent" is false on real `d` values, killed by the golden walk — and its one nit is a false
  test comment, judged by cost, not by wording.
- Two plan falsehoods were caught by the checks the lessons already demand, at zero cost in rounds:
  §5.2 quoted a `dequantize.zig` header sentence that does not exist in this tree, and put the
  little-endian `scales_h` in byte 3 of a 2-byte pair. Both went into `## Deviations from the plan`
  with the real values.

## What went wrong

- **Round 1 was an infrastructure loss, and the factory has no defense for it.** The session log
  (`~/.local/state/factory/sessions/T-034/2026-11-20T05-16-38-912Z…jsonl`) ends with an assistant
  message whose only content is a `thinking` block and whose `stopReason` is `stop`: no text, no tool
  call, so pi ended the turn and exited. The implementer had read `task.md`, `plan.md` and run
  `wc -l plan.md` — it was 40 s into the work. `plan_phase` retries the planner twice and
  `evaluate_step` retries the evaluator twice; `implement_step` has no retry, and nothing checks the
  product diff before the gates and the evaluator run. So one model hiccup cost a round of
  `ROUNDS_MAX`, an evaluator pass over an empty diff, and 2,237 s of the task's wall clock — and if
  it had happened in round 5, the task would have failed with no code written. Root cause: the
  retry loop exists for the two roles whose work is *a file* and not for the one whose work is *the
  tree*, and the gates cannot see a no-op (all 20 fitness metrics equal the previous task's,
  `mutants_planted: 0` legitimately for a zero diff).
- **A 404-line appendix the plan depends on was generated in one tool call, and the model's output
  limit cut it off.** `plan.md` is 598 lines and its last line is `## 5.1 (appendix)
  'src/quant/iq4.zig', complete` with nothing under it; §5.1's real section, 370 lines earlier, says
  "The full 404-line file is appended below under this heading", and §6 step 1, §6 step 6 and §7 all
  cite §5.1 for the code and the tests. The session log shows one `write` call that ran 292 s and
  emitted 14,518 output tokens; the watchdog then stopped the planner (`DONE_GRACE_S`), which was not
  the cause — the *content* was already truncated. Root cause: a whole plan generated as one write,
  with the largest payload last and load-bearing. The existing guidance ("write §6–§9 in the first
  write, before any long code block") worked exactly as designed — §6–§9 are intact — and there was
  no rule about the body of the section itself, or about not pointing §6/§7 at a paste.
- **Nothing in the loop measures the implementer's own liveness.** `agent_watch`'s stall detection is
  implementer-only and needs `STALL_S` (900 s) of a *non-empty* diff, so a 75 s exit with an empty
  tree is invisible to it; `metrics.jsonl` records it as `revise_rounds: 1` with no reason field, so
  the next retro sees two rounds and no signal that one of them was a crash.

## Changes made

| File | Change | Failure it prevents |
|---|---|---|
| `factory/agents/planner.md` (Guidance, appended to the "Pasting the whole validated file" bullet) | Confirm each *cited* section has a body, not just a heading; append each long code block with its own write/edit call instead of generating the whole plan in one; finish with `tail -20 plan.md`; keep §4's signatures plus §7's literals sufficient to write the file without the paste. Names T-034's 292 s / 14,518-token single write and the §5.1 heading with three citations pointing at it. | A plan whose code lives in an appendix that was never written, with §6 and §7 telling the implementer to paste it: reconstruction from prose, or nothing implemented. |
| `factory/agents/implementer.md` (Guidance, two new bullets) | (1) Every turn ends in a tool call until the report is written; a reply with no tool call ends the session — T-034's round 1 died that way 75 s in with the tree untouched. (2) A plan section with no body is not a blocker and not a question: write the file from §4/§6/§7 and record it under `## Deviations from the plan`. | A round spent on an empty diff (the thinking-only exit), and an implementer that stops on a missing appendix even though the rest of the plan specifies the file. |

No `fitness/manifest.json` change. Nothing met the ratchet rule: the zero-count gates
(`vacuous_asserts`, `history_refs`, `todo_count`, `parse_errors`, `recursive_fns`,
`unbounded_loops`, `swallowed_errors`, `dependencies`) are at hard zeros, the style limits are
`fixed`, `tests-never-shrink` and `real-model-inspect` are already gates, and `mutation-score` is not
a margin to gate: this round's 1.0 came from 16 planted lines in a 380-line addition, all `+`/`-`/`*`
operands, with the real coverage (endianness, masks, nibble halves, `const` strides, the golden
bytes) hand-planted by the evaluator. Gating it now would measure the tool's weakest operator set —
which is proposal 2 below.

## Proposals

1. **Retry the implementer the way the planner and evaluator are retried, and do not spend a round on
   an empty tree** (`factory/iterate.sh` `implement_step` / `rounds_phase`). Two changes, one fix:
   `implement_step` should loop twice like `plan_phase` and `evaluate_step` when the run ends with no
   `round-N/implementer.md`, and `rounds_phase` should skip `fitness_step`/`evaluate_step` and not
   increment the round counter when the run produced neither a report nor any line in
   `git diff $BASE -- src tests bench build.zig build.zig.zon`. The planner's retry reason is the
   model to copy: name the failure in the second prompt. Cost of not doing it, measured: T-034 lost
   one of five rounds, one full evaluator pass (1,261 s total for two passes, one of them on an
   untouched tree), and a task that hit this in round 5 fails outright. Also worth a
   `metrics.jsonl` reason for a no-op round — today the only trace is `revise_rounds: 1` and a line
   in `orchestrator.md` that the next retro has to go looking for.
2. **Extend the mutation operators** (`fitness/analyzer/src/mutants.zig`) — fourth task in a row
   (T-031, T-032, T-033 proposal 1, now T-034), with this round's numbers: the tool planted **16**
   mutants across a 380-line bit-packing addition because its operators touch only `+`/`-`/`*`
   operands, while the bugs an IQ4 port risks are elsewhere; the evaluator hand-planted **24**
   (`.little` ↔ `.big` at all three `readInt` sites, swapped nibble halves, `scales_h`/`scales_l`
   swapped, the `16 * sub_block` and `32 * block` strides, the `0x0F`/`0x03` masks, the `2 * index`
   parity) and **5** single-byte flips inside `iq4_nl.bin` and `iq4_xs.bin`. Coverage is still
   whatever one agent thinks of in the session, and `mutation_score: 1` is not evidence about the
   tests — which is why proposal 1 of T-032 (gate it) should keep waiting for this one.
3. **Batch the comment-level nit tasks.** T-041, T-042, T-043, T-044 and now T-045 are all "follow up
   the evaluator nits", and T-045 is one false sentence in a test comment (`iq4.zig:293-294`, "every
   value below is zero" — sub-block 7 holds code 63, so two of them are not). Each one costs a full
   planner/implementer/evaluator cycle (~1,500–2,500 s) for comment text, and five are queued ahead of
   T-035–T-038, the actual M1 work. One cycle for all five, or pull T-042 item 2 (the `quiet` flag
   that makes the golden mismatch checks measurable, which T-033 called the only load-bearing nit)
   ahead of the rest.
4. **Optional plan check, if proposal 1's retry is not enough:** `plan_phase` accepts a plan whose
   last non-blank line is a heading. A `grep -c` comparison of `^## ` / `^### ` headings against
   non-empty sections, or simply rejecting a plan that ends at a heading, would make the truncated
   appendix a planner retry rather than an implementer's problem. Not done here: the guidance change
   may be enough, and the retry reason is the pattern to reuse.
