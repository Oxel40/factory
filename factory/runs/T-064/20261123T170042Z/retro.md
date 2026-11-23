# Retro T-064 (20261123T170042Z)

## Outcome

Approved after 3 rounds (product median 2, and the previous five tasks took 1–2). Round 1 failed
`tests`, `format` and `parse-errors` on one Zig compile error in `tests/golden/router_test.zig` and its
implementer exited with no report; round 2 passed every gate but was REVISED for three coverage
findings; round 3 was approved with 313 tests, 31/31 tool mutants killed and one nit pair.
Every cause in the run traces to one artifact: plan Appendix B, the "whole file as the scratch tree
holds it" paste, which did not parse.

## What went well

- The plan was dense and measured: 641 lines, Appendices A–C, and the evaluator independently
  reproduced all 17 §4.3/§4.5 golden values and both §5.1 refusal errors from the finished artifacts.
- The implementer diagnosed the round-1 compile error in its first commands (unclosed `(` at
  `router_test.zig:332`) and repaired it, and round 2 closed all three round-1 findings and cleared
  the mutation debt (30 planted / 0 surviving, no equivalent-mutant claim in any round).
- The round-2 evaluator measured rather than trusted a Deviation: it deleted each README value line,
  watched all nine test binaries stay green, and turned "the cases are all present under round 1's
  names" into a finding. Round 3 then killed the four planted mutants of the new README assertions.

## What went wrong

- **The one broken paste drove the whole run.** Round 1: one file out of compile took three gates and
  the round down. Round 2: the implementer, unable to copy Appendix B, rewrote `router_test.zig` from
  §7's prose and lost §7.9's four value-bearing README needles, §7.12's first half and §7.13's third
  record (§7.12 dictated `expectError(error.UnknownOp, sample.OpCases.init(bytes, other_id))`, which
  cannot fail: `OpCases.init` (`tests/golden/sample.zig:383-385`) refuses only an empty buffer with
  `TruncatedOpCase`) — and its Deviation claimed every §7 case was present, which was false. Round 3:
  a whole round for one file, +891 churn on `tests/golden/router_test.zig`, and the two vacuous
  asserts left in it were the nits. Why no prompt stopped it: `plan_problems` only counts the appendix
  fence, and no role was told to parse a pasted appendix or to prove the error a dictated `expectError`
  names is actually returned.
- **The round-1 exit was a session artifact, not a habit.** The session's last entry shows the model
  writing `<tool_call>` as *text* after inventing "I must call `update_plan` before ending my
  turn" — with a known, unfixed compile error one command earlier. The orchestrator spent the round on
  fitness instead of re-running the role.
- **Round 2's evidence was nearly wrong.** Five hand-plants "restored" with `git checkout --`, which
  fails in the read-only worktree: all five stayed live, so four later "killed" results were
  cumulative and the pass had to be re-run from a `$TMPDIR` copy.
- **`std.BoundedArray` is not Zig 0.17.** The implementer guessed `line.const()`; there is no
  `BoundedArray` under `std_dir` at all, and the correct construction (`std.fmt.bufPrint`, which returns
  the slice) was found only after the gate failure.

## Changes made

| File | Change | Failure it prevents |
| --- | --- | --- |
| `factory/agents/planner.md` (Guidance) | A whole-file appendix must *parse*: `awk` its fenced block into `$TMPDIR` and `zig ast-check` it before stopping (T-064's Appendix B, one unclosed paren, three rounds and two revisions downstream). | Round 1's `tests`/`format`/`parse-errors` failure and the rewrite that dropped §7's records. |
| `factory/agents/planner.md` (Guidance) | A dictated `expectError` cites the callee's own `return error.X` line, grepped at the task base; an error no `return` produces is an unfalsifiable test. | §7.12's first half, dictated twice and impossible to pass. |
| `factory/agents/implementer.md` (Guidance) | An appendix that does not compile is repaired, never trimmed: keep every assertion/needle/literal, `grep -c` its literals against your file, and list every omission in `## Deviations`. | Round 1's silent drop of §7.9's four needles, §7.12 and §7.13, plus the false Deviation that cost round 2's revision. |
| `factory/agents/implementer.md` (Guidance) | A hand-plant's restore point is a `$TMPDIR` copy, never `git checkout --` (it exits non-zero in the sandbox and leaves the edit in place). | Round 2's five live plants and its four cumulative "killed" results. |
| `factory/lessons.md` (All roles) | `std.BoundedArray` is gone — build the line with `std.fmt.bufPrint(&buf, …)`; one file out of compile takes `tests`, `format` and `parse-errors` with it. | Round 1's guessed API. |
| `factory/lessons.md` (All roles) | New shape the `no-vacuous-asserts` gate cannot see: an assert that a `for (ids) |id|` variable lies in the array its own predicate scans (T-064's `is_kept(ids, id)`). | Round 3's nit at `router_test.zig:260`. |
| `factory/agents/retro.md` (Guidance) | Two diagnostics for the next retro: `ast-check` a whole-file appendix (the plan's fifth fiction, invisible to `plan_problems`), and read a no-report session's last entry before writing any diligence lesson. | Misdiagnosing this run as implementer carelessness. |
| `factory/lessons.md` size | Merged/deduplicated the Implementer, Evaluator and assert paragraphs; file back to 150 lines. | Over-cap drift. |

`fitness/manifest.json` untouched: every non-fixed gate that could ratchet is already at the ratchet
(`loc_net_change` `>= -500` against this run's `-744`, `productivity_ratio` `>= 0.25` against `0.52`,
`reviewed_loc_per_1k_seconds` `>= 0.15` against `0.17`); the `fixed` style limits and the trend
thresholds stay as they are.

## Proposals

- **Orchestrator: make `plan_problems` parse every whole-file appendix.** For each fenced block under
  an `## Appendix … (the whole file …)` heading, extract it to `$TMPDIR` and run `zig ast-check`; a
  non-zero result is a plan problem, the same class as a missing appendix. This run's three rounds and
  two revisions all trace to one unclosed paren that no checker looked at, and the fix costs one
  command per appendix.
- **Orchestrator: retry the implementer when it ends with no report and no diff delta.** T-064's round 1
  burned a whole round (fitness run, metrics row, gate failures) on a session whose last message was a
  literal `<tool_call>` string. A missing `round-N/implementer.md` with the session closed is a
  retryable status; it should not consume an iteration.
- **Backlog task from the hotspot report** (`factory/hotspots.sh report . 20`): `tests/golden/ops_test.zig`
  is the tree's most-touched file (9 touches, 1136 churn, +772 in this task alone), and
  `tests/golden/router_test.zig` — a file created in this task — is already the 10th hottest
  (7 touches, 437 churn, +399 of it in round 3). plan §2 predicts the pattern continues ("it grows a
  router section exactly like its rms_norm and matmul sections"), and `tests/golden/sample.zig`
  (7 touches, 683 churn) is the shared fixture every one of them edits. A task that splits the op-area
  test files per area and moves the shared record builders out of `sample.zig` would cut the churn
  radius of every future golden change.
