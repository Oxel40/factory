# Retro T-103 — PLE injection (attempt 20261212T192152Z)

## Outcome

Approved in **one round**, every gate green: the third attempt of this task is the judged diff of
the stopped second attempt (`git diff 0f850e8 e01e587 -- src tests build.zig`, human's guidance
answer 2) plus the one test that round's `## Nits` asked for, pinning the association of
`inject`'s last add. 1 864 product diff lines, 13 files, builder 4 982 s with no timeout,
evaluator 2 131 s, `plan_problems: 0` and `plan_prediction_off: 0` (the prior attempt's bare fence
had read no block at all). Mutation: 84 planted, 83 killed, 0 survived, one claim judged
equivalent; the evaluator added 7 hand plants and killed all 7, including the association plant
that is this round's whole point.

## What went well

The `questions/` round-trip closed a task no round could finish. Two attempts (5 rounds / 9 h and
2 rounds / 3 h) both answered `NEEDS_GUIDANCE` on the same acceptance line — layers 1 and 2 at
`1.194e-3` / `3.315e-3` against `rel_l2 <= 1e-3` while all ten PLE stages of block 1 sit at
rounding size. The human's answer re-cut the task (layers 1-2 reported not judged, the gap is
T-156), named the exact diff to re-apply, and fixed the harness bug the evaluator found
(`run.sh` read `.match` where the product emits `.verdict`, so `forward_routes_matched` had read 0
for every tree back to T-133 — it reads 3 now). The plan obeyed all of it, and the round changed
one test. The `fitness-prediction` fence was pasted from a real run and matched the round on every
compared key, which is the first T-103 attempt where that check ran at all.

## What went wrong

Both nits are the same root cause in two places: **a sentence written from memory of code the role
had read, not from a command that read it back.**

1. The equivalence claim's reason (`tests/equivalent_mutants.jsonl:45`) states "the sum of the same
   **13** `parts_of` lengths" — `parts_of` returns `part_count` = `@typeInfo(Buffers)…field_names.len`
   = **15** — and "whose **whole error set** is `NoMemory` … and `BufferLengthMismatch`" for
   `from_slice`, declared `Error!Buffers`, whose error set also names `TokenOutOfRange`; the
   argument needs "the two its body can return". Why nothing caught it: `no-surviving-mutants`
   treats a claim as settled once the evaluator of *another* round has judged a similar one, and
   the round's own report showed this survivor with a **different** claim's text, so the false
   numbers never appeared next to the claim that carried them.
2. That other claim is the mechanism gap: the matcher
   (`fitness/mutate.sh` `claim()`) keys on `file` + `operator` + normalized `original` + `mutated`
   and takes `first(...)`, so a claim whose texts duplicate a sibling's is **inert**. Four
   `errdefer gpa.free(memory); // the carve is the last step …` lines share one comment, so this
   round's survivor at `src/cli/forward.zig:389` was recorded against `:31`'s reason — a paragraph
   about `mixer_run` — in `round-1/fitness.md` and in the evaluation. The same collision printed
   the same wrong reason in the previous attempt. The builder saw it and wrote it up as Deviation 4
   and a Concern (good), but no output says "your claim matched nothing", so the false reason ships
   in every later record of that survivor.
3. `src/model/layer.zig:204`: "`step` writes it and the wide row and nothing else" — the body also
   writes `ids`, and the doc four lines above says so. This is a reworded base doc line
   (`doc_lines_deleted 17`), and the enumeration was composed from the two outputs the builder was
   threading (`wide`, `ple_run`) rather than from `step`'s assignments. The existing rule ("every
   quantifier in a comment is checked against the code beside it") says *beside it*; this claim is
   about a function 20 lines down, so the builder read it as covered.

Nothing else: no path violations, no stalls, no timeouts, no empty rounds, no plan problems, no
implementer retries, and the acceptance clauses were each measured (ten stage lines within
`1.05e-7`, layer 0 `7.96e-8`, routes 3, the 1 440-byte answer derived from asserted block sizes and
stated as derived rather than instrumented).

## Changes made

All in `factory/agents/builder.md` (Guidance) — the builder authored both false lines. 4 000 words,
so one redundant rule (the T-102 template-placeholder collision, a one-off report-formatting bug)
was removed to pay for them.

- "Measure, do not quote", first bullet: a claim's `reason` in `tests/equivalent_mutants.jsonl` is
  shipped text too — its counts and its error-set wording come from the code. Prevents: the
  `13`-against-15 count and the "whole error set" overstatement in the new claim.
- "Tests", new bullet: an equivalence claim is matched by `file` + `operator` + the two texts and
  the **first** claim of that key wins, so a claim whose texts duplicate a sibling's is inert and
  the round prints another function's reason for its survivor; `jq -r
  '[.file,.operator,.original,.mutated]|@tsv' tests/equivalent_mutants.jsonl | sort | uniq -d`
  before appending, and on a collision give the source line a comment naming what it frees so the
  texts differ. Prevents: the inert claim in both T-103 attempts, and the wrong reason in the
  record of an approved round.
- "Comments", the quantifier bullet: a list of what a function writes enumerates that function's
  assignments. Prevents: `layer.zig:204`'s `and nothing else` that omits `ids`.

`fitness/manifest.json`: unchanged. Every candidate is a style rule marked `fixed`
(`function-length` 70, `line-length` 100 — both at their ceiling with zero headroom, so nothing to
take), and the two ratchet candidates measured no margin this round: `comment_ratio 0.305` against
`<= 0.307` (0.002, about 60 comment lines, and the sweeps that lower it are not scheduled), and
`forward_routes_matched` 3, which only became a real number when the humans fixed `run.sh` today —
ratcheting a metric that read 0 for eight tasks is premature (see Proposals 1 for the number that
should be gated first).

## Proposals

1. **A fitness function over the PLE stage distances: `forward_rel_l2_stage_max`.** The evaluator's
   Notes name the blind spot: `forward_ok` says the walk exited 0 and `forward-layers-never-shrink`
   counts `layer` records, so **no gate thresholds a stage's `rel_l2`** — the ten `ple_*-1` lines
   this task's acceptance rests on are pinned only by `src/cli/forward_test.zig`'s stage fixtures.
   `fitness/run.sh` already parses the walk's `--json` for `forward_layers` and
   `forward_routes_matched`, so emit the worst `rel_l2` over the records that are neither `layer`
   nor `ffn` and gate it; this tree measures `1.0420741858877392e-7`. Until then the number is in
   the advisory block only.
2. **`fitness/mutate.sh`: report an equivalence claim that matched nothing, and a key claimed
   twice.** `claim()` selects on `file` + `operator` + the two texts with `first(...)`, so the
   second claim of a key never applies and the survivor is recorded with the first claim's reason —
   twice in T-103, both times printing a `mixer_run` paragraph for a `ple_run` line. Add to the
   mutation JSON `mutants_claims_unused` (claims that matched no mutant in the run) and
   `mutants_claims_ambiguous` (keys appearing more than once in the file), or key claims on the
   line as well. A retro would then gate both; today the only sign is an evaluator noticing that
   the reason beside a survivor talks about another function.
3. **Keep T-157 (the split of `src/cli/forward.zig`) ahead of T-156 and T-139.** The hotspot report
   over the last 20 merged tasks puts that file first in the refactor quadrant — 6 tasks, 5 759
   lines changed, complexity 83 — and it is where **both** T-103 attempts' round-1
   `function-length` failures were (79 and 89). `check_model` now sits at exactly 70 of
   `fn_lines_max <= 70` and `line_length_max` at exactly 100: the next task that adds a line to
   that file buys a round unless it opens with the split. `src/cli/forward_test.zig` (2 371 lines
   changed, 137 of this round's 172 mutation-skipped `/// Test helper` lines) and
   `src/model/reference.zig` (4 tasks, 1 013 lines) ride along with it.