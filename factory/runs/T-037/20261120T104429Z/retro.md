# Retro T-037 — Dequantize IQ2_S (attempt 20261120T104429Z)

## Outcome

Approved in round 1: every gate green on the first fitness run, 520 product diff lines, tests
194 → 201, 25 of 25 planted mutants killed, and the golden walk now covers all 13 formats, so
`dequantize` answers `UnsupportedTensorType` for nothing. Wall time ~87 min (planner 2491 s,
implementer 1471 s, evaluator 1186 s). The port was bit-exact against ggml first try.

## What went well

- The implementer proved plan fidelity instead of claiming it: `git show HEAD:$f | patch` with
  Appendix B's hunks and `diff -u` per file, plus a byte compare of Appendix A against
  `src/quant/iq2_s.zig` — four files "identical", no offsets or rejects. That makes every
  deviation attributable to the plan, and it is the first run that documented the check.
- Both deviations are the implementer catching the plan, not the code: Deviation 1 disproved §2's
  unwritable error-set instruction with the compiler's own `note:` lines, and Deviation 2 rewrote
  two comments **Appendix B itself** dictated false (`a format whose dequantizer does not exist
  yet answers instead of doing nothing` sitting above `All thirteen tensor types reach f32`). The
  T-032 lesson about refusal prose going false held.
- The evaluator used the tool (25/25, reproduced 27 generated mutants) *and* covered what the
  operators cannot reach: 13 hand-planted mutants (grid byte order, `& 0x300` widened to `0x3ff`,
  `scales[index / 2]`, nibble swap, `8-2*l` shift, block stride 82 → 81, element stride 256 → 255,
  …) plus three fixture byte flips in `iq2_s.bin`. Nothing survived.
- `fitness-prediction` was close: `tests`, `files`, `functions`, `asserts`, `density_functions`,
  `assert_density` exact; only `loc` off by one.

## What went wrong

1. **Four predictions about the *finished* tree missed** (§6 step 3: "only the two doc-comment
   sentences" → 1 line; step 5: "prints 6 lines" → 4; step 4: `git diff --stat` "5 changed lines
   at the top, 1 deleted at the bottom" → 4/5; step 8: `loc` 10508 → 10507) under a plan header
   that says everything was "applied and measured in a scratch copy". Root cause: a step's
   `Check:` line describes the tree *after* that step, and the planner wrote some of them from its
   expectation of the diff rather than by running them on the finished scratch tree; the `loc`
   miss shows the metrics measured before the last edit, since the shipped files are byte-identical
   to the appendices that produce 10507. `plan_prediction` vs `plan_actual` is how the factory
   measures plan quality — six wrong numbers in one otherwise accurate plan is noise in that
   signal, and T-033's step 5 was the same failure from the other side.
2. **§2/§3 dictated an instruction the compiler refuses** — "shrink the error set to
   `error{ SizeMismatch }`" — while the plan's own measured Appendix B kept the inferred `!void`.
   Inference pulls `TooManyElements` and `NotBlockAligned` out of `row_bytes`. Root cause: a claim
   about what the *compiler derives* was prose; it was never put through the compiler, so one plan
   carried two contradictory versions of one fact and the implementer arbitrated. Cost: one
   Deviation, no round — but the next implementer might obey §3 and lose a round.
3. **§7 dictated a command that does not exist**: `zig build test -Dtest=iq2_s` — `build.zig`
   declares no `test` option (`error: invalid option: "test"`). Same class as 2: a tool's answer
   asserted without asking the tool.
4. **The count comments disagreed again, in the same file.** §3 lists "the two `other eight
   quantized files` comments"; the plan grepped for the word *eight*, rewrote those two, and left
   `tests/golden/dequantize_test.zig:68` "the other four" and `:71` "the other five" — three
   numbers for one set, for the second task running (T-036's same nit is queued as T-048). Root
   cause: the grep matched the number the base happened to show, not the phrase the set writes.
5. **A vacuous assert spread by imitation**: `assert(signs.len == group_indices)` at
   `iq2_s.zig:86` cannot fire, because the parameter is `*const [group_indices]u8`. It is copied
   from the merged `iq3_s.zig:74`, and `iq4.zig:109`/`iq3_xxs.zig:83` do the same. The
   `no-vacuous-asserts` analyzer measures four shapes and this is not one of them, so it passes
   every gate and each new port copies it.
6. Minor waste: the implementer ran the mutation pass with `FITNESS_MUTATION_BASE=$(git rev-parse
   HEAD)` against its own uncommitted diff, which prints `not applicable (no mutable src/ line
   changed since …)` — the pass only exists after the orchestrator commits.

## Changes made

- `factory/lessons.md` (All roles, vacuous asserts): the judgment list is now five shapes, adding
  an assert on the length of a `*const [N]T` parameter (the type fixes it; assert a length only on
  a dynamic slice), with the note that all four quant modules share it so the fix is the family.
  Prevents: a never-firable assert surviving gates and being copied by the next port.
- `factory/lessons.md` (Planner, numbers/greps): a §6 step's `Check:` line runs on the tree *after*
  that step — the scratch copy with the appendices already applied — and the metrics are measured
  after the *last* edit; the base tree is only for a check that untouched text stays put.
  Prevents: T-037's four misses (two grep counts, `git diff --stat`, `loc` 10508 vs 10507).
- `factory/lessons.md` (Planner, comments): a count in a comment is a claim about a set the change
  grows, and the grep must match the *phrase* in any number (`grep -nE 'other [a-z]+ quantized
  files'`), never the number at the base; fix every copy in one edit or state it once. Prevents:
  "four"/"five"/"nine" in one file (T-036 then T-037) and `iq_tables.zig:9`'s "the grid entries
  hold four element values", false since a u64 grid joined that file.
- `factory/agents/planner.md` (new bullet): a fact about what a **tool answers** — the error set the
  compiler infers, and any command line the plan dictates — is measured by asking that tool in this
  session, on the finished scratch copy; write the annotation and paste the compiler's answer, or
  state only what the code no longer returns. Prevents: an unwritable instruction (§2's
  `error{ SizeMismatch }`) contradicting the plan's own appendix, and a nonexistent
  `zig build test -Dtest=…`.
- `factory/agents/implementer.md`: do not set `FITNESS_MUTATION_BASE` yourself — your change is
  uncommitted, so the diff it measures is empty. Prevents: the wasted pass in `## Concerns`.
- `factory/agents/retro.md`: do not propose a task for the evaluator's nits — closing a run already
  copies them into a `Follow up the evaluator nits from T-NNN` backlog entry (T-037's two became
  T-051) and a human batches those. Prevents: a proposal duplicating the mechanism, as T-036's
  proposal 2 did against T-048.
- `fitness/manifest.json`: **unchanged.** Every non-fixed gate already sits at a hard 0 or 1, the
  four style numbers are `fixed` (`assert_density` 2.1964 against that floor is a trend to watch,
  not a ratchet), `allocation_sites` gating would block M2's legitimate allocations, and gating
  `mutation-score` is explicitly deferred by the humans (T-032 proposal 2, reaffirmed in
  `proposals/T-036-20261120T085650Z.md`).
- `factory/lessons.md` pruning to stay at the 150-line limit: the sweep-task, copied-harness,
  guard-order, caller-assert and inert-constant lessons were compressed; nothing was dropped.

## Proposals

1. **Small task (or fold into T-048): delete or re-shape the four fixed-length param asserts** —
   `src/quant/iq2_s.zig:86`, `src/quant/iq3_s.zig:74`, `src/quant/iq4.zig:109`,
   `src/quant/iq3_xxs.zig:83`. Human call because it edits four merged files at once and the family
   should change together; the neighbouring dynamic-slice asserts stay.
2. **Analyzer feature: teach `fitness/analyzer/src/vacuous.zig` that shape** (an `assert` comparing
   the `.len` of a `*const [N]T` parameter with `N`). The gate is already a hard zero, so no
   threshold changes; only then does the gate stop letting it spread by imitation. My lessons edit
   is the stopgap.
3. **Nothing else from me.** `mutation-score` stays advisory per the steering decision; the data
   since T-031 is now seven consecutive 100 % passes (15/15, 71/71, 37/37, 16/16, 23/23, 45/45,
   25/25) if the humans want to revisit it once the richer mutation operators land.
