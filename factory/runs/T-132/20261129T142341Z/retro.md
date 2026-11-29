# Retro T-132 — Split `src/model/config.zig` (20261129T142341Z)

## Outcome

Approved in one round with every gate green: 455 product lines, 4 files, 51 of 52 mutants killed,
and `plan_prediction_off: 0` — the plan's 18 predicted metrics matched the gate run exactly, the
first clean prediction after T-127's typed block. The three appendices all applied (3 of 3), the
implementer wrote no product line itself, and its one round-level act was the appended
equivalent-mutant claim the plan's `jq` command made.

## What went well

- The plan was a measurement document end to end: 15 base line-ranges with a `grep -qzF` byte-identity
  loop, "kept items contiguous: 25 of 25", §8 rows pasted from a scratch analyzer run, and a
  `fitness-prediction` block piped out of that run. Nothing needed repair downstream.
- The implementer's negative-space measurements are why this run stayed at one round. §7 item 11's
  second half was false, and it answered by running the analyzer five times over a scratch tree
  (`MODEL-IMP`: `import_cycles` 3, `layer_violations` 0) rather than by following the sentence.
  That is the "about a tool, by running it" lesson doing its job.
- The evaluator added the two measurements no gate holds: `zig build test --summary all`'s
  `29/29 steps succeeded; 713/713 tests passed` over HEAD **and** over `git archive` of the base,
  which is what proves a move left every test reaching its code; and five hand plants on the
  re-export seam (swap two same-signature aliases, swap two same-type constants, delete
  `read_ple`'s guard call, delete the private alias, drop the one `pub `), all killed, in one bash
  call each.
- The evaluator's stale-ledger count (11 of 27 claims already unmatchable at `b8477c2`) was measured
  instead of assumed, and it closed the question §9 raised about the append convention.
- The nit mechanism worked as designed: the one false line is base text this task's byte-identity
  acceptance forbade it to touch, and `BACKLOG.md:3943` already holds it as a follow-up.

## What went wrong

- §7 item 11 is the run's only defect, and both halves of it are the same shape: a **prose claim
  about a tool** where every other plan fact was pasted. Second half: "the `layering` gate fails if
  the Appendix A import … is replaced by an import of a `src/model/` file" — the analyzer's rule
  (`fitness/analyzer/src/layers.zig:6`) allows same-area imports, so a same-area import trips
  `no-import-cycles` (3) and leaves `layer_violations` at 0. First half: "`zig build test` fails if
  `config_rules.zig` is registered in a second module" needed a `build.zig` edit that §9 bans, so it
  could never be run and the implementer rightly marked it `not run`. Why `plan_problems` printed 0:
  it checks structure (headings, appendices, fences), not whether a §7 sentence about a gate names
  the gate its own tool would report. Cost: zero rounds, because the implementer measured it — which
  is why this is a checker proposal and not a fifth planner paragraph.
- `doc_lines_deleted` read 56 for a task that deleted no comment: every `///` of the 15 moved
  declarations plus `config.zig`'s 7-line header counts as deleted when it only changes file
  (T-131: 20). Not a role's error — an advisory metric whose diff model cannot see a move, and the
  evaluator had to reconstruct the truth in Notes.

## Changes made

- `factory/lessons.md`, Zig 0.17 list: the `zig build test` line now says what I measured in this
  session — `zig build test --summary all` prints `N/N steps succeeded; X/X tests passed` when the
  tests actually ran (a cached run prints only the first half), a green tree still prints 11
  `failed command:` lines of golden ulp output, and across a move the `X/X` count is compared with
  the base tree because the `tests` metric counts `test` blocks statically and never whether they
  ran (T-132). Prevents: reading `grep -c 'failed command'` as 11 failures on an untouched tree, and
  a split task certifying an unchanged `tests` metric while tests stop running. Paid for by
  compressing the Comments lead, the T-114 bounded-window example, and the T-111 timeout example;
  the file is 1796 words.
- `fitness/manifest.json`: unchanged. `comment_ratio` has been 0.310 since T-128, which is the
  measurement that already set the 0.315 ratchet, so tightening it now would add no new information;
  the queued `src/` sweeps (T-117…T-125) will set a new low for the next retro to ratchet. Nothing
  else has slack worth taking: the style limits are `fixed`, and `line_citations`'s floor is written
  as a human decision.

## Proposals

1. **Backlog task: split `src/model/weights.zig` the way T-132 split `config.zig`.** It is now the
   top row of `factory/hotspots.sh report . 20`: 721 lines, 5 of the last 20 tasks, 1 390 lines
   changed, score 3 605 — and T-100…T-105 (MoE FFN, DeltaNet, whole layer, PLE injection) each add
   bindings to it. It holds two concerns already: what a layer's weights *are* (`Dims`, `Error`,
   `Hc_mix`, `Delta_net`, `Attention`, `Ffn`, `Ple_mix`, `Mixer`, `Layer`, `Model`, `Derived`) and
   the reader that binds them by name (`Binder`, `weights.zig:195-704`, ~510 lines). T-132's recipe
   transfers whole: byte-identical move, re-exports from `weights.zig` so no caller changes, one
   `_ = @import` in `src/model.zig`, ledger claims re-appended under the new path, and the
   `--summary all` count compared on both trees.
2. **Make `doc_lines_deleted` rename-aware.** A `///` or `//!` line the diff deletes that reappears
   verbatim in a file the diff adds is a move, not a deletion; report it as such (or add a `moved`
   column). T-132 handed the reviewer 56 phantom deletions for a task that deleted none, and every
   future split will do the same.
3. **An advisory report over `tests/equivalent_mutants.jsonl` staleness.** 12 of its 28 claims now
   name a file that does not hold their `.original` (11 already at `b8477c2`), and every move adds
   one more plus an appended duplicate. Not a gate — `mutate.sh` matches on
   `(file, operator, original)`, so a stale line never shadows the live one — but a listing would let
   a human prune a file the factory keeps growing.
4. **Extend the still-unbuilt plan-literals checker to §7/§9 negative-space sentences.** Any such
   sentence that names a manifest gate id (`layering`, `no-import-cycles`, `registered-files`, …)
   must carry that gate's metric name from an analyzer run of the forbidden edit; the metric names
   are already machine-readable. T-132's §7 item 11 named `layering` for a same-area import that
   trips `import_cycles`, and its sibling claim asked for a `build.zig` edit §9 forbids, so it was
   unrunnable as written. Same family as T-110's §9 exemptions, T-120's §7 items, T-128's and
   T-129's §4/§7 literals — one more instance of quoting a tool instead of running it, and the
   checker, not a longer planner paragraph, is what the humans have already accepted.
