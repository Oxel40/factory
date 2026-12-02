# Retro T-135 — Quantize the input vector as ggml does: Q8_K and Q8_0

## Outcome

Approved in one round, the builder pipeline (plan and build in one session, no implementer:
`implementer: 0 s`). 689 product diff lines over 6 files; `fitness/run.sh` passed all 47 gates on
its first run, the mutation pass planted 69 / killed 66 (21 by not compiling) / 0 survived / 3
claimed equivalents, and `plan_prediction_off: 0` — the pasted fence matched the finished tree on
every key. The only blemish in the metrics line is `plan_problems: 1` for a fitness-prediction key
(`density_asserts`) the analyzer *does* print; the whole signal of the run is in the evaluation's
four nits and its Deviations audit.

## What went well

- The design put the acceptance clause in one test: because T-134's `matvec.bin` already records
  each case's `vec_dot` bytes, "equals ggml byte for byte" became a single `expectEqualSlices` walk
  over 13 cases — 7 Q8_K rows, 3 Q8_0, 3 counted as untouched negative space.
- The plan's §4 arithmetic was right down to the tie rules (`nearest_int`'s magic constant vs
  `@round`, `1/iscale` written as `1/iscale`), and the build used it: the unported `MIN(127, v)`
  clamp was justified by a bound and then exercised through 310 golden blocks, and the two
  104-column test names were shortened rather than re-wrapped.
- The three equivalent-mutant claims were each re-planted by the evaluator and survive with reasons
  that hold, and the contrast they lean on (the Q8_K scan that assigns magnitude *and* element) is
  killed by a fixture. Two of the five deviations (D2's `largest = 11.0`, D4's both-sided capacity
  pin) are strengthenings the plan adopted, each citing plan lines the evaluator found.
- The evaluator measured rather than quoted: 13 hand plants (10 killed), two hand-flipped bytes in
  the *unchanged* `matvec.bin` to give the golden test evidence at all, and the exact floats behind
  three of its four nits — including overruling the plan's drafted fixture.

## What went wrong

1. **The plan contradicted itself and the contradiction shipped.** §4 dictates `reciprocal =
   -127.0 / largest` and `scale = 1.0 / reciprocal`, i.e. the stored scale's sign is the element's
   *negated*; §7's drafted bullet says `a Q8_K block whose largest magnitude is negative stores a
   negative scale … the scale's sign bit is set`. The builder shipped the correct test
   (`q8_k.zig:231-232`) and never marked the reversal: §7 has four revised bullets and that is the
   one with neither a `Revised during the build:` note nor a `Deviations` entry. Why the sentence
   reached the tree at all: it was copied into a comment in a *different* file
   (`q8_0.zig:270-271`, nit 2), where nothing re-checks it — and T-136, which writes the Q8_K dot,
   reads both that comment and that plan line as a description of the reference.
2. **Two comments state a mechanism nobody ran or read.** Nit 3 (`a little over 127`) describes the
   reciprocal taken from the stored f16 while the code inverts the f32: measured, `id = 0x3F7EFEFF`
   and the largest product is exactly `127.0`. That is the lessons' "a *variant* is measured by
   planting the variant", failing a third time after T-098 and T-128. Nit 4 (`sums … what a dot
   that sums 256 products in one `i32` keeps its partial results in`) is a claim about the
   *consumer* of a field — the dot is T-136 and is not in the tree, so the sentence was available
   only as a guess (the reference multiplies `bsums` by the other operand's mins/scales).
3. **An edit residue went unexamined.** Nit 1's `… do not share a rounding step. A block of no`
   followed two lines later by the same sentence complete is the front half of the sentence the
   builder's own edit replaced: nothing read the comment block as the finished file shows it.
4. **Two of five Deviations cite `plan.md` badly.** D1 quotes a §4 sentence §4 does not contain
   (paraphrase presented as a quote); D5 cites "§3's row for the test helpers", and §3 is the Files
   table with no such row — so a non-deviation is recorded as one. The rule exists (builder.md, from
   T-102: "the evaluator greps `plan.md` for the quote"); nothing checks it, and T-102 lost a round
   to the same shape.
5. **The document check's metric list is stale, and it is now permanent noise.** `iterate.sh:339`
   builds the allowed `fitness-prediction` keys from `tail -1 fitness/history.jsonl | jq '.metrics |
   keys'` ∪ `manifest.json`'s `.functions[].metric`. `density_asserts` is printed by the analyzer
   (`fitness/analyzer/src/main.zig:105`, in this round's `fitness.json`, and in the retro prompt's
   list), is the numerator of a gated metric, and is in no manifest function — so the builder,
   following its own prompt ("the keys are analyzer metric names (`jq -r '.metrics | keys[]'` on a
   `fitness.json`)"), is charged for using it. It is a false positive, and it is the fifth
   consecutive task with `plan_problems: 1` (T-102 predicted a metric change off the base tree,
   T-133 piped the whole report, T-140 wrote `§4.4`, T-134 wrote `not measured` — every one of those
   already a builder-guidance rule), so the count no longer says whether a plan was unfinished.

## Changes made

| file | change | failure it prevents |
| --- | --- | --- |
| `factory/agents/builder.md` (§Tests) | a §7 expectation naming a sign, byte or bit pattern is §4's arithmetic evaluated with that fixture's numbers, with T-135's negative-scale bullet as the example; a reversed §7 bullet needs its `Revised during the build:` line, since the next task reads §7 as fact about the reference | a self-contradicting plan shipping its wrong half as a comment in another file (nit 2) and staying in the plan |
| `factory/agents/builder.md` (§Comments) | what a *variant* of the code would answer is the variant built and run (`a little over 127` vs the measured exactly-`127.0`); a comment patched in place is re-read as the finished file shows it (the duplicated `A block of no`) | nits 1 and 3 |
| `factory/agents/builder.md` (§Plan on disk) | `grep -nF '<the words you quote>' plan.md` before quoting them in `Deviations`, with D1's paraphrase and D5's phantom §3 row as the example | a false line in the record of an approved round |
| `factory/lessons.md` (§Comments) | a claim about a *distant* function — what sign a producer stores, what a consumer uses a field for — comes from that function's code; if it is not in the tree, the clause goes | nit 4 (`what a dot keeps its partial results in`) |
| `factory/lessons.md` | trimmed three existing lessons (`test { _ = &f; }` parenthetical, `checkAllAllocationFailures` example, `and pasting output`) to stay under 1 800 words: 1 796 | lesson-file limit |
| `fitness/manifest.json` | `symbols-never-grow`: `no_increase` → `<= 0` hard zero (`symbols_bad` has read 0 for every merged task since T-099, eight through T-135) — the move already made for `citations-never-grow` after T-110 | a bad cited symbol becoming permanent debt that later tasks only match |

No threshold was loosened; no `fixed` row was touched. Nothing in the diff is a hotspot: the change
is local to `src/quant/`, `src/quant.zig`, `src/ops.zig` and `tests/golden/matvec_test.zig`, none of
which appears in `factory/hotspots.sh report . 20` — no refactoring proposal.

## Proposals

1. **`iterate.sh`: derive the `fitness-prediction` allowed-key list from the analyzer, not from
   history ∪ manifest.** T-135's single `plan_problems` line is a false positive over
   `density_asserts`, which the analyzer prints (`main.zig:105`), which this round's `fitness.json`
   holds, and which the builder prompt tells the builder to paste. Fix: union the list with
   `jq '.metrics | keys[]'` of the run the fence came from (or read the analyzer's `Summary` struct
   field names). Left alone, the next metric the analyzer gains rejects a plan outright — T-115 lost
   a whole plan over `pub_undocumented` for exactly that reason.
2. **A `report_problems` check over the report's `## Deviations`.** Extract each quoted phrase and
   `grep -F` it against the round's `plan.md`; report a quote with no hit, and a citation of a
   numbered section that holds no such words. Two runs (T-102, four deviations; T-135, two of five)
   since the prompt rule, so this is the checker, not a longer paragraph.
3. **`fitness/mutate.sh`: plant `golden-byte` mutants in the goldens the changed tests *read*, not
   only the `.bin` files the diff touched** (`changed_goldens` at `fitness/mutate.sh:95` is
   `git diff --name-only --diff-filter=AM "$base" -- 'tests/golden/*.bin'`). T-135's whole acceptance
   clause is a byte-for-byte comparison against an unchanged `matvec.bin`, so the pass planted 69
   mutants and *none* of them was golden evidence; the gate said nothing about that test, and only
   the evaluator's two hand-flipped bytes proved it. Same shape as T-065's golden round.
4. **analyzer: flag a fragment repeated inside one comment block.** Nit 1 is a mechanical artifact
   (`… rounding step. A block of no` above the same sentence complete) that a two-line check over
   `/// ` and `//` runs would catch, and the fix the evaluator gave was a deletion. Cheap to measure
   and would then be a candidate gate.
5. **`line-citations-never-grow` still gates nothing at its real floor.** Its own description says
   the humans set it at about 15 once the `src/` sweeps (T-117…T-125) merge; it is `no_increase`
   against 100, and 15 of those 100 are the `tests/golden/*_test.zig` needle literals that must stay.
   Their call, not a retro tightening.
