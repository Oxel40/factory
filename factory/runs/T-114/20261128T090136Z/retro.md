# Retro for T-114: Comments in `src/model/`: fewer, and cite functions, not lines

attempt `20261128T090136Z`, base `03291d5`, approved in 3 rounds on 2026-11-28.

## Outcome

The sweep did its job — 979 comment lines to 447 across the six listed files, all 31 `path:N`
citations gone, every file byte-identical with comments stripped, `comment_ratio` 0.354 → 0.341 and
`line_citations` 155 → 123 — and every gate was green in all three rounds. Both REVISE verdicts were
about the truth of single sentences, not about code: round 1 named three (a deleted hedge that left a
false claim, a `pub const` whose doc comment the sweep removed, and a base clause false for one tensor
of the family it names), round 2 named two (the rewritten hedge, whose measurement read only the first
8 MiB of an 83 GB shard, and a rewrite that dropped its verb). Round 3 shipped the text round 2
dictated and was approved with no nits.

## What went well

- The evaluator measured everything that mattered, and did not take the implementer's word for a
  number it could re-measure: it parsed shard 1's GGUF metadata in round 2 (key at byte 10 946 006)
  and turned the implementer's "key absent from the real file" into the correct "value differs" — that
  is the round-2 item written *against* the report it was handed. It did the same for the plan's wrong
  `symbols.sh` expectation (`bad 2`, one of the two inside a swept file) and for its own round-2
  arithmetic (the text it dictated is 98 columns, not the 94 it wrote), and named the correction in
  round 3's Notes.
- Hand plants carried the round when the mutation gate could not: `mutants_planted 0` for a
  comment-only diff, and the evaluator planted seven (round 2) and four (round 3) — swapped shape
  arguments, `ple_value` priced the wrong way, a flipped fixture value — each pinning one sentence.
- The implementer's Deviations were real and checkable: all five quoted plan lines sit inside
  Appendix C/D and do end mid-sentence, and the §3-versus-fence count mismatch it reported (fences
  hold 131/145/69/66/72/3, §3 promised 106/129/81/66/82/3) is exactly what the evaluator measured.
- Nothing outside the six files moved in any round (`path_violations 0`), and no test, assert or
  metric was touched to buy a pass.

## What went wrong

- **The plan's fences are hand-written prose, and prose re-wrapped to the column limit loses its
  tail.** 36 comment blocks in the six fences the orchestrator applied end mid-sentence (`…refused
  here too. The`), 23 of them at 94–100 columns; at the merged tree 5 remain, and those are legal
  lowercase labels. The implementer reconstructed the missing tails — inventing text the plan never
  measured — which is round-1 time spent decoding the plan rather than verifying it. `plan_problems`
  and `appendix_problems` both miss it: the file parses, the line count matches, `zig ast-check` is
  silent. Root cause: the planner typed the swept files instead of pasting a scratch file it had
  patched, which is what the planner's own "appendices are the code" rule says.
- **A measurement that did not reach the thing it measured became a shipped sentence.** The
  round-2 comment claimed the real shard does not hold `qwen4exp.ple.image_token_id`. Its own evidence
  block printed `n_kv=67` beside "38 scalars + 6 arrays" read, and an "ASCII scan of the first 8 MB"
  returning `[]` — the metadata section ends at byte 10 946 733 and the key sits at 10 946 006. Nobody
  reconciled 67 with 44. That is one whole round for a claim a full-file `grep -aob` answers in a
  second.
- **A kept base sentence was never checked, and the sweep copied it.** `the blk.N.ple_* tensors are
  hc_dim wide` is base text, carried verbatim into Appendix D, and false for `ple_value.weight`, which
  `bind_ple_mix` prices `{n_embd, n_embd}`. The plan's citation table verified reference *names* but
  said nothing about the truth of the sentences it kept, and the task's own acceptance ("a comment the
  sweep finds false is corrected") made it the round.
- **Shortening still breaks claims.** Round 1 deleted the hedge that made the table doc true ("the
  hedge is the claim" is in the plan's §4 and in `factory/lessons.md`), and round 2's replacement
  dropped the verb so the clause asserted nothing. Both are the same shape the lessons already name;
  the fix is prose discipline, already in the planner's Guidance — it failed here in the *fence*.
- **The task was too big for one planner, as the previous retro said.** T-113's proposal 4 asked to
  split T-114 (six files, 4 496 base lines); it went untaken. Attempt 1 wrote 190 lines of §1–§9 and
  cited Appendices A–F it never wrote (`plan_problems` reported all six, so nothing was applied and the
  planner was retried); attempt 2 added 4 030 lines, 1 465 of them `src/model/config_test.zig` alone.
  Planner 3 893 s with one compaction; the evaluator 5 027 s over three rounds with four compactions,
  much of it writing scratch GGUF parsers and full test builds for a diff of 1 043 comment lines.
- The plan's §6 step 8 / §7 item 6 asserted `symbols_bad bad 2` "outside these files" when one of the
  two sits in a swept file, and its §8 `fitness-prediction` does not match the tree it describes
  (`comment_ratio` 0.343 vs 0.341, `line_citations` 122 vs 123, `symbols_bad` 2 vs 1, `loc` 27883 vs
  27816). The implementer improved the tree past the plan's expectation, which is the right outcome,
  but a wrong plan number is still a claim the roles have to argue about.

## Changes made

- `factory/lessons.md` (Facts): a read of a bounded window says nothing past it, and a negative
  result from one is not a fact — reconcile the counts your own command printed (`n_kv=67` beside 44
  entries read). Prevents: round 2's whole cost, and the same class in T-115…T-118's fixture claims.
- `factory/lessons.md` (Comments): a base comment kept by a sweep must be checked first — a base
  sentence the sweep copies is the sweep's claim (T-114's `hc_dim wide`). Prevents: round 1's item 3.
- `factory/agents/planner.md` ("A comment sweep's fences"): three additions/edits — read the **last
  line** of every comment block in each fence (36 truncated blocks in T-114's, 23 cut at 94–100
  columns) and never re-wrap a comment to fit the limit; a kept base sentence is checked against the
  code, not carried; and a sweep prices itself at its §3 rows' base lines, so `NEEDS_GUIDANCE` with a
  split above roughly 2 000. Also recorded T-114 as the third sweep in a row whose §3 caps its own
  fences overshot. Prevents: the fence truncation, the carried false clause, and a repeat of a
  six-file sweep.
- `factory/agents/retro.md` (Guidance): a comment sweep with all gates green is read through its
  REVISE items' evidence; compare a "the artifact does not hold X" claim's read window with the
  artifact's size, and `awk` applied fences for comment blocks ending mid-sentence — a plan fiction
  both plan checkers miss.
- `fitness/manifest.json` (ratchet, tighten only): `comment-ratio` `<= 0.36` → `<= 0.35`; T-114
  measures 0.341 (~245 comment lines of headroom) and four more sweeps are queued. Prevents: comment
  density drifting back up in areas no sweep has reached.

## Proposals

1. **Split the remaining comment sweeps (T-115…T-118) by the base-line size of their file list, not
   by their diff.** T-113's proposal 4 asked for exactly this for T-114 and it went untaken; this run
   paid it — two planner attempts, 4 030 fenced lines, one compaction, 36 truncated fence blocks, and
   `src/model/config_test.zig` fenced whole at 1 465 lines. A cap of ~2 000 base lines per sweep task
   (one source-file task and one test-file task per area) keeps each in one planner. T-119's open
   proposal 3 (split `config_test.zig` at its `// ---- a Config built without a file` seam, it is the
   #1 hotspot in `factory/hotspots.sh` at 4 tasks / 1 832 lines changed) is the same task: doing that
   split first halves the next sweep's biggest fence.
2. **`appendix_problems`: flag a fenced whole-file appendix whose comment block ends mid-sentence.**
   Cheap to write next to the existing `dup`/`unparsed` rules, and it flags a structural defect in the
   bytes the orchestrator writes into the tree, not plan prose — the T-109 decision ("no new checks on
   plan prose") was about §3/§6 counting sentences, so ask whether it covers this. To set the form,
   measure it over the plans in `factory/runs/` first: T-114's 36 truncated blocks all end in a bare
   word and 23 sit at 94–100 columns, while the merged tree holds 5 legal one-line lowercase labels
   that a blunt "no terminal punctuation" rule would flag.
3. **One command that answers "what does this real shard's metadata hold, key and value".** Both the
   implementer and the evaluator wrote scratch GGUF metadata parsers in this run; the implementer's
   read an 8 MiB window and produced the sentence that cost round 2, and the parse over 16 MiB takes
   about a second. Either extend `app inspect` (a `--metadata` mode printing every key, type and value
   of shard 1) or put a helper under `fitness/holistic/`. It sits with T-119's proposal 2 (pin the PLE
   counts `inspect` prints) — the fixture-vs-real-file claims of every golden and model task need it,
   and it would cut evaluator time on these sweeps.
4. **A measurement for public declarations that carry no doc comment** (advisory first, never a gate):
   round 1's second item was `pub const Fixture` in `src/model/testing.zig` losing its two-line doc in
   a sweep whose acceptance is about comments, and no gate or metric sees a doc comment deleted. Four
   more sweeps will touch hundreds of public declarations.
5. **Print the plan's `fitness-prediction` deltas beside the gate table in each round's
   `fitness.md`.** This plan predicted `comment_ratio 0.343`, `line_citations 122`, `symbols_bad 2`,
   `loc 27883` for a tree that measures 0.341 / 123 / 1 / 27816, and §6 step 8 asserted `bad 2` with
   the wrong reason ("the two bad names are outside these files" — one is inside). Nothing forces a
   role to re-read those numbers against the tree, so the disagreement only surfaces in the
   evaluator's Notes.
