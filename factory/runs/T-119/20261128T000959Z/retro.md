# Retro for T-119: `Config.validate` checks the PLE head count against the n-gram counts

## Outcome

Approved in one round, all gates green on the first fitness run, and `plan_prediction` equalled
`plan_actual` on all 34 keys (loc 29 014, tests 538, asserts 684, `citations_bad` 0). The orchestrator
applied 3 of 3 appendices, the evaluator's diff of each fence against the file it names was empty, and
the mutation pass planted 5 mutants on the two changed product lines and killed 5. Verdict APPROVE
with two nits, and the implementer changed no line of the tree at all.

## What went well

- §8 was a real risk table: base, after, threshold, and the headroom named on the two gates that are
  close (`line_length_max` at 100, `fn_lines_max` 69 of 70), plus the reason the advisory
  `fuzz_edges` moves. Nothing in it was an estimate.
- Dictating the three files whole made conformance mechanical: a `difflib` comparison per fence, then
  every §7 item grepped in the tree rather than taken from the report. The `pub` → private branch the
  task offered was settled by the command the task named (`grep -rn check_ple_head_ranges src` → the
  four predicted lines).
- The two plan-prose defects were handled without a round lost: the implementer wrote them as
  Deviations with the commands behind them and invented nothing (no doc line for `fix_config`, no
  verification of the three inspect numbers), and the evaluator grepped both cited plan lines and
  ruled them true and code-free.
- The evaluator went past the tool's reach: nine hand plants — deleting the walk call, moving the new
  guard above the n-gram guard, narrowing the walk bound, dropping the `u64` widening, `!=` → `>` —
  and it measured each nit's fix in both directions (the plant green before the fixture edit, red
  after). The implementer's Concerns had already named the one assert no deletion can pin, and the
  evaluator measured the other way round, that the edit §4.3 names does fire it. That is the
  postcondition idiom the humans accepted in T-109 proposal 5, so nothing is re-proposed for it.

## What went wrong

1. **The run's only false line in the tree is a plan comment about control flow.**
   `src/model/config_test.zig:1212-1214`: "The other five heads keep the baseline's pair, so the walk
   runs over 6 heads and stops at the offending one." The plan rewrote that test's fixture
   (`head_count` 1 → 6) and left the offending pair at `head_offsets[0]`, so the walk stops at the
   first head and never reads the other five. Why: a dictated comment was checked for length, for
   `history_refs`, for citation shape — but not against the *index the same fence writes*, which is
   what decides whether the sentence is true. No gate can see this shape; only the evaluator's reading
   did.
2. **A plan sentence attributed three numbers to a command that prints none.** §6 step 8:
   "`app inspect` … prints the same PLE counts the base prints — `ngram_size 4`, `heads_per_ngram 3`,
   `head_count 9`". Those are the task's own base *fixture* values (the base `hand_config()` was 4, 3,
   6, derived 9 — visible in the planner's scratch notes), `src/cli/inspect.zig` prints only
   `config_print_fields`, `fitness/holistic/inspect.expected` holds no PLE field at all, and the paste
   the step promised, §8, does not hold them. Why: nothing in a plan makes a number name the artifact
   that actually holds it, and no checker reads the gate's expected file. Had an implementer complied,
   the false fact would have shipped in a report or a comment.
3. **Two `no_increase` gates ran vacuously this round.** `symbols_bad` 2 and `line_citations` 347
   printed `previous` as `-`, because the last `fitness/history.jsonl` line (T-110) holds both as
   `null` — they are null there for the reason the manifest gives, Strata's checkout absent in that
   run. So the comparison against the last merged count silently did not happen, for the two gates
   whose history is the ten named citation recurrences. Root cause is the evaluator's jq, not a role.
4. **An unpinned sentinel, pre-existing and out of scope by §9.** No fixture reaches
   `if (ple.head_count == 0) return;` with its two factors set, so the suite never says whether such a
   block is "no PLE block" or a mismatch — and this change put its mismatch guard four statements
   below it, while T-100…T-103 will index by exactly that count. The evaluator's first nit and its
   measured fix; the class belongs in a lesson, the fix goes to the nits backlog.
5. **Cost, not failure:** the plan is 4 125 lines because three whole-file appendices total 3 770
   lines (624 + 1 589 + 1 557) for a 145-line product diff, and the planner recorded 1 `compactions`.
   `src/model/config_test.zig`, at 1 589 lines, is the #2 hotspot in `factory/hotspots.sh` and holds
   both of this run's nits.

## Changes made

- `factory/agents/planner.md` (Comments the plan dictates): what a scan *reaches* is decided by the
  index the fence writes, with the 6-heads/index-0 example → prevents a dictated comment that misstates
  where a walk stops, this run's only shipped false line.
- `factory/agents/planner.md` (Build it in a scratch copy first): a §4/§6 sentence saying a command
  *prints* a number must come from that command's output and name the artifact that holds it → prevents
  fixture values dictated as real-model facts, and a `§N` citation pointing at a paste that is not there.
- `factory/lessons.md` (Tests that kill mutants): merged the sentinel case into "a value no input
  distinguishes pins nothing" → prevents adding a guard beside a marker no fixture exercises.
- `fitness/manifest.json`: unchanged. Nothing had margin to ratchet — `comment_ratio` 0.373 against a
  0.38 ceiling, `line_length_max` at its fixed cap, `citations_bad` already a hard zero at 0 — and
  `line_citations` cannot become `<= 0` while 347 remain.

## Proposals

1. **`fitness/evaluate.jq`: never let a temporal gate pass without a comparison.** For
   `no_increase`/`no_decrease`, compare against the last history line that holds a number for that
   metric and print that value in the `previous` column; if no such line exists, report the row as not
   compared, not pass. This round's `symbols_bad` 2 and `line_citations` 347 both showed `previous`
   `-` because T-110's history line has them as `null` (Strata's checkout absent in that run), so two
   of the three citation gates were vacuous — and the citation class is the one the retros named ten
   times.
2. **Backlog: pin the real model's PLE counts as data.** Add `ple.ngram_size`, `ple.heads_per_ngram`
   and `ple.head_count` to `config_print_fields` in `src/cli/inspect.zig` and to
   `fitness/holistic/inspect.expected`, so `real-model-inspect` pins the set the new guard accepts
   rather than only proving the command did not fail, and a plan sentence about "the PLE counts
   `inspect` prints" becomes checkable. Outside every role's reach (`src/cli` and `fitness/**`), and
   T-100…T-103 index arrays by these counts.
3. **Backlog: split `src/model/config_test.zig`** (1 589 lines, 54 tests, #2 hotspot: 3 tasks and
   1 631 lines changed; both of this run's nits sit in it) at its one existing seam, line 1233
   `// ---- a Config built without a file`: the GGUF-fixture parsing tests above, the hand-built
   `Config`/`validate` tests below, both registered in `src/model.zig`'s test block. Whole-file
   appendices price a task at its file's size: this plan pasted 3 770 lines of fence for a 145-line
   diff and its planner compacted once.
4. Noted, no decision needed: `fuzz_edges` printed 844, 845 and 868 for one and the same tree —
   corpus warmth, advisory `track`, already explained in the manifest. The two nits carry into the nits
   backlog by themselves, so neither becomes a proposal here.
