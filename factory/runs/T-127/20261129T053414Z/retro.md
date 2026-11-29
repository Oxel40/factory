# Retro T-127 — 20261129T053414Z

## Outcome

`inspect --metadata` was approved in one round with every gate green: 385 test steps,
`inspect_real_ok` 1, `tests` 549 (+6), `product_diff_lines` 671 over three files, and a mutation
pass that planted 25 and killed 24 with 0 survivors — the analyzer reached the new lines this time.
The two nits are both in the plan's own sentences, and both come from one decision the plan made
and never pinned: a dumped string prints its newlines raw. The retry was cheap in rounds and
costly in clock: planner 4 774 s over two attempts (3 `compactions`), implementer 1 306 s,
evaluator 1 275 s. This task is also the answer to T-114's proposal 3 — the humans asked for a
command that says what the real shard's metadata holds, and it landed.

## What went well

- The plan was real code. `plan_files_applied: 2` of 2: both whole-file fences parsed and landed,
  and the evaluator's `diff` of each fence against the tree reported **zero** differing lines, so
  every false line in the round was authored by the planner, not by a rewrite.
- The plan's measured numbers that mattered were measured: §6's usage line 122 → 123 matched the
  fence exactly (`wc -c -l`), §6's comment counts matched, and the acceptance paste — the plain run
  byte-identical to `fitness/holistic/inspect.expected` (41 lines) and the PLE pair present — was
  run by the planner in scratch *and* re-run by the implementer against the real 83.6 GB shard
  without a `Killed` (the T-114 hazard: `head -c` piped into python).
- The implementer's six Deviations are the best part of the journal and every one of them was
  true on inspection: a `///` for `inspect` that Appendix A parked above the `Request` struct, two
  base sentences about tensor-info types that are wrong about the tree (an `array` carries a count
  *and* an element type; `gguf_type_name` answers `string` for an array's element, not `str`), an
  omitted header clause, a fence that ended in a blank line, and a mutation survivor it closed with
  a test the plan never named.
- The mutation section was informative rather than empty: 35 generated, 25 planted, 10 rejected by
  the build (the tool's known habit of dropping an argument's first character), 24 killed, 1
  equivalent claim accepted, and the evaluator's seven hand plants — where every real finding is
  found in an all-test-once round.

## What went wrong

- **One typed key cost a planner attempt.** The orchestrator rejected attempt 1 with
  `fitness-prediction keys that the analyzer does not measure: size`. `size` is the
  **manifest's `id`**; its metric is `loc`, and `loc` is already in the block — a key the
  validator's known-key list happens to hold, not one the planner chose. `diff` of
  `plan-attempt-1.md` against the final `plan.md` is two lines: the retry re-measured nothing, it
  deleted `size` and `fuzz_edges`, because attempt 1 had already written the plan to disk at
  second 4 638. So the 140 s is the honest price and the 4 774 s is mostly the 1 406 fenced lines
  and three compactions — but the *note* the orchestrator wrote describes a planning failure that
  did not happen.
- **The same block held four more impossible values, and `plan_problems` printed 0.** The block
  carries `files: 87` (a 66-file repo), `functions: 372` (419), `asserts: 2118` (691) and
  `density_functions: 1040` — larger than its own `functions`, an ordering
  `fitness/analyzer/src/main.zig` refuses with `assert(summary.density_functions <=
  summary.functions)`. All four were retyped into a JSON block instead of piped out of the scratch
  run that produced the numbers. A `jq` diff of `plan_prediction` against `plan_actual` finds them
  in one line, and nothing in the pipeline does that today.
- **"one line per metadata key" is the round's fiction, and it was refuted by the planner's own
  command.** §2 decides the dump prints strings exactly as stored — no escaping, no truncation —
  which means `tokenizer.chat_template`, `tokenizer.ggml.pre` and `tokenizer.ggml.byte_fallback`
  print over several lines. The planner ran the real shard into `$TMPDIR/meta.out` and measured 291
  lines against a 41-line report; the sentence then appears in the file's `//!` header
  (`inspect.zig:4`), in `Request`'s doc comment (`:208`) and in `write_report`'s (`:227`), and in
  §1 and the §7 test name. The implementer copied all three verbatim and flagged the mismatch as a
  possible follow-up; the evaluator's hand plant truncated at the first newline and every test
  stayed green. The missing fact is the *test*: no fixture string contains a newline, so the tree's
  own tests cannot say which behaviour is intended — and the follow-up the implementer imagined
  ("print it escaped") would have falsified three comments the plan dictated.
- **The flag guard was tested only for the refusals the plan listed.** `parse_args` matches a flag
  with `eql`; §7.10's refused set is `--m`, `-m`, `--metadata=1`, `--meta`, `-metadata`, `inspect
  --metadata`. `eql` → `startsWith` — i.e. `--metadata=x` accepted as the flag — exits 0, and the
  mutation tool has no `eql` → `startsWith` operator, so only the evaluator's plant saw it. The
  refused set needed a longer name with the right prefix; the plan had one (`--meta`) and still
  missed, because its own guard comment says the point is "the wrong **count**" (`run.zig:258`).
- **The plan's fences shipped a formatting failure, and the report's numbers were not reconciled
  with each other.** Appendix A ended in a blank line, so `ec74b6f` — the tree the *orchestrator*
  committed — failed `zig fmt --check`, and Appendix A's heading said 1 018 lines where the fence
  held 1 019; the implementer deleted the blank line. That is the same class as T-114's and T-115's
  unparseable fences and T-129's missing `zig fmt`: the check belongs where the bytes are written.
  And the round left three lines of prose that do not reconcile: the report's "250 metadata lines —
  one per entry" against 250 dump lines for 67 entries; "the tail of the file is
  `split.tensors.count`" with `general.tags` (line 291, not 289) last; `fuzz_edges` 895 in the plan
  and 842 in the gate — the noise T-129 already asked to stop scoring.
- `factory/hotspots.sh report . 20` — which every retro is told to read — printed **nothing** and
  exited 141, in this worktree and in `/home/erik/factory`. Under `set -euo pipefail`,
  `counted=$(task_commits … | wc -l)` dies when its `head -n "$tasks"` closes the pipe before `awk`
  finishes; `hotspot_rows` ends the same way. I rebuilt the table by hand (python over
  `git show --numstat`) to answer the hotspot question at all.

## Changes made

- `factory/agents/planner.md`, Guidance: the `fitness-prediction` block is piped out of the scratch
  run's JSON, not typed — the keys are analyzer **metric** names, not manifest `id`s. Prevents: the
  rejected attempt and the four values that violate the analyzer's own invariant.
- `factory/agents/planner.md`, Guidance: `zig fmt --check` the `awk`-extracted fence, beside
  `zig ast-check` and `uniq -d`, and its line count against the heading. Prevents: a committed tree
  that fails `format` and a §3/§6 count off by one because the fence's blank line was not counted.
- `factory/agents/planner.md`, Guidance (§Tests): an exact-match guard is pinned with a *longer*
  spelling in the refused set, and a §2 decision *not* to transform printed output needs a fixture
  input that shows it (a string holding a newline). Prevents: this round's two evaluator plants, and
  the follow-up that would have "fixed" the wording by falsifying it.
- `factory/agents/planner.md`, Guidance (§Comments): a quantifier about printed shape (`one line per
  X`) is a count over the artifact — compare the lines printed with the things printed. Prevents: the
  round's only nits, which were three copies of one sentence the run's own `wc -l` refuted.
- `factory/agents/retro.md`, Guidance: `plan_prediction` against `plan_actual` in one `jq`, because
  `plan_problems: 0` says nothing about the block. Prevents: a future retro calling a rejected
  attempt a planning failure without looking at the two-line diff.
- `fitness/manifest.json`: **no change.** Every threshold that has a margin is a `fixed` style rule
  (`function-length` 1.14 against 55, `line-length` 0 against 0, `assert-density` 2.04 against
  1.5, `max-terms` 8 against 10). The only non-`fixed` gate with any margin is `comment-ratio`,
  measured 0.311 against a 0.32 cap — 0.9 points, on a repo whose last four sweeps pushed that
  number up. Ratcheting it is a human call, not a ratchet.
- `factory/lessons.md`: **no change.** It is at 1 798 of 1 800 words and every shape this run met is
  already a lesson (measured facts, dictated comments, guards pinned on both sides). The fix belongs
  in the planner's own Guidance and in the two checks named under Proposals.

## Proposals

1. **`plan_apply` should check the fences it writes.** After applying, run `zig fmt --check` (and
   `zig ast-check`) over the changed tree and note any file that fails, exactly as `plan_problems`
   notes a missing appendix. T-127's Appendix A ended in a blank line, so `ec74b6f` — the orchestrator's
   own commit — failed the `format` gate, and the fence's heading count was off by the line the fence
   actually held. The implementer found both; the check costs a second and belongs where the bytes
   are written. Build it next to the three open fence-content checkers (T-114 prop 2, T-115 prop 2,
   T-129 prop 1), not beside `citations_bad`, which is still unbuilt after four acceptances.
2. **Fix the prediction block at both ends** (`iterate.sh:583-611`, the same place as T-115 prop 1 and
   T-129 prop 2). Resolve known keys through the manifest — `jq -r '.functions[] | .metric, .id'` —
   so `size` is accepted as a synonym for `loc` rather than rejecting a finished 1 533-line plan over
   one word; and add a `plan_prediction_off` count that diffs `plan_prediction` against the round's
   `plan_actual`, so a typed value is named without a retro's grep. T-127 shipped four, one of which
   the analyzer itself refuses internally.
3. **`factory/hotspots.sh` prints nothing at all.** `counted=$(task_commits "$repo" "$tasks" | wc -l)`
   and the `hotspot_rows` pipeline each end in `head -n "$tasks"`; once the repo has more task commits
   than `tasks` (20), the closed pipe gives `awk` a SIGPIPE, `pipefail` makes the substitution fail,
   and `set -e` kills `report` before it prints a byte — exit 141. Replace `head -n N` with
   `awk 'NR<=N'` in both, or mask the substitution. Every retro needs this table, and this one had to
   rebuild it by hand.
4. **Hotspots: no new task from this run, but a row to watch.** Rebuilt by hand over the last 20
   merged tasks (`size × tasks`, lines now): `src/model/weights.zig` 3 380,
   `src/model/config_test.zig` 2 618, `src/model/config.zig` 3 710, `src/model/testing.zig` 1 692,
   `src/model/weights_test.zig` 1 562, `tests/golden/hc_mix_test.zig` 1 434,
   `tests/golden/gdn_step_test.zig` 1 298. T-127 touched none of them — `src/cli/inspect.zig` (543
   changed lines) and `src/cli/run.zig` (127) are one-task rows. But this task fenced 1 406 whole-file
   lines for a 671-line diff, and `src/cli/inspect.zig` is now 1 081 lines holding the `Request`, the
   report printers, the metadata dump and both files' tests: if a second task opens it, take T-126's
   proposal-2 backlog entry for it rather than fencing it again. Two small backlog facts in the same
   file while someone is there: `symbols_bad` is still 1 because of `dual_hidden_size` (T-115's note;
   its line moved from 134 to 142 with this change), and `tests/golden/dense_attn_test.zig`, the top
   row of T-126's proposal 2, is already swept in T-130.
5. **A human pin, from the task itself:** the new `--metadata` output has no holistic `.expected`
   pin — `task.md` says the humans write one once this lands, and this run is where it can be
   written. Its content is `$TMPDIR`-gone; regenerate it with the implementer's two commands (plain
   run compared byte for byte with `fitness/holistic/inspect.expected`, then the `--metadata` run).
   While that file is open, note what the run left un-reconciled so the pin records the truth: the
   first shard holds 67 metadata entries, the dump is 250 lines because three strings carry their
   own newlines, the last entry is `general.tags`, and the `fuzz_edges` row is noise (T-129 prop 2).
