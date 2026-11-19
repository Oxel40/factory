PLAN

## T-029: Follow up the evaluator nits from T-026

## 1. Goal

Close the one nit the T-026 evaluation left: verify against this tree that it asks for nothing,
and record that verdict — with the commands and their measured output — in the implementer's
report. The product change is **zero lines**: the nit's own words are "Nothing to fix in this
change", and what it describes (the analyzer's phrase list, the manifest's flip) is both already
in the desired state and outside the paths this round may edit.

## 2. Assumptions

- **The nit list is one bullet.** `task.md:7-11` quotes exactly one bullet, and it is the whole
  `## Nits (non-blocking)` section of the approved evaluation
  (`factory/runs/T-026/20261119T192749Z/round-1/evaluation.md:66-70`, measured: the heading is at
  line 66 and the section holds one bullet). So "every nit above" is one item, and the task's
  second clause — "drop the others with a reason" — is the branch that applies.
- **"the report" in `task.md:14` is the implementer's own `round-1/implementer.md`.** That is the
  only document this round writes, and the acceptance is one sentence about a reason being stated.
- **The flip the nit mentions already happened.** `fitness/manifest.json:146-153` is
  `no-history-comments` with `"metric": "history_refs"`, `"op": "<="`, `"threshold": 0"`,
  `"gate": true` — the `<=` 0 the nit refers to, landed by the T-026 retro. Nothing to do.
- **The analyzer's phrase list is not this task's to touch.** `fitness/run.sh:9-10`: the analyzer
  "is built from the checkout this script lives in, never from <project-dir>, so the code under
  evaluation cannot change its own measuring instrument". The plan's paths are `src/ tests/ bench/
  build.zig build.zig.zon`; `fitness/` is not among them. Independently, the evaluator called the
  current list "correct", so no edit is wanted either.
- **A zero-line round is mechanically fine.** `factory/lib.sh:91-95 worktree_commit` skips an
  empty commit; `factory/iterate.sh:343-349` squash-merges the branch, which carries this round's
  journals and the `fitness/history.jsonl` row appended by `finish_approved`. Measured: with no
  `src/` diff, `fitness/mutate.sh` prints `### Mutation: 0 of 0 mutants killed` and exits 0 (a
  fresh clone at `846778a`, base `HEAD`), so the fitness table records no "could not run" noise.
- **Borderline instances, ruled:** my own widened class grep over `src/`
  (`//.*(backlog| the plan|retro|orchestrat|implementer|verdict|evaluat|journal|fitness|formerly|
  renamed|used to|previously|now |no longer)`) hits four lines — `src/gguf/file.zig:497`
  ("`data_start` (288) now points past the end"), `src/gguf/file.zig:836` ("is now absent"),
  `src/gguf/tensor_info.zig:122` ("are still refused together"), `src/gguf/header.zig:266`
  ("The magic is valid now"). All four describe the bytes at hand, not how the code came to be —
  same false positives T-026's evaluation listed. **No change**, and T-026's task text ("no
  backlog task ids, mutants, the factory's roles, task documents, quoted declarations") does not
  reach them.

## 3. Files

| file | change |
| --- | --- |
| `src/**`, `tests/**`, `bench/**`, `build.zig`, `build.zig.zon` | **none** — this task changes no product line |
| `factory/runs/T-029/20261119T205328Z/round-1/implementer.md` | the deliverable: the nit quoted, the four checks with their outputs, and the numbered drop reason |

Probe files used by step 4 of §6 go under `$TMPDIR` only. A probe written into `tests/` would be
an added test — out of scope, and it would move `tests` and `loc` for no reason.

## 4. Design

There is no new code, so this section is the claim set the report must carry, each with the one
command that measures it. Every number below was run in this session on `846778a`; the implementer
re-runs them and pastes its own output (never copies these numbers).

### 4.1 The nit's three factual claims, and the verdict on each

| # | claim | measured this session | verdict |
| --- | --- | --- | --- |
| C1 | the analyzer's phrase list counts `the acceptance` | `fitness/analyzer/src/main.zig:687-690` lists `"mutant", "this task", "the acceptance", "the evaluator", "the planner", "the reviewer", "pub const ", "pub fn "`; a one-line probe comment `// the acceptance names this case` gives `.summary.history_refs` = `1`, first line `1` | true |
| C2 | it does not count `the example file` | probe comment `// the example file holds two entries and a 32-byte pad` gives `history_refs` = `0`; probe `// the planner wrote this` gives `1` (the list still guards its class) | true |
| C3 | the retro's flip to `<= 0` | `fitness/manifest.json:149-152`: `"metric": "history_refs"`, `"op": "<="`, `"threshold": 0`, `"gate": true` | already done, by the retro |

So the nit describes the tree correctly and asks for no edit: the sentences after "which is
correct" are the evaluator's context for the retro, not an instruction.

### 4.2 Whether anything of that nit class still holds in the tree

The task's operative test is "fix the ones that still hold". Measured over the current tree, none
does — four greps, all exit 1 (no match):

```sh
grep -rnE '//.*\b(the acceptance|this task|mutant|the (planner|evaluator|reviewer)|T-[0-9]{3})' src/
grep -rnE '//.*(pub const |pub fn )' src/
grep -rni acceptance src tests
grep -rnE 'T-[0-9]{3}' src
```

and the instrument itself agrees: `history_refs` = `0` in the fitness run of §4.3. The renamed
vocabulary is present and unflagged — `grep -rn 'example_' src` prints the 20-odd `example_*`
constants and the `build_example_file` helper of `src/gguf/file.zig:234-276`, and
`src/gguf/builder.zig` alongside them.

### 4.3 Baseline fitness, measured this session

`FACTORY_STATE="$TMPDIR/state" fitness/run.sh . "$TMPDIR/fit-base"` on a scratch copy of this tree
→ **all gates pass**, the table of §8. `inspect_real_ok` = 1 (the real model is on this host), so
the M0 criterion is intact before the round starts.

### 4.4 The drop reason the report must state (prose to reproduce, not copy blindly)

Number it as the report's own paragraph; it has three parts, and each is a measured fact:

1. **Nothing is left to fix.** The nit's own first words, confirmed over the tree: §4.2's four
   greps print nothing and `history_refs` measures 0, so no `src/` comment narrates a task id, a
   mutant, a factory role, a task document, or a quoted declaration.
2. **The gap the nit names is deliberate, and closing it would damage the gate.** The phrase list
   is a list of *origin*-narrating phrases. "the example file" names *what* the fixture is — three
   entries, two tensor infos, padding to `alignment_default` — which is exactly what T-026's task
   asked the comments to say. Adding it to `narrates_history`'s list would flag correct comments
   and turn a hard-zero gate into one that pushes writers back toward vague prose. Probes C1 and
   C2 show both sides of that line, and C2's companion probe shows the list still catches the
   role phrasing.
3. **The file the nit points at is not this round's to edit.** `fitness/analyzer/` and
   `fitness/manifest.json` are the measuring instrument (`fitness/run.sh:9-10`), and the manifest
   flip the nit was written around is already in place (§4.1 C3). If a human ever wants a phrase
   added, it is a `fitness/` change with its own task.

## 5. Template

The shape of the report is `factory/runs/T-028/20261119T195320Z/round-1/implementer.md` — a
nit-follow-up report: `## Summary` numbered one entry per nit, `## Files changed`,
`## Deviations from the plan`, `## Fitness`, `## Concerns`. T-028 fixed all five of its nits;
T-029 fixes none and drops one, so `## Summary` says so in its first line and the drop reason of
§4.4 sits under it. `factory/runs/T-028/20261119T195320Z/plan.md` is the plan shape to follow.

No code template: no code is written.

## 6. Steps

1. Read `factory/runs/T-029/20261119T205328Z/task.md` in full; the report's first line copies its
   line 1 (`## T-029: Follow up the evaluator nits from T-026`).
2. Confirm the nit list: `grep -n '## Nits' factory/runs/T-026/20261119T192749Z/round-1/evaluation.md`
   prints line 66, and the section below it holds one bullet. Quote the bullet in the report.
3. `FACTORY_STATE="$TMPDIR/state" fitness/run.sh . "$TMPDIR/fit"` → every gate passes with the
   metrics of §8. (`zig build test` inside it: 133 tests.)
4. Phrase-list probes, outside the tree, using the analyzer `run.sh` just built at
   `${FACTORY_STATE:-$HOME/.local/state/factory}/analyzer/bin/analyzer`:
   ```sh
   a="$TMPDIR/state/analyzer/bin/analyzer"
   printf 'const a: u8 = 1; // the acceptance names this case\n' > "$TMPDIR/probe/acceptance.zig"
   printf 'const a: u8 = 1; // the example file holds two entries and a 32-byte pad\n' > "$TMPDIR/probe/example.zig"
   printf 'const a: u8 = 1; // the planner wrote this\n' > "$TMPDIR/probe/role.zig"
   "$a" "$TMPDIR/probe/acceptance.zig" | jq '.summary.history_refs'   # 1
   "$a" "$TMPDIR/probe/example.zig"    | jq '.summary.history_refs'   # 0
   "$a" "$TMPDIR/probe/role.zig"       | jq '.summary.history_refs'   # 1
   ```
   Measured here: `1`, `0`, `1`. `mkdir -p "$TMPDIR/probe"` first if the probe directory is gone.
5. The four class greps of §4.2 → each prints nothing (exit 1).
6. `git status --short` prints only `factory/runs/T-029/20261119T205328Z/round-1/implementer.md`
   once the report is written, and nothing before that. `git diff --numstat` prints nothing.
7. Write `round-1/implementer.md`: the nit quoted; the outputs of steps 3-5; the drop reason of
   §4.4; the §8 metric table with each value next to the plan's prediction; "no product line
   changed".
8. Stop. No mutation run, no test edits, no comment edits.

## 7. Tests

- **No test is added, changed, or removed.** `tests` stays `133` (measured, both before and after:
  the round's diff is empty, so the `tests-never-shrink` gate cannot move).
- **Negative space the evaluator can check**, i.e. what would make the drop wrong. Each is a
  command whose output this session shows the opposite:
  - `history_refs` measuring **≥ 1** in step 3's table → the drop is wrong; the fix is to rewrite
    the flagged `src/` comment into what the code does, using the analyzer's
    `history_refs_first_line` as the pointer. It measures 0, so this does not arise.
  - Any of the four greps of §4.2 printing a line → same: rewrite that comment. None prints.
  - Probes of step 4: if the `example.zig` probe measured **1**, the list would already flag the
    endorsed vocabulary and T-026's rename would be a gate violation waiting to bite; it measures
    0. If the `role.zig` probe measured **0**, the gate would be permissive where the nit says it
    is not, and the honest report would say so; it measures 1.
- Not covered by any test, and stated in the report: `narrates_history`'s own test
  (`fitness/analyzer/src/main.zig:979-986`) asserts neither `"the acceptance"` → true nor
  `"the example file"` → false, so C1/C2 rest on the probes above rather than on the factory's
  test suite. Adding those two assertions is a `fitness/` change and out of scope here.

## 8. Fitness risks

Baseline, measured this session by `fitness/run.sh` on a scratch copy of `846778a` (every gate
pass): `build_ok 1, test_ok 1, fmt_ok 1, fn_lines_max 40, line_length_max 98, assert_density
2.4022988505747125, recursive_fns 0, unbounded_loops 0, swallowed_errors 0, vacuous_asserts 0,
dependencies 0, parse_errors 0, tests 133, usize_count 0, allocation_sites 2, history_refs 0,
inspect_real_ok 1, todo_count 0, loc 6472`, `mutation_score` unset (no base in that run).

Because the change is empty, **every metric must be identical to the baseline**; any movement in
the round's table means an edit happened that this plan did not authorize. Predicted:

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 40, "line_length_max": 98,
 "assert_density": 2.4022988505747125, "recursive_fns": 0, "unbounded_loops": 0,
 "swallowed_errors": 0, "vacuous_asserts": 0, "dependencies": 0, "parse_errors": 0,
 "tests": 133, "usize_count": 0, "allocation_sites": 2, "history_refs": 0,
 "inspect_real_ok": 1, "todo_count": 0, "loc": 6472, "mutation_score": null,
 "mutants_planted": 0, "mutants_killed": 0, "mutants_survived": 0}
```

Risks and how the plan avoids them:

- **Invented work is the whole risk.** A "helpful" rename, comment, or extra test would move `loc`
  or `tests`, and a new comment could trip the hard-zero `history_refs` or `no-vacuous-asserts`
  gates. Step 6's `git status --short` / `git diff --numstat` is the guard: they print nothing.
- **`no-history-comments` is now a hard zero** (flipped), so any `src/` comment written this round
  would be judged at zero tolerance — one more reason to write none. Measured `history_refs 0`.
- **`real-model-inspect` (gate):** untouched by construction; measured 1 this session with the
  model present.
- **`mutation-score` (advisory):** the orchestrator sets `FITNESS_MUTATION_BASE`; with an empty
  `src/` diff `changed_files` is empty, so `fitness/mutate.sh` reports `0 of 0` and exits 0
  (measured on a clone at this revision). Do not run a whole-tree mutation pass to "have numbers":
  it is ~500 s with an unchanged worktree diff, which is the watchdog's stall.
- **Temporal gates** (`tests-never-shrink`, `no-vacuous-asserts`, `explicit-int-sizes`): all read
  the same tree as `fitness/history.jsonl`'s last row, measured identical.
- **Stall risk is low** — the round's total work is one fitness run plus four greps and three
  probes.

## 9. Out of scope

- **Any product edit.** No file under `src/`, `tests/`, `bench/`, `build.zig`, `build.zig.zon` is
  created, deleted, renamed, or reformatted. In particular: do not touch the `example_*` constants,
  `build_example_file`, or the comments of `src/gguf/file.zig:231-276` and
  `src/gguf/builder.zig` — that naming is the one the nit endorses.
- **`fitness/`** — the analyzer's phrase list at `fitness/analyzer/src/main.zig:687-690` and
  `fitness/manifest.json` are not to be edited, in either direction. Do not add `the example file`
  (or `example file`) to the phrase list; that is the change the nit explicitly calls unnecessary,
  and it is outside this round's paths.
- **`docs/`, `BACKLOG.md`** (including its `status:` line — the orchestrator owns it), and every
  `factory/` file other than the implementer's own `round-1/implementer.md`.
- No new tests, no new fixtures, no probe files inside the repository, no C harness.
- No mutation run, no coverage run, no re-verification of T-026's rename diff, no re-litigating
  T-026's evaluation; this task has one nit and one verdict.
- No report file other than `round-1/implementer.md`; in particular do not write a `report.md`
  into the run directory.
