# Implementer — T-029 round 1

## Summary

One nit, dropped with a reason: **no product line changed**. The nit's own first words are
"Nothing to fix in this change", and re-measuring over this tree confirms it — the class it guards
is empty, and the two things it names (the analyzer's phrase list, the manifest's flip to `<= 0`)
are respectively outside this round's paths and already in the desired state.

The whole nit list is one bullet (`factory/runs/T-026/20261119T192749Z/round-1/evaluation.md:66-71`;
`grep -n '## Nits'` prints `66`, the file ends at line 71, so the section holds exactly one bullet):

> - Nothing to fix in this change. For the retro's flip to `<= 0`: the analyzer's phrase list at
>   `fitness/analyzer/src/main.zig` counts `the acceptance` but not the new `the example file`
>   naming, which is correct — the new phrases describe the fixture; noted only so the flip is not
>   mistaken for over-permissiveness.

### Drop reason (numbered, three measured parts)

1. **Nothing is left to fix.** The four class greps of the plan's §4.2 each print nothing (exit 1),
   and the instrument measures `history_refs` = `0` in this round's fitness run. So no `src/`
   comment narrates a task id, a mutant, a factory role, a task document, or a quoted declaration.
2. **The gap the nit names is deliberate, and closing it would damage the gate.** The phrase list
   is a list of *origin*-narrating phrases. "the example file" names *what* the fixture is — three
   entries, two tensor infos, padding to the default alignment — which is exactly what T-026 asked
   comments to say. Adding it to `narrates_history`'s list would flag correct comments and turn a
   hard-zero gate into one that pushes writers back toward vague prose. The probes below show both
   sides of that line, and the third probe shows the list still catches the role phrasing.
3. **The files the nit points at are not this round's to edit.** `fitness/analyzer/` and
   `fitness/manifest.json` are the measuring instrument (`fitness/run.sh:9-10`: the analyzer "is
   built from the checkout this script lives in, never from <project-dir>, so the code under
   evaluation cannot change its own measuring instrument"), and the round's paths are `src/ tests/
   bench/ build.zig build.zig.zon`. Independently, the flip the nit was written around is already
   in place — `fitness/manifest.json:146-153`, `no-history-comments`: `"metric": "history_refs"`,
   `"op": "<="`, `"threshold": 0`, `"gate": true` (measured, lines 149-152).

## Checks run in this session

Claim set of plan §4.1, re-measured here (not copied from the plan):

- **C1 — the list counts `the acceptance`: true.** `fitness/analyzer/src/main.zig:687-690` lists
  `"mutant", "this task", "the acceptance", "the evaluator", "the planner", "the reviewer",
  "pub const ", "pub fn "` (`comptime assert(phrases.len == 8)` at line 691). Probe
  `// the acceptance names this case` → `history_refs` = `1`.
- **C2 — it does not count `the example file`: true.** Probe
  `// the example file holds two entries and a 32-byte pad` → `history_refs` = `0`. Companion probe
  `// the planner wrote this` → `history_refs` = `1`, so the list still guards its class.
- **C3 — the retro's flip to `<= 0` is already done.** Measured above (manifest 149-152).

Probe commands, run against the analyzer this round's `fitness/run.sh` built, outside the tree
(`$TMPDIR/probe`, nothing written into `tests/`):

```sh
a=$HOME/.local/state/factory/analyzer/bin/analyzer   # FACTORY_STATE default; built by run.sh above
printf 'const a: u8 = 1; // the acceptance names this case\n' > acceptance.zig
printf 'const a: u8 = 1; // the example file holds two entries and a 32-byte pad\n' > example.zig
printf 'const a: u8 = 1; // the planner wrote this\n' > role.zig
"$a" acceptance.zig | jq '.summary.history_refs'   # 1
"$a" example.zig    | jq '.summary.history_refs'   # 0
"$a" role.zig       | jq '.summary.history_refs'   # 1
```

Measured output: `1`, `0`, `1` — the plan's §4.1 predictions.

Class greps over the current tree — all four print nothing, exit 1:

```sh
grep -rnE '//.*\b(the acceptance|this task|mutant|the (planner|evaluator|reviewer)|T-[0-9]{3})' src/   # exit 1
grep -rnE '//.*(pub const |pub fn )' src/                                                              # exit 1
grep -rni acceptance src tests                                                                         # exit 1
grep -rnE 'T-[0-9]{3}' src                                                                             # exit 1
```

The renamed vocabulary the nit endorses is present and unflagged: `grep -rn 'example_' src` prints
109 lines (the `example_*` layout constants and `build_example_file` of `src/gguf/file.zig:231-276`,
plus `src/gguf/builder.zig`), and 9 lines contain the phrase "example file" — none of them counted
as a history ref.

Borderline instances, re-ruled here. The widened class grep
`//.*(backlog| the plan|retro|orchestrat|implementer|verdict|evaluat|journal|fitness|formerly|renamed|used to|previously|now |no longer)`
hits exactly the four lines the plan predicts — `src/gguf/file.zig:497` ("`data_start` (288) now
points past the end (287)"), `src/gguf/file.zig:836` ("is now absent"),
`src/gguf/tensor_info.zig:122` ("are still refused together"), `src/gguf/header.zig:266` ("The magic
is valid now"). Each describes the bytes or the lookup under test, not how the code came to be, and
T-026's task text (task ids, mutants, factory roles, task documents, quoted declarations) does not
reach them. **No change**, consistent with the plan's §Assumptions.

Out of scope, untouched as the plan requires: every file under `fitness/` (phrase list in either
direction, manifest), `docs/`, `BACKLOG.md` including its `status:` line, and every `factory/` file
except this report. No probe file, no new test, no fixture, no comment rewrite, no mutation run.

## Files changed

None. `git status --short` printed nothing and `git diff --numstat` printed nothing before this
report was written, and this report is the only file this round adds. No file under `src/`, `tests/`,
`bench/`, `build.zig` or `build.zig.zon` was created, deleted, renamed or reformatted — in particular
the `example_*` constants, `build_example_file`, and the comments of `src/gguf/file.zig:231-276` and
`src/gguf/builder.zig` are untouched.

## Deviations from the plan

None in substance. One wording note: the plan's §7 calls the analyzer's `history_refs_first_line`
"the pointer" for the hypothetical fix branch (a `history_refs` ≥ 1). That branch never arose —
`history_refs` measures 0 — and in the single-file probes the field came back `null` in both the
`summary` and the per-file record, so the pointer that would actually be used is the per-file
`history_refs` count in the analyzer's JSON (`files[].history_refs`, alongside `path`). Nothing was
changed on account of it.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **all gates pass** (`pass: true`, manifest
`64d5eb78d16e`, analyzer `e86459468c35`). `zig build` and `zig build test` exit 0; `zig fmt src
build.zig` changes nothing (the tree is already formatted, and it printed no file names). Every
metric equals the plan's §8 baseline, as an empty diff requires:

| metric | plan §8 prediction | measured |
| --- | --- | --- |
| build_ok | 1 | 1 |
| test_ok | 1 | 1 |
| fmt_ok | 1 | 1 |
| fn_lines_max | 40 | 40 |
| line_length_max | 98 | 98 |
| assert_density | 2.4022988505747125 | 2.4022988505747125 |
| recursive_fns | 0 | 0 |
| unbounded_loops | 0 | 0 |
| swallowed_errors | 0 | 0 |
| vacuous_asserts | 0 | 0 |
| dependencies | 0 | 0 |
| parse_errors | 0 | 0 |
| tests | 133 | 133 |
| usize_count | 0 | 0 |
| allocation_sites | 2 | 2 |
| history_refs | 0 | 0 |
| inspect_real_ok | 1 | 1 |
| todo_count | 0 | 0 |
| loc | 6472 | 6472 |
| mutation_score | null (no src diff) | unset in the table (`-`); `"mutation": null` in `fitness.json` |

No gate fails. `mutation_score` is unset because the run had no `FITNESS_MUTATION_BASE`; with an
empty `src/` diff the orchestrator's mutation pass has no changed lines to plant in, and per the plan
no whole-tree mutation run was started.

## Concerns

- **The acceptance is satisfied by a reason, not a diff**, so the round's evidence lives only in
  this report. If the orchestrator's `finish_approved` expects a product diff for the
  `fitness/history.jsonl` row, note that `loc` 6472 and `tests` 133 are the same as the last row —
  the temporal gates cannot move.
- **The phrase-list gap stays open by decision, not by oversight.** `narrates_history`'s own test
  (`fitness/analyzer/src/main.zig:979-987`, assertions 980-986) pins neither `"the acceptance"` →
  true nor `"the example file"` → false, so C1/C2 here rest on the probes above rather than on the
  factory's test suite. Adding those two assertions is a `fitness/` change and belongs to a human if
  they ever want a phrase added; a later round must not "helpfully" add `example file` to the list.
- **A zero-line round is indistinguishable from a no-op in `git`.** Step 6's `git status --short` /
  `git diff --numstat` are the only guards against invented work; both printed nothing here. If a
  future nit-round reports the same verdict, the fitness table is the check: any metric moving off
  the baseline means an unauthorized edit.
