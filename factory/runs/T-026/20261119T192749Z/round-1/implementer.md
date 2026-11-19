# T-026 round 1 — implementer report

## Summary

Renamed every `acceptance_*` test fixture identifier to `example_*` and rewrote every
`the acceptance file` phrase to `the example file`, exactly as plan §4 dictates. No behaviour, no
test, no assert, no byte value changed. `history_refs` 7 → 0; every other metric is identical to the
baseline.

Commands run, in plan order:

1. Baseline `fitness/run.sh` on the unedited tree — reproduced plan §6 step 1 exactly:
   `loc 6406`, `tests 131`, `functions 103`, `assert_density 2.4302325581395348`, `history_refs 7`,
   `line_length_max 98`, `fn_lines_max 40`, `vacuous_asserts 0`, `usize_count 0`,
   `allocation_sites 2`, `todo_count 0`, `build_ok 1`, `test_ok 1`, `fmt_ok 1`, `inspect_real_ok 1`.
2. `grep -rni acceptance src/ | wc -l` → **66** lines (63 `src/gguf/file.zig`, 3
   `src/gguf/builder.zig`); `grep -rno acceptance src/ | wc -l` → **70** occurrences. Both match §6.
3. The §6 step 3 `sed` over the two files (identifier-only, word-boundary anchored).
4. `s/the acceptance file/the example file/g` then the capitalised form, over the two files — the
   nine phrases now read word-for-word as §4 lists them (checked each of the nine sites:
   `file.zig` 231, 242, 253, 272, 379, 413; `builder.zig` 269, 290, 302).
5. `grep -rni acceptance src/` → **no output**. The class grep
   `grep -rnE '//.*\b(the acceptance|this task|mutant|the (planner|evaluator|reviewer)|T-[0-9]{3})' src/`
   → **no output**. A deliberately wider class grep (backlog, task id, factory roles, retro,
   orchestrator, verdict, feedback, `round [0-9]`, quoted `pub` declarations) over every `src/`
   comment returns only four false positives: `gate` inside "propagated" (`src/main.zig:430`) and
   `T-1` inside `alignment-1` / `count-1` (`src/gguf/tensor_info.zig:695`,
   `src/gguf/model_files.zig:274,286`). Nothing the metric or the acceptance's second bullet counts.
6. `zig fmt src build.zig` changed nothing (diff stat identical before and after);
   `zig fmt --check src build.zig` exits 0.
7. `zig build` exit 0, `zig build test` exit 0 (131 tests pass), then the fitness runner — table in
   Fitness below.
8. Diff reviewed (see Deviations for the line count).

No comment was added to explain the rename; no `fitness/**`, `docs/**`, `factory/**`, `build.zig` or
`build.zig.zon` file was touched.

## Files changed

- `src/gguf/file.zig` — 63 changed lines (63 removed, 63 added): the 8 fixture constants
  (231–240), the two test-helper doc comments (242, 253), `build_acceptance` → `build_example_file`
  (255 plus its 10 call sites), the two inline comments (379, 413), the test name (272), and every
  use of the constants in the tests below.
- `src/gguf/builder.zig` — 3 changed lines (269, 290, 302): phrases only. Its own `example_*`
  constants and `build_example` were left alone, as §9 requires.

Nothing else in the tree: `git status --short` lists exactly these two files (`zig-out/` is
gitignored).

Proof the edit is rename-only: applying the inverse renames (`example_data_bytes|infos_end|
data_start|file_bytes|weight_name|weight_offset_field|offset_field` → `acceptance_*`,
`build_example_file` → `build_acceptance`, `the/The example file` → `the/The acceptance file`) to
the edited `src/gguf/file.zig` reproduces the original file byte for byte; the same over
`src/gguf/builder.zig` differs only at the 3 lines where the original already held its own
`example_data_bytes` / `example_file_bytes` (the inverse sed over-normalises names that were never
`acceptance_*` there — the forward sed touched only those 3 comment lines).

## Deviations from the plan

- §3/§6 step 8 say 126 changed lines in `file.zig` and 132 in total; `git diff --numstat` reports
  64/64 there (134 total). GNU `diff` counts 63 changed line pairs in `file.zig` and 3 in
  `builder.zig` — 66 changed lines, equal to step 2's grep count of 66 lines. The gap is git
  splitting one hunk across an unchanged line, not extra content: every one of the 66 changed lines
  is a rename of one of the eight identifiers or of the phrase, verified by the inverse-rename check
  above. No deviation in the edit itself.
- §6 step 7 suggested `zig build test --prefix "$TMPDIR/zig-out"` for a read-only sandbox; this
  worktree is writable and `zig-out/` is gitignored, so plain `zig build` / `zig build test` (the
  commands the prompt names) were used.
- None else. All eight renames, all nine replacement texts, the untouched files of §9, and the
  decision to leave `fitness/manifest.json` alone were done as written.

## Fitness

All gates pass (`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"`, run on the edited tree):

| metric | baseline | after | gate |
|---|---|---|---|
| build_ok / test_ok / fmt_ok | 1 / 1 / 1 | 1 / 1 / 1 | pass |
| fn_lines_max | 40 | 40 | pass (<= 70) |
| line_length_max | 98 | 98 | pass (<= 100); `awk 'length>98'` over both edited files prints nothing |
| assert_density | 2.4302325581395348 | 2.4302325581395348 | pass (>= 2) |
| recursive_fns / unbounded_loops / swallowed_errors | 0 / 0 / 0 | 0 / 0 / 0 | pass |
| vacuous_asserts | 0 | 0 | pass (hard zero) |
| dependencies / parse_errors | 0 / 0 | 0 / 0 | pass |
| tests | 131 | 131 | pass (no_decrease) |
| usize_count | 0 | 0 | pass |
| allocation_sites | 2 | 2 | track |
| **history_refs** | **7** | **0** | pass (no_increase) |
| inspect_real_ok | 1 | 1 | pass (advisory) |
| todo_count | 0 | 0 | pass |
| loc | 6406 | 6406 | track |

Matches plan §8's measured table exactly. No mutation pass run, per §7.

## Concerns

- None blocking. The gate stays `no_increase` off 7; the flip to `<= 0` is the retro's job after the
  merge (plan §8, backlog). Until that flip lands, a reintroduced phrase would only be caught by
  `no_increase` against 0 — which it would fail — plus the tree-wide grep.
