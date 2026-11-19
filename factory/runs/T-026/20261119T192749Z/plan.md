PLAN

## T-026: Comments say what the code does, not where it came from

## 1. Goal

Every `src/` comment says what the code does, never where it came from: the nine `the acceptance`
phrases become `the example file`, the eight `acceptance_*` fixture identifiers become `example_*`,
and `history_refs` goes 7 → 0 with no behaviour change and no test lost.

## 2. Assumptions

- The class to fix is the one `history_refs` measures **plus** the identifier names the guidance
  names. Verified class grep over the whole tree, run this session (the same greps are §6 steps 2
  and 5): the only offenders anywhere in `src/` are the nine `the acceptance` phrases in
  `src/gguf/file.zig` and
  `src/gguf/builder.zig`. There is no `T-[0-9]{3}` task id, no `mutant`, no `this task`, no factory
  role (`the planner` / `the evaluator` / `the reviewer`), and no quoted declaration (`pub const `,
  `pub fn `) inside a `src/` comment.
- Borderline instances ruled **not history — leave alone** (they describe the code, not its history;
  `history_refs` does not count them, and removing them would delete information):
  - `src/gguf/tensor_type.zig:9` cites `third_party/llama.cpp/ggml/src/ggml-common.h` — AGENTS.md
    *requires* a citation for ported code.
  - `docs/GGUF.md` / `docs/ROADMAP.md` references (e.g. `src/main.zig:202`,
    `src/model/config.zig:1,40,47,248,279,885`) — product spec documents a `src/` reader can open,
    not a task document.
  - "an implementation that read the count first would …" comments
    (`src/gguf/metadata.zig:488,625`, `src/gguf/tensor_info.zig:349,433`, `src/main.zig:337`,
    `src/model/config.zig:556`, `src/gguf/file.zig:163,687`) — they state which guard fires first,
    i.e. what the test pins.
- The fixture is the *same* 644-byte file `builder.zig` already builds and already calls
  `example_*` (`example_file_bytes`, `example_data`, `build_example`), so `example_` is the name
  that already exists in the tree; the rename aligns `file.zig` with it rather than inventing a
  third name.
- `history_refs` stays a `no_increase` gate. Flipping it to `<= 0` is the retro's job after the
  merge (the backlog entry says so); the implementer must not touch `fitness/manifest.json`.

## 3. Files

| File | Purpose |
|---|---|
| `src/gguf/file.zig` | 67 of the 70 `acceptance` occurrences, over 63 lines (61 identifier
  occurrences + 6 phrases): the fixture constants block (231–240), the two test-helper doc comments (242, 253), the helper name `build_acceptance` (255 and its 10 call sites), two inline comments (379, 413), one test name (272), and every use in the tests below (371–827). 126 lines change (63 removed, 63 added). |
| `src/gguf/builder.zig` | 3 occurrences, all phrases, over 3 lines: the comment at 269, the doc comment at 290, the test name at 302. 6 lines change (3 removed, 3 added). |

Nothing else. `build.zig`, `build.zig.zon`, `tests/`, `fitness/`, `docs/`, `src/model/config.zig`,
`src/main.zig` and the other `src/gguf/*.zig` files are untouched — the tree-wide grep in §7 shows
they hold no offender.

## 4. Design

No new function, type, constant or limit. No assert added, removed or changed in meaning: the
analyzer's density is 209 asserts over 86 functions of 5+ lines = 2.4302325581395348, and it must
stay exactly that (measured before and after the edit in the scratch copy — §8).

**Renames (identifier-only, `src/gguf/file.zig` unless noted).** Left column is today's name, right
column the only allowed replacement. Occurrence counts are measured (`grep -o | sort | uniq -c`),
61 identifier occurrences total:

| now | count | becomes |
|---|---|---|
| `acceptance_data_bytes` | 19 | `example_data_bytes` |
| `acceptance_file_bytes` | 13 | `example_file_bytes` |
| `build_acceptance` | 11 | `build_example_file` |
| `acceptance_data_start` | 8 | `example_data_start` |
| `acceptance_offset_field` | 3 | `example_offset_field` |
| `acceptance_infos_end` | 3 | `example_infos_end` |
| `acceptance_weight_offset_field` | 2 | `example_weight_offset_field` |
| `acceptance_weight_name` | 2 | `example_weight_name` |

None of the eight target names exists in `src/gguf/file.zig` today (its only `example_*` names are
`example_tokens`, `example_weight_dims`, `example_bias_dims`), so no declaration is shadowed; the
scratch-copy build and test run confirm it compiles. Values, byte offsets and units in the
declarations do not change one bit: `example_data_bytes = 288 + 68`, `example_infos_end = 273`,
`example_data_start = 288`, `example_file_bytes = 644`, `example_weight_name = 191`,
`example_weight_offset_field = 225`, `example_offset_field = 265`.

**Comment/test-name rewrites — the exact final text** (9 phrase occurrences: 6 in `file.zig`, 3 in
`builder.zig`). Every other character of every comment stays as it is, including the em dash and the
`Units: bytes.` sentences:

- `src/gguf/file.zig:231` — `// The layout of the file every test below builds, mirroring the example file of`
- `src/gguf/file.zig:242` — `/// Test helper: the example file's data section, byte `i` holding `i + 1` truncated to `u8`,`
- `src/gguf/file.zig:253` — `/// Test helper: the example file into `buffer` — three entries, two tensor infos, padding to`
- `src/gguf/file.zig:272` — `test "the example file parses into arrays of exactly the header's counts" {`
- `src/gguf/file.zig:379` — `        return error.TestUnexpectedResult; // the example file has this key`
- `src/gguf/file.zig:413` — `        return error.TestUnexpectedResult; // the example file has this tensor`
- `src/gguf/builder.zig:269` — `const example_tensor_count: u64 = 2; // the example file's header counts`
- `src/gguf/builder.zig:290` — `/// The example file into `buffer`. Every call that does not fit returns error.BufferFull, so`
- `src/gguf/builder.zig:302` — `test "the example file round-trips through the header, metadata and tensor info parsers" {`

Note 231 and 242 begin with a capital or a word that keeps `The`/`the` as written; the sed in §6
covers both cases (`the acceptance file` lowercase, then `The acceptance file` capitalized in
`builder.zig:290`). A rewrite that names the fixture by its shape is what the backlog asks for;
`build_example_file`'s doc comment already states that shape ("three entries, two tensor infos,
padding to `alignment_default`, then `data`"), so no comment has to grow.

**No comment may be added to explain the rename** — "renamed from `acceptance_*`", "was called the
acceptance file", "the old name" are all history and re-add an offender (they do not trip the metric's
phrase list, but the acceptance's second bullet is the evaluator's judgment and they fail it).

## 5. Template

The comment style already in the target files, which the replacement text copies:
`src/gguf/builder.zig:277-278` ("24 header + 159 metadata (48 + 36 + 75) + 90 tensor infos (50 + 40)
… Units: bytes.") and `src/gguf/header.zig:97` ("Test helper: the header bytes for these field
values, little-endian"): helper, then what it builds, then the numbers. No new code shape appears, so
no sketch is needed.

## 6. Steps

1. `fitness/run.sh . $TMPDIR/fit` on the unedited tree; record the baseline. This session measured,
   on this tree: `loc 6406`, `tests 131`, `functions 103`, `assert_density 2.4302325581395348`,
   `history_refs 7`, `line_length_max 98`, `fn_lines_max 40`, `vacuous_asserts 0`, `usize_count 0`,
   `allocation_sites 2`, `todo_count 0`, `test_ok 1`, `fmt_ok 1`, `inspect_real_ok 1`.
2. `grep -rni acceptance src/ | wc -l` → `66` lines (measured: 63 in `file.zig`, 3 in
   `builder.zig`); 70 occurrences in total (67 and 3).
3. Rename the identifiers in the two files (verified to leave valid, formatted source):
   ```sh
   sed -i -E 's/\bacceptance_(data_bytes|infos_end|data_start|file_bytes|weight_name|weight_offset_field|offset_field)\b/example_\1/g; s/\bbuild_acceptance\b/build_example_file/g' src/gguf/file.zig src/gguf/builder.zig
   ```
4. Rewrite the nine phrases to the exact §4 text — `s/the acceptance file/the example file/g` then
   `s/The acceptance file/The example file/g` covers all nine (the second form occurs at
   `src/gguf/builder.zig:290`).
5. `grep -rni acceptance src/` **prints nothing** (measured: 0 lines). `grep -rnE '//.*\b(the
   acceptance|this task|mutant|the (planner|evaluator|reviewer)|T-[0-9]{3})' src/` prints nothing.
6. `zig fmt src build.zig` (measured: it changes nothing after steps 3–4, `fmt_ok 1`).
7. `zig build test --prefix "$TMPDIR/zig-out"` in the read-only sandbox, then
   `fitness/run.sh . $TMPDIR/fit2`; compare every metric with step 1. Expected table in §8.
8. `diff` the two files against the task's base revision: 132 changed lines total
   (126 in `src/gguf/file.zig`, 6 in `src/gguf/builder.zig`). Any changed line that changes
   behaviour or deletes an `assert`/`test` is a mistake.

## 7. Tests

No test is added and none is removed: `tests` stays **131** (measured before and after in the
scratch copy; the two renamed test names are still `test` declarations, only their strings change).
Every renamed test keeps its assertions byte-identical apart from the constant name.

- `src/gguf/file.zig:272` renamed to "the example file parses into arrays of exactly the header's
  counts"; it still asserts 3 entries, 2 tensor infos, `alignment_default`, `example_data_start ==
  file.data_start`, and that the key/name pointers are views at `base + 32`, `base + 80`, `base`.
- `src/gguf/builder.zig:302` renamed to "the example file round-trips through the header, metadata
  and tensor info parsers"; it still asserts `example_file_bytes == file.len` (644) and the parsed
  counts.
- Negative space is the fitness function, not a unit test: a comment reintroducing `the acceptance`,
  a task id, a mutant, or a factory role makes `history_refs` 1 and fails the `no_increase` gate at
  0, and the tree-wide grep of step 5 fails. Do not write a unit test that greps its own source.
- Do **not** run a mutation pass. The evaluator runs it on the diff. (Nothing here changes a
  condition or an arithmetic operator, so every mutant on the 132 changed lines is a rename of an
  operand the same tests already pin.)

## 8. Fitness risks

- `no-history-comments` (`history_refs`, gate, `no_increase` off the previous 7): the whole point;
  measured 7 → 0. It must not be tightened here — the manifest flip to `<= 0` is the retro's job
  after the merge, and flipping it in this task edits the measuring instrument.
- `tests-never-shrink` (gate): renaming the two test-name strings must keep both `test` blocks.
  Measured 131 → 131.
- `assertion-density` (gate, fixed at 2.0): renaming only; 209 asserts over 86 functions of 5+
  lines, 2.4302325581395348 → unchanged. Adding a clarifying assert to "help" would be noise.
- `no-vacuous-asserts` (gate, hard zero since T-023): no assert is touched, so it stays 0. Do not
  "improve" an assert while in the file.
- `line-length` (gate, fixed 100): the tree's maximum is 98. `acceptance_` → `example_` makes every
  changed line *shorter* by 5 bytes per occurrence, and `the acceptance file` → `the example file`
  is shorter by 3 (19 characters → 16). Measured 98 → 98, and
  `awk 'length>98'` over both edited files prints nothing.
- `format`: renames do not change Zig's alignment rules, and the scratch copy passes `zig fmt
  --check`; still run step 6 so any reflow is done by the formatter, not by hand.
- `build`/`tests`/`parse-errors`: a missed occurrence is a compile error, not a silent pass — the
  seven constants are used in array lengths (`[example_file_bytes]u8`), so a partial rename cannot
  compile. Measured `build_ok 1`, `test_ok 1`, `parse_errors 0`.
- `real-model-inspect` (advisory, runs `app inspect` on the real 83.6 GB model): test-only edits
  cannot move it; measured 1 → 1.
- `size` (advisory): line counts unchanged, so `loc` is identical.
- Mutation score (advisory, computed on the lines this task changed): all changed lines are
  identifier/comment renames, so the planted mutants are operand renames the existing tests kill.

Measured on an edited scratch copy (`$TMPDIR/T026`, copied from this tree with `git ls-files`,
edited by steps 3–4, `fitness/run.sh` run twice — baseline and edited), **not a prediction**:

```fitness-prediction
{"loc": 6406, "tests": 131, "functions": 103, "assert_density": 2.4302325581395348,
 "history_refs": 0, "line_length_max": 98, "fn_lines_max": 40, "vacuous_asserts": 0,
 "usize_count": 0, "allocation_sites": 2, "todo_count": 0, "recursive_fns": 0,
 "unbounded_loops": 0, "swallowed_errors": 0, "dependencies": 0, "parse_errors": 0,
 "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "inspect_real_ok": 1}
```

## 9. Out of scope

- Any behaviour change, any new or deleted test, any added or deleted `assert`, any change to a byte
  value, offset, comment *number*, or the fixture's layout.
- `fitness/**` — including flipping `no-history-comments` to `<= 0` (the retro does that after this
  merges) and including the analyzer's own phrase list at `fitness/analyzer/src/main.zig:688`, which
  is the only other place in the repo the word `acceptance` appears.
- `docs/**`, `BACKLOG.md`, `factory/**`, `build.zig`, `build.zig.zon`.
- `src/model/config.zig` (`qwen4exp.ssm.conv_kernel`, `ssm_conv_kernel`: GGUF keys and model
  constants, not history), `src/gguf/tensor_type.zig`'s `llama.cpp` citation (AGENTS.md requires
  ported code to cite its source), and every `docs/ROADMAP.md` / `docs/GGUF.md` reference.
- Creating `src/optimize/`, `Kernel`, `docs/design/`, a module-layout test, or anything else from the
  "unit of compiled work" text: the human's answer says it belongs to no task here.
- Renaming `example_data`, `build_example`, `example_tensor_count`, `example_tokens`,
  `example_weight_dims`, `example_bias_dims`, `example_alignment`, `example_bias_offset`,
  `many_*`, or any product (`pub`) declaration: they are already named for what they are.
