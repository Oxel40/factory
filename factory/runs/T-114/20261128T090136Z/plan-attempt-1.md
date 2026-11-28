PLAN
## T-114: Comments in `src/model/`: fewer, and cite functions, not lines

## 1. Goal

Bring the six files of `src/model/` to the style `docs/TIGER_STYLE.md` states: every `path:N`
citation replaced by the reference file and function in one doc comment, comments that narrate the
code deleted, the rest shortened. Comment-only lines fall from 979 to at most 489 across the six
files, their 33 `path.ext:N` citations fall to 0, and no line of code changes.

## 2. Assumptions

- The reference checkout is `/home/erik/Documents/gits/Strata` at `c77572806`, and the files the
  citations name live under its `third_party/strata-llama/` (`src/models/qwen4exp.cpp`,
  `src/llama-hparams.h`, `src/llama-hparams.cpp`, `src/llama-model-loader.cpp`). A cited path
  matches a file whose path ends with it (`fitness/citations.sh`), so the swept comments keep the
  same path text without the line numbers.
- "Comment-only lines" is the task's grep, `grep -c '^[[:space:]]*//'`, per file and summed. The
  `comment_ratio` gate counts trailing comments too; both are reported.
- `src/model.zig` is listed and holds 5 comment lines and no citation; it is shortened in place
  rather than halved, because its five lines are the area-root's one header and the sum is what
  the acceptance measures.
- The whole file of each listed file is pasted in an appendix (six appendices, 4 496 base lines),
  so the orchestrator writes them and the implementer verifies rather than retypes.

## 3. Files

Six files, all already in the tree, all listed by the task. Each appendix holds the swept file as
a whole, compiled and `zig fmt`-checked in the scratch copy, so the orchestrator writes it and the
implementer only verifies. `comments` is `grep -c '^[[:space:]]*//'` of the fenced file; the six
comment totals sum to the after count the acceptance reads.

| path | what changes | base comments | after comments | appendix |
| --- | --- | --- | --- | --- |
| `src/model/config.zig` | PLE/hyperparameter reader: 25 citations become function names in the doc comments that already port them; per-line narration of `load_arch_hparams` deleted | 230 | 106 | Appendix A |
| `src/model/config_test.zig` | the reader's tests: one `src/gguf/fuzz.zig:N` citation becomes a name; fixture and guard narration deleted | 268 | 129 | Appendix B |
| `src/model/testing.zig` | the fixture: 2 citations become `load_arch_hparams`; per-entry narration of the byte map deleted | 172 | 81 | Appendix C |
| `src/model/weights.zig` | the binder: 2 citations become `load_arch_tensors` and `build_hc_mix`; shape-check narration deleted | 137 | 66 | Appendix D |
| `src/model/weights_test.zig` | the binder's tests: one `src/ops/ple_rows.zig:N` citation becomes `head_count_max`; fixture narration deleted | 167 | 82 | Appendix E |
| `src/model.zig` | the area root's `//!` header shortened | 5 | 3 | Appendix F |

No other file changes. `src/gguf/model_files.zig:1175` cites `src/gguf/testing.zig:34`, a file this
task does not touch, so it stays.

## 4. Design

No declaration, signature, constant, literal or assert changes: the acceptance is that
`sed -E 's#[[:space:]]*//.*##' <file> | grep .` is identical at the base and after for all six
files, so every edit is a comment line. Nothing is added to §4's "types and signatures" because the
sweep invents no function; the fitness of the result is measured by §7's greps.

**Citation map.** Every `path.ext:N[-M]` in the six files names a file under
`/home/erik/Documents/gits/Strata/third_party/strata-llama/`. `grep -n` of each cited line in that
checkout gives the function that holds it; the name is written once, in the doc comment of the
function that ports it, and every other citation of the same function is deleted with the sentence
that carried it. Each row below is pasted from `awk`/`grep -n` on that checkout in this session.

| cited line(s) | what is there | name to write |
| --- | --- | --- |
| `src/llama-hparams.h:164` | `std::array<int, 4> rope_sections;` | `rope_sections` in `llama-hparams.h` |
| `src/models/qwen4exp.cpp:31,69-70,71,73-77,78-83,79-81,85-91,92-93,95,97,100,104-106,108,115-124,118,119,127-134,128` | the whole hyperparameter and PLE read | `llama_model_qwen4exp::load_arch_hparams` |
| `src/models/qwen4exp.cpp:175` | `ple_rows = std::max(ple_rows, offset + size)` | `llama_model_qwen4exp::load_arch_tensors` |
| `src/models/qwen4exp.cpp:275` | `const int64_t hc_dim = hc * n_embd;` | `llama_model_qwen4exp::graph::build_hc_mix` |
| `src/llama-hparams.cpp:277-283` | `bool llama_hparams::is_ple(uint32_t il) const` | `llama_hparams::is_ple` |
| `src/llama-model-loader.cpp:375-381` | the array element-type and length checks | `llama_model_loader::get_arr` |
| `src/gguf/fuzz.zig:1512`, `src/ops/ple_rows.zig:27` | the project's own two | the declaration by name, `parse_array` and `head_count_max` |

Names are written in backticks only when the identifier stands alone (`` `load_arch_hparams` ``),
because `fitness/symbols.sh` checks every backticked name with an underscore against this project
and Strata's checkout; a name written with `::` is not checked, so each one above was grepped in
the checkout by hand.

**What a comment must earn its place with.** Kept comments are of exactly three kinds:

1. the file's `//!` header: what the file is for, and the port's source file and function once;
2. a doc comment on each public declaration: what it is for, its units, the bound it carries;
3. a `//` line where the code cannot say why: an order that is not the reference's order, a wider
   arithmetic type and the trap it avoids, a zero that means "absent", a guard the error type
   already names not at all.

Deleted: a comment that restates the line it sits on (`// the narrowing lost no bit` under
`assert(@as(u64, count) == widened)`), a second or third comment on one guard, a comment that walks
the reference line by line, `// Paired with the guard above` on an assert whose pairing the two
guards three lines up already show, and every `path:N` citation. A kept comment keeps the base's
sentence: shortening deletes whole clauses, never the hedge that makes the clause true (the
`of any case`, `while the operands are finite`, `can be assembled by hand` kind of qualifier),
because the hedge is the claim.

**No comment states a number this session did not measure.** Every number that survives names its
owner: a constant in the fence (`ple_ngram_size_max`, `rope_section_count`, `head_count_max`), a
fixture value written in the same fence, or a `docs/ROADMAP.md` / `docs/GGUF.md` section. A comment
never cites a line of a file the sweep rewrites.

**Invariants the sweep must not break** (each is §7's check): code identical with comments stripped;
no `pub fn ` or `pub const ` in any comment (`history_refs`); no `T-NNN` in a comment; no comment
line over 100 columns; the two `test {` blocks of `src/model.zig`'s imports unchanged; assert count
unchanged (684 in the tree, 406 functions).

## 5. Template

`src/ops/ple_rows.zig` (whole file, swept by T-113 and approved): its `//!` header is the model for
kind 1 — one paragraph, then `Ported from src/models/qwen4exp.cpp,
`llm_graph_input_ple::set_input`, which works the row indices out on the host "because ggml has no
int64 and no xor"`. Its `Parameters` struct fields and `token_rows` head are the model for kinds 2
and 3: one line per field naming the metadata key, and one why-comment for the guard order. The
implementer copies its density, about one comment line per six code lines.

## 6. Steps

1. `git rev-parse --short HEAD` at the task base is `03291d5`; every "before" command below names
   it, because after the orchestrator applies the appendices `HEAD` is the changed tree.
2. The orchestrator writes Appendices A-F. `git status --short` then lists exactly the six files.
3. Per file, check no code changed:
   `diff <(git show 03291d5:src/model/config.zig | sed -E 's#[[:space:]]*//.*##' | grep .) \`
   `<(<src/model/config.zig sed -E 's#[[:space:]]*//.*##' | grep .)` prints nothing. Same for the
   other five. Any output is a code change: revert that file, do not fix the comment.
4. Per file: `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints `0`.
5. Per file: `grep -c '^[[:space:]]*//' <file>` is at most the §3 after count; the six sum to at
   most 489 (the base sums to 979).
6. Per file: `awk 'length > 100 {print FILENAME":"FNR}' <file>` prints nothing, and
   `zig fmt --check src/model/ src/model.zig` is silent.
7. `timeout 700 zig build test` with `ZIG_LOCAL_CACHE_DIR="$TMPDIR/zc-debug"` exits 0.
8. `fitness/citations.sh . /home/erik/Documents/gits/Strata` prints no line for these six files and
   its stderr counts `bad 0`; `fitness/symbols.sh` likewise keeps `bad 2` (the two bad names are
   outside these files).
9. One mutation pass, as the prompt shows it, over the six files against `03291d5`:
   `FITNESS_MUTATION_BASE=03291d5 timeout 880 fitness/run.sh . "$TMPDIR/round"`. A comment-only
   diff plants few or no mutants; if `mutants_planted` is 0, say so in the report, and never edit
   code to make the denominator move.
10. Report: the per-file before/after comment counts from step 5, the citation greps from step 4,
    the six comment-strip diffs from step 3, and any Deviation.

## 7. Tests

No Zig test is added, changed or deleted: the diff is comments, so `tests` stays 538,
`fuzz_tests` stays 6, and every existing test still runs and passes (step 6 of §6). The checks the
implementer runs are the acceptance, one per claim, all commands pasted in §6:

1. **no code changed** (step 3, six times): the comment-strip of each file equals its `03291d5`
   text. It catches the sweep's one real risk, an edit that reaches a line of code, and it catches
   it for every file, not only the ones the implementer looked at.
2. **no line citations** (step 4, six times): `0` for each file, against 25/1/2/2/1/0 at the base.
   Negative space: the two citations pointing at this project's own files
   (`src/gguf/fuzz.zig:1512`, `src/ops/ple_rows.zig:27`) are inside the pattern, so they must go.
3. **comment volume falls by half** (step 5): the six after counts sum to at most 489 of the base's
   979. Per-file caps are the §3 table's, taken from `grep -c '^[[:space:]]*//'` of each fence.
4. **formatting and length** (step 6): nothing over 100 columns, `zig fmt` clean.
5. **the tree still builds and every test passes** (step 7): exit code 0, and the run prints
   `N/N steps succeeded`.
6. **citations and symbols** (step 8): `citations_bad` 0, `symbols_bad` 2, so every name the swept
   comments write exists.
7. **gates** (step 9's run): `history_refs` 0, `vacuous_asserts` 0, `assert_density` at the base's
   value, `comment_ratio` and `line_citations` down, every other row unchanged.

## 8. Fitness risks

| id (op, gate) | base measurement | risk and how the plan avoids it |
| --- | --- | --- |
| `comment-ratio` (`<= 0.36`, gate) | 0.354 | the whole point: it falls. |
| `line-citations-never-grow` (`no_increase`, gate) | 155 | falls by the 33 citations of these files; no new `path:N` text is written. |
| `no-history-comments` (`<= 0`, gate) | 0 | a rewritten comment must not quote a declaration (`pub fn `, `pub const `), say "this task", or name a `T-NNN`. |
| `symbols-never-grow` (`no_increase`, gate) | 2 | every name written in backticks is grepped in the checkout first; §4's map is that grep. |
| `citations-never-grow` (`<= 0`, gate) | 0 | removing citations cannot add one; the six files hold none after. |
| `tests-never-shrink`, `fuzz-tests-never-shrink` (gate) | 538, 6 | no test body is touched. |
| `assertion-density` (`>= 2`, gate) | 2.0924 | asserts are code: unchanged. |
| `function-length` (`<= 70`, gate) | 66 | deleting comment lines inside a body can only shorten a function. |
| `line-length` (`<= 100`, gate) | 100 | kept and rewritten comments are wrapped to 100 columns in the fence; §6 step 6 re-checks. |
| `format` (gate) | ok | the fences are `zig fmt` output. |
| `build`, `tests` (gates) | ok | step 7. |
| `mutation-runs`, `no-surviving-mutants` (gates) | vacuous for a comment diff | a comments-only diff plants little or nothing; the run must still finish. Never edit code to plant. Appending to `tests/equivalent_mutants.jsonl` is allowed. |
| `size` (`track`) | 28351 | falls by the deleted comment lines. |

```fitness-prediction
{"comment_ratio": 0.343, "line_citations": 122, "citations_bad": 0, "symbols_bad": 2, "history_refs": 0, "loc": 27883, "assert_density": 2.0924, "tests": 538, "fn_lines_max": 62, "line_length_max": 100, "usize_count": 0, "vacuous_asserts": 0}
```

## 9. Out of scope

- No change to any line of code in the six files: no renamed declaration, no added or deleted
  `assert`, no reindented statement, no `zig fmt` reflow of code, no moved declaration. If a
  comment-strip diff is non-empty, that file is wrong.
- No file outside the six. In particular `src/gguf/model_files.zig:1175` (cites
  `src/gguf/testing.zig:34`) is left alone: `src/gguf/testing.zig` is not in this list, so that
  citation stays valid and is the next sweep's to fix.
- No other area's comments: `src/ops/`, `src/gguf/`, `src/quant/`, `src/cli/`, `src/main.zig`,
  `tests/`, `bench/`, `fitness/`, `docs/`, `BACKLOG.md`, `factory/` are not for this task.
- No new tests and no deleted tests; the test files change in their comments only.
- No whole-tree mutation pass beyond the one §6 step 9 names.
- No new comment that states a number, a count, an order or a reach claim the fence does not show;
  when in doubt, delete the comment.
