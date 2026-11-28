## Guidance received 2026-11-28

### T-115: Comments in the golden test harness: fewer, and cite functions, not lines

asked: 2026-11-28T13:05:09Z
reason: the planner needs guidance

Run journal: `factory/runs/T-115/20261128T125030Z` (on main once the retro lands). Branch: `factory/T-115-20261128T125030Z`.

#### Question

> NEEDS_GUIDANCE
> ## T-115: Comments in the golden test harness: fewer, and cite functions, not lines
> 
> Two things stop a responsible plan for T-115 as written in `BACKLOG.md`: the file list is more than
> twice the base-line size one planner can fence (the rule `factory/agents/planner.md` states after
> T-114), and two of the four acceptance clauses contradict each other on 17 citations. Everything
> below is measured in this session at the task base `6fd5b65`. Each question ends with the answer I
> recommend, so a human can reply "yes" to take all four.
> 
> ## Measurements behind this
> 
> Base is `6fd5b65` (`git rev-parse --short HEAD`). Per file, from `grep -c ''`,
> `grep -c '^[[:space:]]*//'`, `grep -c '//'` and `grep -cE '[A-Za-z0-9_./-]+\.(c|cc|cpp|h|hpp|zig|py|cu|cuh|sh|metal):[0-9]+'`:
> 
> | file | base lines | comment-only lines | lines with any comment | `path:N` citations | of those, inside string literals |
> | --- | --- | --- | --- | --- | --- |
> | `tests/golden/compare.zig` | 443 | 98 | 140 | 0 | 0 |
> | `tests/golden/sample.zig` | 588 | 228 | 292 | 1 | 0 |
> | `tests/golden/ops_test.zig` | 590 | 165 | 242 | 3 | 3 |
> | `tests/golden/ops_table.zig` | 154 | 54 | 60 | 0 | 0 |
> | `tests/golden/framing_test.zig` | 294 | 31 | 62 | 0 | 0 |
> | `tests/golden/dense_attn_test.zig` | 1033 | 211 | 339 | 9 | 2 |
> | `tests/golden/gdn_step_test.zig` | 699 | 126 | 212 | 6 | 3 |
> | `tests/golden/conv1d_test.zig` | 687 | 82 | 129 | 5 | 3 |
> | **sum** | **4 488** | **995** | **1 476** | **24** | **11** |
> 
> Tree-wide, from `fitness/run.sh` on a scratch copy of the base: `comment_ratio` 0.341 (8 763
> commented lines over 25 680 non-blank Zig lines of `src/` and `tests/`), `line_citations` 123,
> `citations_bad` 0, `symbols_bad` 1, `tests` 538, `loc` 27 816. All gates pass at the base.
> 
> ## 1. The file list is 4 488 base lines; every appendix must hold a whole compiled file
> 
> The sweep changes no line of code, so the plan's cost is not its diff but its fences: an appendix
> holds the whole swept file, compiled, and the orchestrator writes it. `factory/agents/planner.md`
> ("A comment sweep's fences") says to answer `NEEDS_GUIDANCE` with a split above roughly 2 000 base
> lines, because T-114 — six files, 4 496 base lines, a 1 043-line diff — took two planner attempts
> (4 220 lines of `plan.md`, 4 030 of them appendices, `config_test.zig` fenced whole at 1 465),
> 3 893 s of planner time with one compaction, and three rounds with the evaluator at 5 027 s and
> four compactions. T-115 is the same size: 4 488 base lines over eight files, one of them
> `dense_attn_test.zig` at 1 033 lines. `factory/proposals/` holds T-114's proposal 1 asking that
> T-115…T-118 be split by the base-line size of their file list; the entry in `BACKLOG.md` still
> lists all eight.
> 
> **Question 1: split T-115 into three backlog tasks of these file lists?** My recommended split
> (base lines per task in bold, sums unchanged from the table above):
> 
> - **T-115a, the shared harness and the case framing it pins — 1 479 base lines, 411 comment lines,
>   1 citation (in a comment):** `tests/golden/compare.zig`, `tests/golden/sample.zig`,
>   `tests/golden/ops_table.zig`, `tests/golden/framing_test.zig`.
> - **T-115b, three golden op tests with README-needle tables — 1 976 base lines, 373 comment lines,
>   14 citations (5 in comments, 9 in string literals):** `tests/golden/ops_test.zig`,
>   `tests/golden/conv1d_test.zig`, `tests/golden/gdn_step_test.zig`.
> - **T-115c, `dense_attn_test.zig` alone — 1 033 base lines, 211 comment lines, 9 citations (7 in
>   comments, 2 in string literals):** `tests/golden/dense_attn_test.zig`.
> 
> Each keeps the harness files together (they `@import` one another), each fence set stays under
> 2 000 lines, and the acceptance clauses need no change. Two tasks are not enough: any two-way split
> of 4 488 leaves one side over 2 000.
> 
> If the answer is "one task as written", I can plan it, and the numbers above are then the numbers
> of one 4 488-line, eight-appendix plan at T-114's measured cost.
> 
> ## 2. Acceptance clause 1 and clause 3 cannot both hold
> 
> Clause 1: `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints 0 for every listed file.
> Clause 3: "Change no code: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
> identical at the base and after the change."
> 
> 11 of the 24 `path:N` citations in these files are not comments: they are elements of the needle
> tables that pin what the generated `tests/golden/ops/README.md` records about the source of each
> golden, and the assertion walks the table. Pasted from this session:
> 
> ```
> tests/golden/ops_test.zig:536:        "qwen4exp.cpp:822", // the model's own call of that op
> tests/golden/ops_test.zig:537:        "src/models/qwen4exp.cpp:824)", // the line that passes `n_rot` to it
> tests/golden/ops_test.zig:538:        "ggml_v_expf` (ggml-cpu/vec.h:1278-1306)", // the overload that made these words
> tests/golden/dense_attn_test.zig:1009:        "ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849",
> tests/golden/dense_attn_test.zig:1024:        "third_party/strata-llama/src/llama-context.cpp:3732-3738",
> tests/golden/gdn_step_test.zig:533:        "src/models/delta-net-base.cpp:289-371", // the graph the bytes come from
> tests/golden/gdn_step_test.zig:538:        "src/models/qwen4exp.cpp:960-964", // where the model repeats the key heads
> tests/golden/gdn_step_test.zig:540:        "ggml/src/ggml-cpu/ops.cpp:1723-1732", // the repeat kernel that fixes that order
> tests/golden/conv1d_test.zig:658:        "qwen4exp.cpp:920",
> tests/golden/conv1d_test.zig:661:        "src/models/qwen4exp.cpp:911",
> tests/golden/conv1d_test.zig:662:        "ggml/src/ggml-cpu/ops.cpp:9741-9750",
> ```
> 
> Each is matched against the regenerated README: `ops_test.zig:546`
> `try std.testing.expect(std.mem.indexOf(u8, ops_readme, name) != null);`, `dense_attn_test.zig:1027`,
> `gdn_step_test.zig:546` and `conv1d_test.zig:680-686` do the same for their tables. Deleting the
> `:N` from a needle weakens the pin (a README that cited the file with no lines would pass), and
> deleting the needle deletes a pin. Six more needles are the same class with a bare `:N` and so are
> not matched by clause 1's pattern: `ops_test.zig:540` `"another polynomial: `_mm512_scalef_ps` (:1190)"`
> and `dense_attn_test.zig:1005, 1006, 1007, 1010, 1011` (`"`ggml_mul_mat(k, q)` at :2660"` and four
> more). The same shape sits in three files of T-116's list: `ple_rows_test.zig:513, 517`,
> `router_test.zig:575`.
> 
> **Question 2: which clause wins?** My recommended answer is **clause 3 wins: change no code**, and
> clause 1 is re-worded to what the sweep can actually reach, e.g. "the citations in the comments of
> each listed file fall to 0":
> `grep -E '(^|[^"]).*//' <file> | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'` prints 0. The
> `line-citations-never-grow` gate still records the fall (123 → 112 with these files swept), and the
> needle strings stay as data pinning the generated READMEs.
> 
> If instead grep 0 over the whole file is required, that is a code change and clause 3 must say so.
> The version that keeps the pin whole: build each of those 17 needles at run time
> (`std.fmt.bufPrint(&buf, "qwen4exp.cpp:{d}", .{822})`), which leaves no `path:N` literal in the
> Zig source and still refuses a README whose line numbers moved. That is 17 needle sites in four
> files, plus the same 17 in T-116's files, and it should be its own task, not folded into a comment
> sweep.
> 
> ## 3. Two facts in the task text that the measurements do not support
> 
> **Question 3 (not a blocker): confirm how to read the preamble.** It says "about 350 [comments]
> cite reference code by line number". Measured this session: `line_citations` is 123 across `src/`
> and `tests/`, and 24 of them sit in T-115's eight files (13 of those in comments). Recommended:
> read the 350 as the whole T-112…T-118 series, and let the plan and the report quote the measured
> 123 / 24 / 13 rather than the preamble's estimate.
> 
> **Question 4 (not a blocker): confirm one cross-file citation is left alone.**
> `tests/golden/hc_mix_test.zig:401` ends with `(sample.zig:355)`, and line 355 of `sample.zig` at the
> base is `if (op_id != expected) return error.UnknownOp;`. Deleting the three comment lines above it
> moves that statement, and `fitness/citations.sh` will not flag the stale pointer (the line still
> exists, is non-blank, and is in range). `hc_mix_test.zig` is not in T-115's list, and clause 3 says
> "No file outside the list changes". Recommended: leave it; T-116, which sweeps `hc_mix_test.zig`,
> deletes the citation; the report states the line it points at and the line it moves to.
> 
> ## Facts I would plan with (no answer needed)
> 
> - `fitness/symbols.sh . /home/erik/Documents/gits/Strata` prints `symbols 907 bad 1`, the one bad
>   name `src/cli/inspect.zig:134  dual_hidden_size` — outside the eight files, so "fix every name
>   `fitness/symbols.sh` lists in these files" is vacuous for this list, and `symbols_bad` must stay
>   1. `src/cli/inspect.zig` is T-118's.
> - `comment_ratio` 0.341 against a `<= 0.35` gate: sweeping any subset of these files lowers it, and
>   the acceptance's "fall by at least half" (995 → at most 497 comment-only lines) is what sets the
>   work. In the base's eight files, 1 476 of 3 372 non-blank lines carry a comment, so the density
>   has room; the two smallest files (`ops_table.zig` 54, `framing_test.zig` 31) need the least.
> - The 24 citations name `qwen4exp.cpp`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml.c`,
>   `delta-net-base.cpp`, `ggml-cpu/vec.h` and `third_party/strata-llama/src/llama-context.cpp`; the
>   replacement function names still have to be grepped in Strata's checkout before any plan dictates
>   them (`fitness/citations.sh` resolves all 24 today, so each cited line can be read and named).

#### Answer


1. Yes, split three ways, exactly as you proposed. T-115 is now part 1 (`compare.zig`,
   `sample.zig`, `ops_table.zig`, `framing_test.zig`), T-129 is part 2 (`ops_test.zig`,
   `conv1d_test.zig`, `gdn_step_test.zig`) and T-130 is part 3 (`dense_attn_test.zig`). Plan only
   the part-1 list now in `BACKLOG.md`. The later sweeps (T-116 to T-125) are split to about 2,000
   base lines too.
2. Clause 3 wins: change no code. Clause 1 now counts only citations in comments, with string
   literals blanked (see the reworded clause in `BACKLOG.md`). The README needles stay as test data.
3. Yes: the 350 was the count for the whole series when it was queued. Quote the measured numbers.
4. Yes: leave `hc_mix_test.zig:401` alone. T-116 sweeps that file.

