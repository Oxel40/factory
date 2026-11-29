## T-116: Comments in the remaining golden op tests, part 1: fewer, and cite functions, not lines
status: in-progress

A third of the product's Zig lines are comments, and about 350 of them cite reference code by
line number (`ops.cpp:3960`). Those comments are where most REVISE verdicts now come from: each is
a claim someone must verify, and line numbers go stale. `docs/TIGER_STYLE.md` now says to comment
the non-obvious line, not every line, and to cite ported code by file and function, never by line.
This task brings the router, hyper-connection, SwiGLU and RMSNorm golden tests to that standard. Later work in this area copies its style.

Files:
- `tests/golden/router_test.zig`
- `tests/golden/hc_mix_test.zig`
- `tests/golden/swiglu_test.zig`
- `tests/golden/rms_norm_test.zig`

In each file:
- Replace every `path:N` and `path:N-M` citation with the reference file and function, written
  once, in the doc comment of the function that ports it: `Ported from ggml-cpu/ops.cpp,
  ggml_compute_forward_rms_norm_f32.` `grep -rn` each name in `/home/erik/Documents/gits/Strata`
  before writing it.
- Delete comments that narrate what the code plainly does, restate the reference line by line, or
  restate the line they sit on. Keep a doc comment on each public declaration (what it is for, its
  units, its source) and a line comment where the code cannot say *why*. Shorten what you keep.
- A comment the sweep finds false is deleted or corrected, not reworded. Fix every name
  `fitness/symbols.sh` lists in these files.
- Change no code: with comments stripped, every file is identical to the base.

### Acceptance
- No comment cites a line number: with string literals blanked,
  `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`
  prints 0 for every file listed. A `path:N` inside a string literal is test data (the README
  needles that pin a golden's source) and stays: this task changes no code.
- Comment-only lines (`grep -c '^[[:space:]]*//'`) across the listed files fall by at least half;
  the report gives the before and after count per file.
- No code changes: for each listed file, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is
  identical at the base and after the change. No file outside the list changes.
- Every gate passes; `comment_ratio` and `line_citations` fall.


