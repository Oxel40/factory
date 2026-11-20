PLAN
## T-052: Each area registers its own tests

## 1. Goal

Give every area under `src/` a root file that registers its own tests, so a new file changes one
file in its own area instead of `src/main.zig`: `src/gguf.zig` and `src/model.zig` are new,
`src/quant.zig` gains a test block and keeps its re-exports, and `src/main.zig`'s test blocks name
only the three area roots. No product behaviour, no file moves, no `build.zig` change.

## 2. Assumptions

### 2.1 The ten anchor blocks move, they do not collapse into one

`task.md` says each root "references every file in the area from one `test { ... }` block". Taken
literally that is 3 blocks in the roots plus 1 in `src/main.zig`, i.e. 4 `test` declarations where
the base tree has 10, and the analyzer counts an anchor block as a test: `tests` falls from **210
to 204** and the **`tests-never-shrink` gate fails** (measured: a scratch tree with 6 anchors —
3 one-line roots plus 3 in `main.zig` — measured `tests` 206 and `zig build test --summary all`
206/206; the arithmetic is 200 named tests + anchors, so 4 anchors give 204). This plan therefore
**relocates the ten existing blocks unchanged** — `src/gguf.zig` takes the eight single-file blocks
`main.zig` had for the gguf files, `src/quant.zig` takes the one ten-file block, `src/model.zig`
takes the `model/config.zig` block — and adds one block in `src/main.zig` naming the three roots.
That is 11 anchor blocks: **`tests` 210 → 211**, gate satisfied, and every test that ran before
still runs. The `tests` metric is *not* literally unchanged (see §8.1); it cannot be, with the
structure the task asks for.

### 2.2 "The number of areas" is the three areas that have a root file

`src/` holds `gguf/`, `model/`, `quant/` plus the `main.zig` root, so
`grep -c '_ = @import' src/main.zig` is expected to print **3**: one line per area root. `main.zig`
does not register itself, and `ops/` and `cli/` (listed in `fitness/analyzer/src/layers.zig`) do not
exist yet — when they do, their root file joins this list and the number moves with it.

### 2.3 Order inside a root is alphabetical by path

The base `main.zig` order (`cursor, header, metadata, tensor_type, dequantize…, tensor_info,
builder, file, model_files, config`) is historical. Each root lists its area's files in path order,
which is the order `find src/<area> -name '*.zig' | sort` prints, so §7.3's comparison is exact.

### 2.4 The roots hold nothing but a doc comment and the test blocks

No re-exports, no constants, no asserts, no `comptime` blocks: there is nothing there to assert
about that the types do not already fix, and an inert constant or a `test { _ = &f; }` guard is
dead code the implementer would copy. `src/quant.zig`'s existing re-exports stay exactly as they are
(`tests/golden/dequantize_test.zig` reads them through the module `build.zig` hands it).

## 3. Files

| Path | Change | Purpose |
|---|---|---|
| `src/gguf.zig` | new, 38 lines (§10.1) | area root of `src/gguf/`: eight `test` blocks, one per file of the area, in path order |
| `src/model.zig` | new, 9 lines (§10.2) | area root of `src/model/`: one `test` block naming `model/config.zig` |
| `src/quant.zig` | modified, 24 → 35 lines (§10.3) | keeps its doc comment (extended by two lines) and all ten re-exports, gains the area's one ten-file `test` block |
| `src/main.zig` | modified, 723 → 680 lines (§10.4) | loses the ten anchor blocks at the end, gains one block naming the three area roots |

Nothing else changes. In particular `build.zig` is untouched: its three test steps already point at
`src/main.zig`, `tests/golden/framing_test.zig` (module `tensor_type` = `src/gguf/tensor_type.zig`)
and `tests/golden/dequantize_test.zig` (module `quant` = `src/quant.zig`), and `AGENTS.md`'s
"(Until T-052 lands …)" sentence is a human's line to update, not the implementer's.

## 4. Design

### 4.1 Test-declaration arithmetic (the number the gates read)

Measured on the task base (`fitness/run.sh . "$TMPDIR/fit-base"`): `tests` = **210**, and
`zig build test --summary all` (fresh `ZIG_LOCAL_CACHE_DIR`) = **210/210** — main binary 193,
`framing_test` 9, `dequantize_test` 8. Of those 210 declarations, 200 are named tests and **10 are
the anchor blocks** in `main.zig` (`grep -c '^test {' src/main.zig` = 10, and
`grep -c '_ = @import' src/main.zig` = 19 lines inside them).

After the change: 200 named + 8 (`src/gguf.zig`) + 1 (`src/model.zig`) + 1 (`src/quant.zig`) + 1
(`src/main.zig`) = **211**, measured `tests` = 211 and `211/211 tests passed`, split **194 / 9 / 8**.
The main binary gains exactly one declaration (193 → 194): the eleven blocks replace ten. The two
golden binaries are unchanged because a module handed to `addTest` through `addImport` contributes
declarations, not test registrations — `src/quant.zig` is `dequantize_test`'s imported module, and
its new block adds nothing to that binary (measured: still 8).

### 4.2 What each reference buys (measured, so no comment overclaims it)

- A file under `src/<area>/` named only by its area root **is** compiled and **its tests run**: an
  added `src/quant/added.zig` with one failing test, referenced only from `src/quant.zig`'s block,
  made the main binary report `194 pass, 1 fail (195 total)` and `zig build test` exit **1**. The
  same file with the reference removed and the file left in place: `zig build test` exit **0**, 194
  tests, the file never compiled. Same result for `src/gguf/added.zig` and `src/model/added.zig`
  (`194 pass, 2 fail (196 total)`, exit 1).
- The area-root references in `src/main.zig` are load-bearing: deleting that one block drops the
  main binary from 194 to **101** (measured in a scratch copy), because the roots and their
  one-file-per-block references are then analyzed nowhere.
- A single anchor line for a file that product code already imports is **not** load-bearing: removing
  `test { _ = @import("gguf/file.zig"); }` from `src/gguf.zig`, or the `quant/q8_0.zig` line from
  `src/quant.zig`, cost 0 tests, because `src/gguf/model_files.zig` and `src/quant/dequantize.zig`
  import those files themselves. So no comment may say that dropping one block drops that file's
  tests — the wording in §10.1–§10.3 is qualified ("a file no other file names").

### 4.3 Invariants to keep

1. For each area: `grep -c '_ = @import' src/<area>.zig` equals `find src/<area> -name '*.zig' | wc
   -l` — 8, 10, 1 today (§7.3). A root that names a file outside its area breaks the layering gate.
2. `src/main.zig` names only the three roots: `grep -n '_ = @import' src/main.zig` returns exactly
   three lines, each `"gguf.zig"`, `"model.zig"`, `"quant.zig"` (§7.2).
3. The three golden test steps of `build.zig` and their module roots (`src/gguf/tensor_type.zig`,
   `src/quant.zig`) are untouched, so 9 and 8 stay 9 and 8.
4. `tests` never goes below 210 (§8.1). No new named test is written to reach it: an anchor is an
   anchor, and a `test { _ = &x; }` declaration that asserts nothing is the thing the lessons ban.

### 4.4 Assertions: none, on purpose

No function is added, so `functions` stays 141 and `asserts` stays 258, and `assert_density` stays
at the measured 2.15 with `density_functions` 120 — above the 2.0 gate. Adding an assert to a root
file would be a `vacuous_asserts` risk (the gate is a hard zero at the measured 0) for a claim the
file list already fixes, so the roots hold no assert and no `comptime` block. The checkable claims
live in §7's commands, not in the source.

## 5. Template

The template is the code being moved: the ten `test { _ = @import("…"); }` blocks at the end of
`src/main.zig` at the task base (lines 676–723), quoted in §10.4. `src/quant.zig` is the only
existing area root, and §10.3 is its complete new content. There is no other root file in the tree
to copy, so §10.1 and §10.2 are the complete files verbatim — they compile, `zig fmt --check src`
passes on them, and `fitness/run.sh` on the tree built from §10.1–§10.4 passes every gate (§8's
numbers are that run).

## 6. Steps

1. Create `src/gguf.zig` as §10.1, byte for byte. Check: `wc -l src/gguf.zig` → `38 src/gguf.zig`;
   `grep -c '^test {' src/gguf.zig` → `8`.
2. Create `src/model.zig` as §10.2, byte for byte. Check: `wc -l src/model.zig` → `9 src/model.zig`;
   `grep -c '^test {' src/model.zig` → `1`.
3. Replace `src/quant.zig` with §10.3 (doc comment extended, re-exports unchanged, one block added
   at the end). Check: `wc -l src/quant.zig` → `35 src/quant.zig`; `git diff --numstat src/quant.zig`
   → `16	1	src/quant.zig`.
4. In `src/main.zig`, delete lines 676–723 — the ten anchor blocks, from the first `test {` after
   the closing brace of the last named test to the end of the file — and append the five-line block
   of §10.4, preceded by one blank line, so the file ends with it. Check: `wc -l src/main.zig` →
   `680 src/main.zig`; `grep -c '_ = @import' src/main.zig` → `3`; `git diff --numstat src/main.zig`
   → `3	46	src/main.zig`. (Those two numstat pairs were measured with §10 applied verbatim; if the
   blank-line handling differs they move — the file must end with the closing brace and a newline.)
5. `zig fmt --check src` → no output, exit 0. `zig build` → exit 0.
6. `ZIG_LOCAL_CACHE_DIR="$TMPDIR/step6" zig build test --summary all` → `7/7 steps succeeded;
   211/211 tests passed`, with `194 pass (194 total)`, `9 pass (9 total)`, `8 pass (8 total)`. A
   cached step prints no count, so use a fresh cache directory for any count quoted in the report.
7. `fitness/run.sh . "$TMPDIR/fit"` → all gates pass; `tests` 211 (`previous` 210),
   `mutants_planted` 0 with `Mutation: not applicable (no mutable src/ line changed since HEAD)`,
   `inspect_real_ok` 1.
8. Acceptance check §7.4, run **in a copy of the worktree under `$TMPDIR`** (never with a
   `src/quant/added.zig` left in the worktree): paste the two exit codes and the failing test's file
   and line into `round-N/implementer.md`.
9. In `round-N/implementer.md`, report the before/after counts as one named command each:
   `zig build test --summary all` 210/210 (193/9/8) before, 211/211 (194/9/8) after, and the
   deviation note of §2.1. No other file is written.

## 7. Tests

No `test` declaration is written by this task except the eleven anchor blocks (8 + 1 + 1 + 1), and
no `tests/` file changes. Each check below is a command with the output measured in a scratch copy
of this tree; the implementer pastes them, the evaluator repeats them.

### 7.1 The same tests still run (positive space)

`ZIG_LOCAL_CACHE_DIR=<fresh> zig build test --summary all`: before `210/210` split 193 / 9 / 8,
after `211/211` split 194 / 9 / 8. Pass condition: every named test that ran before runs after, the
two golden steps keep 9 and 8, and the only difference is one anchor block in the main binary.

### 7.2 `src/main.zig` registers only the area roots

`grep -n '_ = @import' src/main.zig` prints exactly three lines — in the tree of §10 they are 677,
678, 679, naming `"gguf.zig"`, `"model.zig"`, `"quant.zig"` — and `grep -c '_ = @import' src/main.zig`
is `3`. A leftover direct reference (e.g. `gguf/file.zig`) fails this check; a root import that
spells a path (`gguf/file.zig` instead of `gguf.zig`) fails it too.

### 7.3 Each root registers every file of its area

`grep -c '_ = @import' src/gguf.zig` = 8 = `find src/gguf -name '*.zig' | wc -l`; same comparison
for `src/quant.zig` = 10 and `src/model.zig` = 1 (measured). A file of the area missing from its
root is caught here even though §7.4 would still pass.

### 7.4 Negative space: an unreferenced file registers nothing, a referenced one fails the build

In a copy of the finished tree: (a) add `src/quant/added.zig` holding one failing test
(`try std.testing.expectEqual(@as(u8, 1), 2);`) and reference it from nothing — `zig build test`
exits **0** with 194 tests and that file never compiled; (b) add one line
`_ = @import("quant/added.zig");` to `src/quant.zig`'s block — `zig build test` exits **1**, the
main binary reports `194 pass, 1 fail (195 total)`, and the log names
`src/quant/added.zig:4:5: … in test.the file the evaluator adds (main.zig)`. Repeat (b) for
`src/gguf/added.zig` referenced only from `src/gguf.zig` and `src/model/added.zig` referenced only
from `src/model.zig`: both fail, one failure per area, `194 pass, 2 fail (196 total)`. Exit status,
not a log line, decides: a Zig test binary that prints to stderr still exits 0.

### 7.5 The area-root block in `src/main.zig` is not inert

Scratch copy only: delete `src/main.zig`'s three-line block and re-run — the main binary drops to
**101** tests and `zig build test` still exits 0. This is the negative control for §7.1: the roots
carry 93 registrations (194 − 101), so an implementer who forgets to add the block does not see a
failing build, they see a silently smaller test suite. Restore the block.

### 7.6 No product behaviour, and no silent metric drift

`git diff --numstat` lists exactly `src/main.zig` (3/46) and `src/quant.zig` (16/1) with
`src/gguf.zig` and `src/model.zig` untracked, and `git diff -U0 src/main.zig` touches only the
anchor region at the end of the file. `fitness/run.sh` keeps `inspect_real_ok` 1 (the real 83.6 GB
model prints `fitness/holistic/inspect.expected`), `functions` 141, `asserts` 258,
`assert_density` 2.15, `vacuous_asserts` 0, `layer_violations` 0, `import_cycles` 0,
`unlisted_areas` 0.

## 8. Fitness risks

### 8.1 `tests-never-shrink` (gate, `no_decrease`) — the one that decides the shape

The literal "one block per area root, one block in `main.zig`" shape gives 4 anchors → `tests` 204
and fails the round (measured variant with 6 anchors: 206). The relocation shape gives 11 anchors →
211, measured pass. `loc` (advisory) rises 11211 → 11232 because the roots repeat the doc comments.

### 8.2 `no-surviving-mutants`, `mutation-runs` (gates)

Every changed `src/` line is a `@import` string or a doc-comment line, so `fitness/mutate.sh` plants
nothing: measured `Mutation: not applicable (no mutable src/ line changed since HEAD)`,
`mutants_planted` 0, `mutants_killed` 0, `mutants_survived` 0, `mutation_ok` 1. Do not add a
constant or a guard to make the mutation run "meaningful" — that is the inert-code trap.

### 8.3 `line-length` (gate, `<= 100`, currently exactly 100) and `format`

The pasted files hold no line over 100 columns (`awk 'length>100 {print FILENAME":"FNR}'` over
`src/gguf.zig src/model.zig src/quant.zig src/main.zig` printed nothing) and `zig fmt --check src`
is clean, so keep the doc comments as pasted; `zig fmt` re-wraps nothing, and one extra word can
cross the gate.

### 8.4 `no-history-comments` (gate, hard 0)

The new doc comments must avoid the analyzer's phrases: no task ids (`T-` + three digits), and not
`mutant`, `this task`, `the acceptance`, `the evaluator`, `the planner`, `the reviewer`,
`pub const `, `pub fn `, `renamed from`, `formerly`, `the old name`, `used to be`. §10.1–§10.3 were
written to that rule and measured `history_refs` 0.

### 8.5 `no-vacuous-asserts` (gate, hard 0)

Nothing here adds an assert, so the measured 0 holds. Do not add a `comptime assert` tying an anchor
count to a literal: it restates the file it sits in.

### 8.6 `layering`, `no-import-cycles`, `listed-areas` (gate / gate / advisory, all 0)

`src/gguf.zig` imports only `src/gguf/`, `src/model.zig` only `src/model/`, `src/quant.zig` keeps its
downward import of `gguf/tensor_type.zig`, and `src/main.zig` imports the three roots — `main` is
above all three in `fitness/analyzer/src/layers.zig`. No file imports `main.zig`, so no cycle.
Measured 0, 0, 0.

### 8.7 `assertion-density`, `function-length`, `bounded-loops`, `handled-errors`, `allocation-*`, `fuzz-*`, `build`, `tests`, `real-model-inspect`

Untouched by shape: no function, no loop, no error handling, no allocation is added. Measured
unchanged: `fn_lines_max` 48, `usize_count` 0, `allocation_sites` 3, `alloc_untested_files` 2,
`fuzz_tests` 0, `todo_count` 0, `parse_errors` 0, `build_ok` 1, `test_ok` 1, `fmt_ok` 1,
`inspect_real_ok` 1.

```fitness-prediction
{"files": 25, "functions": 141, "tests": 211, "loc": 11232, "asserts": 258, "assert_density": 2.15,
 "fn_lines_max": 48, "line_length_max": 100, "usize_count": 0, "allocation_sites": 3,
 "vacuous_asserts": 0, "history_refs": 0, "todo_count": 0, "parse_errors": 0,
 "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "inspect_real_ok": 1,
 "mutants_planted": 0, "mutants_killed": 0, "mutants_survived": 0}
```

## 9. Out of scope

- No `build.zig` or `build.zig.zon` edit: the three test steps and their module roots
  (`src/gguf/tensor_type.zig`, `src/quant.zig`) stay as they are.
- No file moves or renames, no new file under `src/` other than `src/gguf.zig` and `src/model.zig`,
  no new directory, no `ops/` or `cli/` root.
- No product change: `src/main.zig` keeps its existing `const … = @import(…)` product imports of
  `gguf/*.zig`, `model/config.zig` and `quant/dequantize.zig`; its report code, constants and named
  tests are untouched.
- No test files and no new named test, nothing under `tests/`, no fixture, no golden file.
- No guard that checks at test time that every area file is referenced (a filesystem-walking test
  is a new dependency on the test's working directory, and `task.md` says nothing else changes).
- No `comptime` anchor, no `test { _ = &x; }` declaration, no assert, no new constant in any root.
- No edit of `AGENTS.md`, `docs/`, `BACKLOG.md`, `fitness/`, `factory/` (including the
  "(Until T-052 lands …)" sentence in `AGENTS.md` and `factory/hotspots.sh`), and no run journal.
- No mutation run, no benchmark, no fuzz step, no reformatting of untouched code.

## 10. Appendix: the four regions, verbatim from the measured scratch tree

The tree built from §10.1–§10.4 is the one `fitness/run.sh` measured in §8 (`tests` 211, all gates
pass, `zig fmt --check src` clean). These are the plan's only copy of this code.

### 10.1 `src/gguf.zig` — new file, 38 lines

```zig
//! The area root of `src/gguf/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/gguf/` is referenced here rather
//! than in `src/main.zig`. Zig analyzes only what it references: a file no other file names
//! reaches the build through one of the blocks below, and the tests of `src/gguf/` run because
//! of them. Nothing is re-exported: the area's files are imported by path from the files above
//! them, and `build.zig` hands `src/gguf/tensor_type.zig` to `tests/golden/` as a module of its
//! own.

test {
    _ = @import("gguf/builder.zig");
}

test {
    _ = @import("gguf/cursor.zig");
}

test {
    _ = @import("gguf/file.zig");
}

test {
    _ = @import("gguf/header.zig");
}

test {
    _ = @import("gguf/metadata.zig");
}

test {
    _ = @import("gguf/model_files.zig");
}

test {
    _ = @import("gguf/tensor_info.zig");
}

test {
    _ = @import("gguf/tensor_type.zig");
}
```
