PLAN
## T-115: Comments in the golden test harness, part 1: the shared harness: fewer, and cite functions, not lines

## 1. Goal

Bring the four shared golden-harness files to the TigerStyle comment contract: no comment cites a
line number, comment-only lines fall by more than half, and not one line of code changes. The
swept files are fenced whole in Appendices A–D, so the implementer writes four files and runs the
checks.

## 2. Assumptions

- Part 1 of the split the human answered on 2026-11-28: the file list is `compare.zig`,
  `sample.zig`, `ops_table.zig`, `framing_test.zig` (1 479 base lines). `ops_test.zig`,
  `conv1d_test.zig` and `gdn_step_test.zig` are T-129; `dense_attn_test.zig` is T-130. None of
  those five files is touched here.
- Acceptance clause 3 ("change no code") wins over clause 1 (guidance answer 2): a `path:N` inside
  a string literal is test data and stays. This list holds no such literal anyway — the single
  citation in it sits in a comment (measured below) — so the sweep reaches every citation it has.
- The preamble's "about 350" line-number citations is the whole T-112…T-118 series. The numbers
  for this task are measured at the base: 123 tree-wide (`fitness/run.sh`), 1 in these four files.
- `fitness/symbols.sh` lists no bad name in these four files (`symbols_bad 1`, the one name at
  `src/cli/inspect.zig:134`), so the task clause about fixing listed names is vacuous; the gate
  `symbols-never-grow` still applies to every name this sweep writes.
- The one citation outside the list that points into it is `tests/golden/hc_mix_test.zig:407`,
  `(sample.zig:355)`. That file is not in the list, so the citation stays and nothing fixes it
  (guidance answer 4; T-116 owns that file). Base `sample.zig:355` is the middle line of the
  comment above the empty-section guard:

  ```
  $ git show 4e659bf:tests/golden/sample.zig | awk 'NR>=350 && NR<=357 {printf "%d: %s\n", NR, $0}'
  350:     // A file of this framing holds one case kind, so there is no table of known ids to look the
  351:     // id up in: anything but the one the file is named for is a corrupt header, and it is refused
  352:     // before a byte of any section is measured.
  353:     if (op_id != expected) return error.UnknownOp;
  354:     // A case with an empty section is refused before its counts are measured against the limits:
  355:     // a header with no positions and an over-large element count is an empty case, not an
  356:     // over-large one.
  357:     if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase;
  ```

  The citing sentence is about the `UnknownOp` compare, which is base line 353, so the citation is
  already two lines off at the base. In Appendix B the same compare is line 262 and that comment is
  lines 263 to 264; the report states both numbers.

## 3. Files

| file | base lines | base comment-only | after (fence) | appendix |
| --- | --- | --- | --- | --- |
| `tests/golden/compare.zig` | 443 | 98 | 391 lines, 46 comment-only, 83 with a comment | Appendix A |
| `tests/golden/sample.zig` | 588 | 228 | 464 lines, 104 comment-only, 168 with a comment | Appendix B |
| `tests/golden/ops_table.zig` | 154 | 54 | 128 lines, 28 comment-only, 34 with a comment | Appendix C |
| `tests/golden/framing_test.zig` | 294 | 31 | 282 lines, 19 comment-only, 50 with a comment | Appendix D |

Comment-only lines fall 411 to 197, a fall of 214, more than half; the four fences hold no line
over 100 columns and `zig fmt --check` is clean on all four.
Nothing else changes: no `build.zig`, no other test, no generator, no golden byte.

## 4. Design

No code changes, so there is nothing new to type: no declaration, constant, limit, signature or
assertion in this plan is new. Every `assert`, `expect`, `expectEqual` and `expectError` line of
the four files is carried byte for byte (Appendices A–D own the text; §6 step 3 is the command
that proves it).

The base measurement, `git rev-parse --short HEAD` = `4e659bf`, from `grep -c ''`,
`grep -cE '^[[:space:]]*//'`, `grep -c '//'` and the acceptance's own citation grep:

| file | lines | comment-only | lines with a comment | `path:N` in comments | in string literals |
| --- | --- | --- | --- | --- | --- |
| `tests/golden/compare.zig` | 443 | 98 | 140 | 0 | 0 |
| `tests/golden/sample.zig` | 588 | 228 | 292 | 1 | 0 |
| `tests/golden/ops_table.zig` | 154 | 54 | 60 | 0 | 0 |
| `tests/golden/framing_test.zig` | 294 | 31 | 62 | 0 | 0 |
| **sum** | **1 479** | **411** | **554** | **1** | **0** |

Tree-wide at the base, one `fitness/run.sh` run on a scratch copy of this tree:
`comment_ratio 0.341` (8 768 commented lines over 25 686 non-blank Zig lines of `src/` and
`tests/`), `line_citations 123`, `citations_bad 0`, `symbols_bad 1`, `tests 538`, `loc 27 822`,
`fn_lines_max 65`, `line_length_max 100`, `assert_density 2.0924`, `pub_undocumented 20`, every
gate pass.

The one citation, `tests/golden/sample.zig`, the doc comment of `aux_bytes_per_value`, names
`ggml/src/ggml.c:4285`. In Strata at `c77572806`, that line is inside `ggml_rope_impl`:

```
$ awk 'NR>=4266 && NR<=4286 {printf "%d: %s\n", NR, $0}' \
    /home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml.c
4266: static struct ggml_tensor * ggml_rope_impl(
4284:     GGML_ASSERT(ggml_is_vector(b));
4285:     GGML_ASSERT(b->type == GGML_TYPE_I32);
```

so the doc comment cites `ggml/src/ggml.c`, `ggml_rope_impl`, and no line. `ggml_rope_impl` is a
word in that file, which is what `fitness/symbols.sh` checks.

Three comments the sweep finds false are deleted, not reworded; §5 items 1 to 3 quote the command
that shows each. The after-column of §3 is read off the fences, and every number in §8 is measured
on the scratch tree that holds all four.

## 5. Template

The citation form comes from a file already swept: `src/ops/rms_norm.zig`'s doc comment on
`rms_norm`, pasted from this session:

```
/// `x` normalized to unit root-mean-square and scaled element by element by `weight`, written to
/// `out`: one row of the norm a transformer block applies to its activations. Ported from
/// ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32, followed by ggml_vec_mul_f32 of
/// ggml-cpu/vec.h for the weight: the sum of squares accumulates in `ggml_float`, each square
/// f32 alone before it is added, the mean is that sum over the element count narrowed to f32
/// once, and the scale is `1.0f/sqrtf(mean + eps)`. Element `i` of the result is
/// `(x[i] * scale) * weight[i]`; swapping the two multiplies moves 919 of the 2 560 values of
/// the golden case.
```

File and function, no line number, the whole sentence inside one `///` block.

The three comments this sweep finds false, and the command that shows each:

1. `tests/golden/ops_table.zig`, the comment above the `op_id_of` pins of the one test: it says
   the kinds are asked for "by name in `tests/golden/ops_test.zig`". They are not; `ops_test.zig`
   asks for none. The callers are the four per-op test files:

   ```
   $ grep -rn 'ops_table.op_id_of' tests/golden | grep -v ops_table.zig
   tests/golden/router_test.zig:24:const op_id_router: u32 = ops_table.op_id_of("router.bin");
   tests/golden/ple_rows_test.zig:35:const ple_op_id: u32 = ops_table.op_id_of("ple_rows.bin");
   tests/golden/gdn_step_test.zig:31:const gdn_op_id: u32 = ops_table.op_id_of("gdn_step.bin");
   tests/golden/sample.zig:280:pub const op_id_mrope: u32 = ops_table.op_id_of("mrope.bin");
   tests/golden/sample.zig:286:pub const op_id_dense_attn: u32 = ops_table.op_id_of("dense_attn.bin");
   tests/golden/sample.zig:292:pub const op_id_hc_mix: u32 = ops_table.op_id_of("hc_mix.bin");
   tests/golden/conv1d_test.zig:22:const op_id_conv1d: u32 = ops_table.op_id_of("conv1d.bin");
   ```

   Three by `sample.zig`, the rest by `conv1d_test.zig`, `gdn_step_test.zig`,
   `ple_rows_test.zig` and `router_test.zig`: the sentence naming `ops_test.zig` is deleted.
2. The paragraph under it, "are asked for the same way. So a reader that names a file with no row
   here gets the sentinel pinned below rather than a build failure.", has no subject: it is the
   tail of a sentence whose head an earlier edit deleted. It is deleted.
3. `tests/golden/compare.zig`'s file header says "Each of the four reaches this file by a relative
   `@import`". Ten files import it, not four:

   ```
   $ grep -rl '@import("compare.zig")' tests/golden | sort
   tests/golden/conv1d_test.zig
   tests/golden/dense_attn_test.zig
   tests/golden/gdn_step_test.zig
   tests/golden/hc_mix_test.zig
   tests/golden/matvec_test.zig
   tests/golden/mrope_test.zig
   tests/golden/ops_test.zig
   tests/golden/rms_norm_test.zig
   tests/golden/router_test.zig
   tests/golden/swiglu_test.zig
   ```

   The sentence is deleted; the header names what the file holds instead of who reads it.

Everything else the sweep keeps is the base sentence with whole clauses removed, never reworded —
the rule `factory/lessons.md` ("Comments") sets for a sweep.

## 6. Steps

1. `git rev-parse --short HEAD` prints `4e659bf`; the four files are at their base state.
2. Write Appendices A–D over the four files. They are whole compiled files: no other edit is
   needed, and no other file is written.
3. Code unchanged, per file. For each of the four, the acceptance's own command:
   `sed -E 's#[[:space:]]*//.*##' <file> | grep .` piped to `md5sum` reproduces the base hash —
   `f972e91436da8168d97a895609192031` (`compare.zig`), `ff5a52b6e6e91f1c0ef59d9350c0e6d6`
   (`sample.zig`), `069b9c44e08517af47160bc729ce1dc8` (`ops_table.zig`),
   `71de60cf63b033b71b85fa10931ea8ae` (`framing_test.zig`). Compute the four from the base
   revision (`git show 4e659bf:<file>`) in the same run, so the pair is printed side by side.
4. `git diff --stat 4e659bf -- tests/golden/compare.zig tests/golden/sample.zig
   tests/golden/ops_table.zig tests/golden/framing_test.zig` and
   `git status --short`: the four files are the only entries.
5. Clause 1, per file: `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep -E '//' |
   grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'` prints `0` four times.
6. Clause 2, per file and total: `grep -c '^[[:space:]]*//' <file>`, and the base column from
   §3. The four counts are 46, 104, 28 and 19: the sum falls from 411 to 197, over half of it.
7. `zig fmt --check tests/golden/compare.zig tests/golden/sample.zig tests/golden/ops_table.zig
   tests/golden/framing_test.zig` prints nothing, and `awk 'length > 100'` on the four files
   prints nothing.
8. `zig build test` exits 0; read the exit code, not the words. A fresh-cache run of the swept
   tree this session exited 0, and its log holds the ulp reports the comparison tests print on
   purpose, which shows the golden harness ran:

   ```
   golden output[1] 3e1260ce is 1 ulps from 3e1260cd, 5 of 10 differ
   golden output[0] ffffffff is 3212836864 ulps from 3f800000, 1 of 1 differ
   ```
9. `fitness/run.sh . "$TMPDIR/fitness"`: every gate passes, `line_citations` is 122,
   `citations_bad` 0, `symbols_bad` 1, `tests` 538, `comment_ratio` 0.336, `loc` 27 608.
10. The report gives the per-file before/after comment-line counts of step 6, the two lines of
    Appendix B that `tests/golden/hc_mix_test.zig:407`'s `(sample.zig:355)` now covers (§2 states
    them), and §8's measured metrics.

## 7. Tests

No test is added, renamed, deleted or changed: this task changes no code, and the 19 test
declarations of these four files are carried byte for byte. §7 names each, and Appendix A–D holds
each name; the `tests` metric stays 538 (`tests-never-shrink` is a gate).

`compare.zig` (Appendix A, 6):
1. `the ulp distance counts representable f32 steps, and an unwritten slot is over two billion`
2. `the report counts the differences and names the first element of a tie for the worst`
3. `the report returns a difference no bound holds instead of asserting it away`
4. `the shared walk accepts a table that tiles its file and names the two ways its end is off`
5. `the shared walk refuses a table that starts late, leaves a byte out, or claims one twice`
6. `the shared walk refuses a case that claims no byte, at the head of the list and in it`

`sample.zig` (Appendix B, 7):
7. `a sample that declares another format or an id outside the table is refused`
8. `a byte count that disagrees with the element count is refused`
9. `an element count over the limit is refused before its size is trusted`
10. `an empty sample is refused, whatever its header states`
11. `truncation inside a sample is refused`
12. `a file with more samples than the limit is refused, not walked to its end`
13. `the walk covers a file exactly, and an empty file is refused`

`ops_table.zig` (Appendix C, 1):
14. `the table holds each file once, at its own length and case kind, and sums them`

`framing_test.zig` (Appendix D, 5):
15. `every golden file is whole samples of the format its name names`
16. `each golden file's size is the samples that hold it, and all thirteen fit the budget`
17. `the f16 and bf16 synthetic samples hold what ggml made of the special bit patterns`
18. `every golden file holds the bytes the generator wrote`
19. `the f32 samples hold their own block bytes as their values`

The negative space stays where it is: the refusal fixtures of items 7–13 (an id outside the table,
a byte count one block too high and one byte too low, a count at the limit and one over it, an
empty sample at two byte counts, three truncation cuts, a doubled file) and items 4–6 (each of the
eight `Cover` verdicts has its own broken table). Deleting a comment may not move a fixture or an
`expectError`'s error name.

## 8. Fitness risks

Every row is `fitness/manifest.json`'s own gate name, its metric, its threshold, the base value
from the scratch run of the unmodified tree, and the value measured in the same scratch tree with
Appendices A to D applied. Both runs are this session's, on the two trees of
`$TMPDIR/planner-T-115-20261128T191810Z`.

| gate (metric, threshold) | why this change could break it | base → scratch with the fences |
| --- | --- | --- |
| `comment-ratio` (`comment_ratio <= 0.35`) | the only metric the task is meant to move | 0.341 → 0.336 |
| `line-citations-never-grow` (`line_citations`, `no_increase`) | the one comment citation in the list goes and none is added | 123 → 122 |
| `citations-never-grow` (`citations_bad <= 0`) | deleting a resolvable `path:N` cannot add a bad one | 0 → 0 |
| `symbols-never-grow` (`symbols_bad`, `no_increase`) | every backticked name a rewrite writes must exist in the project or Strata; the one bad name is at `src/cli/inspect.zig:134`, outside the four files | 1 → 1 |
| `tests-never-shrink` (`tests`, `no_decrease`) | 19 test declarations carried byte for byte | 538 → 538 |
| `assertion-density` (`assert_density >= 2`) | comment-only lines leave the line count the density is taken over, and `density_functions` counts functions above the analyzer's size floor | 2.0924 → 2.0924 (684 asserts) |
| `function-length` (`fn_lines_max <= 70`) | only ever falls: comment lines leave a function | 65 → 65 |
| `line-length` (`line_length_max <= 100`) | a rewritten comment line over 100 columns fails it; `awk 'length > 100'` over the four fences prints nothing | 100 → 100 |
| `no-history-comments` (`history_refs <= 0`) | a kept or rewritten comment must not hold "mutant", "this task", "the planner", "the evaluator", "the acceptance", "pub const ", "pub fn ", "formerly", "used to be" or a task id; `history_refs` of the scratch run of the four fences is 0 | 0 → 0 |
| `pub-documented` (`pub_undocumented`, `no_increase`) | a public declaration whose doc comment is deleted raises it; every `pub` declaration in the four files keeps a doc comment | 20 → 20 |
| `vacuous-asserts`, `parse-errors`, `layering`, `referenced-files`, `registered-files`, `todo-markers`, `explicit-int-sizes` | no code line changes, so nothing for them to see; `zig ast-check` on each fence extracted from this plan printed nothing this session | unchanged, all 0 |
| `mutation-*` (`no-surviving-mutants <= 0`) | a comment-only diff plants nothing: with comments stripped the four files are byte-identical to the base (§6 step 2), so `fitness/mutate.sh` has no changed line to mutate. The implementer still runs the pass the prompt shows; do not claim an equivalent mutant for it | not run (the mutation pass is the evaluator's check on the real tree) |
| `size` (`loc`, track) | comment-only lines leave the count | 27 822 → 27 608 |

`loc` falls by exactly 214, the comment-only fall of §3.

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.0924, "tests": 538, "usize_count": 0, "layer_violations": 0, "unreferenced_files": 0, "unregistered_files": 0, "history_refs": 0, "todo_count": 0, "citations_bad": 0, "symbols_bad": 1, "line_citations": 122, "comment_ratio": 0.336, "pub_undocumented": 20, "loc": 27608}
```

## 9. Out of scope

- No line of code changes in any file: no statement, literal, identifier, type, constant, comment
  marker inside a string, fixture value, test name or `expectError` target. The four appendices
  carry every code line byte for byte; step 3 of §6 proves it.
- No other file is touched — not `tests/golden/ops_test.zig`, `conv1d_test.zig`,
  `gdn_step_test.zig` (T-129), not `dense_attn_test.zig` (T-130), not `hc_mix_test.zig`,
  `ple_rows_test.zig`, `router_test.zig`, `mrope_test.zig` (T-116), not `build.zig`, not a
  generator, not one byte of `tests/golden/ops/` or `tests/golden/quant/`.
- No string literal is edited, including the README needle tables of the other files and the
  `"… :N"` data they hold. Nothing in this list has one; if the implementer finds one, it stays
  and is reported as a Deviation.
- No new test, helper, constant or alias; no split of these files; no rename of a declaration; no
  new `assert`. Do not add a `Ported from` line to a Zig file that ports nothing — these four
  files are harness, not ports, and the one `ggml/src/ggml.c` reference is the rope assertion
  that prices a constant.
- No mutation pass over the whole tree. The implementer runs only what the prompt shows; a
  comment-only diff plants no mutant, and claiming an equivalent mutant for it is wrong.
- `tests/equivalent_mutants.jsonl` may only be appended to, never rewritten.
- `tests/golden/hc_mix_test.zig:407`'s `(sample.zig:355)` is not edited, and no other file's
  comment is corrected because this sweep moved what it names: §2 gives the two lines it now
  covers, and that is the whole deliverable for it.

## Appendix A: `tests/golden/compare.zig` (whole file, 391 lines)

```zig
//! What more than one golden op test file needs: the case tables of `tests/golden/ops/`, the
//! bytes of the three op goldens, and the helpers that compare what an op of `src/ops/` writes
//! with the output section ggml wrote. The tables hold numbers read off the generated files, and
//! the bytes come from `@embedFile`. They are embedded here and not read from `ops_table.zig`
//! because `ops_test.zig` concatenates them with `++`, which needs `@embedFile`'s arrays.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, whose f32 width the helpers use

pub const rms_norm_bin = @embedFile("ops/rms_norm.bin");
pub const matvec_bin = @embedFile("ops/matvec.bin");
pub const swiglu_bin = @embedFile("ops/swiglu.bin");

/// The half-open byte range one case of a generated op file occupies: `[first_byte, last_byte)`.
pub const CaseRange = struct {
    first_byte: u64,
    last_byte: u64,
};

/// What `cover_of` answers about a list of case ranges: `.ok`, or the first way it is not the file.
pub const Cover = enum {
    ok, // the cases tile the file: none empty, none missing, none claiming a byte twice
    no_cases, // an empty list covers nothing, whatever the file costs
    first_not_at_start, // the first case does not begin at byte 0
    empty_case, // one case claims no byte: its end is at or before its start
    gap, // a byte between two cases belongs to neither of them
    overlap, // a byte belongs to two cases
    ends_early, // the last case stops before the file does
    past_file_end, // the last case runs past the end of the file
};

/// The one byte-range walk of the golden op tests: the case tables of this file and of
/// `dense_attn_test.zig`, `gdn_step_test.zig`, `hc_mix_test.zig` and `mrope_test.zig`.
pub fn cover_of(cases: anytype, file_bytes: u64) Cover {
    if (cases.len == 0) return .no_cases;
    if (cases[0].range.first_byte != 0) return .first_not_at_start;
    if (cases[0].range.last_byte == 0) return .empty_case;
    var index: u32 = 1;
    while (index < cases.len) : (index += 1) {
        const previous_end: u64 = cases[index - 1].range.last_byte;
        const first: u64 = cases[index].range.first_byte;
        if (first < previous_end) return .overlap; // one byte claimed by two cases
        if (first > previous_end) return .gap; // a byte claimed by neither case
        if (cases[index].range.last_byte <= first) return .empty_case;
    }
    const end: u64 = cases[cases.len - 1].range.last_byte;
    if (end < file_bytes) return .ends_early; // a tail of the file no case claims
    if (end > file_bytes) return .past_file_end; // a case longer than the file that holds it
    return .ok;
}

comptime {
    assert(cover_of(&rms_norm_cases, rms_norm_bin.len) == .ok);
    assert(cover_of(&matvec_cases, matvec_bin.len) == .ok);
    assert(cover_of(&swiglu_cases, swiglu_bin.len) == .ok);
}

/// One case of an op file: its four header fields, the operand width, its byte range, its checksum.
pub const Case = struct {
    kind: TensorType,
    vector_elements: u32,
    row_count: u32,
    output_values: u32,
    tensor_bytes: u64,
    range: CaseRange,
    output_checksum: u64, // over the `output_values` f32 values, in order
};

/// One op file: its bytes, the format its cases share (null for none), its cases, length, checksum.
pub const File = struct {
    bytes: []const u8,
    kind: ?TensorType,
    cases: []const Case,
    file_bytes: u64,
    checksum: u64, // over those bytes
};

pub const rms_norm_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 2_560,
        .row_count = 1,
        .output_values = 2_560,
        .tensor_bytes = 10_240,
        .range = .{ .first_byte = 0, .last_byte = 30_736 },
        .output_checksum = 0x69d3_cda7_f73a_effc,
    },
};

pub const matvec_cases = [_]Case{
    .{
        .kind = .q4_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 23_040,
        .range = .{ .first_byte = 0, .last_byte = 33_424 },
        .output_checksum = 0x58fd_81d9_6a1a_91b8,
    },
    .{
        .kind = .q6_k,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 33_600,
        .range = .{ .first_byte = 33_424, .last_byte = 77_408 },
        .output_checksum = 0x29be_53ae_1bec_ae10,
    },
    .{
        .kind = .iq3_s,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 17_600,
        .range = .{ .first_byte = 77_408, .last_byte = 105_392 },
        .output_checksum = 0xcde4_d728_6ae4_7d68,
    },
    .{
        .kind = .iq4_xs,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 21_760,
        .range = .{ .first_byte = 105_392, .last_byte = 137_536 },
        .output_checksum = 0xaec1_30be_7ae4_5f83,
    },
    .{
        .kind = .bf16,
        .vector_elements = 2_560,
        .row_count = 16,
        .output_values = 32,
        .tensor_bytes = 81_920,
        .range = .{ .first_byte = 137_536, .last_byte = 229_840 },
        .output_checksum = 0xe0a1_f86a_3edf_0391,
    },
};

pub const swiglu_cases = [_]Case{
    .{
        .kind = .f32,
        .vector_elements = 640,
        .row_count = 1,
        .output_values = 640,
        .tensor_bytes = 2_560,
        .range = .{ .first_byte = 0, .last_byte = 7_696 },
        .output_checksum = 0x5be0_ca43_6a50_86a5,
    },
};

pub const files = [_]File{
    .{
        .bytes = rms_norm_bin,
        .kind = .f32,
        .cases = &rms_norm_cases,
        .file_bytes = 30_736,
        .checksum = 0xd40f_567c_6c36_f3cc,
    },
    .{
        .bytes = matvec_bin,
        .kind = null, // one case per quantized format, so the file names no single one
        .cases = &matvec_cases,
        .file_bytes = 229_840,
        .checksum = 0x3afb_c8ac_5820_e07c,
    },
    .{
        .bytes = swiglu_bin,
        .kind = .f32,
        .cases = &swiglu_cases,
        .file_bytes = 7_696,
        .checksum = 0x7604_e53f_b22b_2f79,
    },
};

/// Test helper: one little-endian f32 of an output section, at byte `at`.
pub fn f32_at(bytes: []const u8, at: u64) f32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return @bitCast(std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little));
}

// What no op writes for these cases: a float whose bits are all ones is a quiet NaN, and every
// operand of every case here is finite, so an output slot an op left unwritten keeps it.
pub const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the `values.len` little-endian f32 values of `bytes`, read into `values` in place,
/// four bytes per value through `readInt`, so no alignment is assumed about the embedded bytes.
pub fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * sample.f32_bytes_per_element);
    for (values, 0..) |*value, index| {
        const at = index * sample.f32_bytes_per_element;
        value.* = @bitCast(std.mem.readInt(u32, bytes[at..][0..4], .little));
    }
}

/// Test helper: how many of `made` differ in their bits from the f32 values held by `output`. The
/// first four differences are printed with their index.
pub fn count_differences(made: []const f32, output: []const u8) u32 {
    assert(made.len * sample.f32_bytes_per_element == output.len);
    var different: u32 = 0;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        if (@as(u32, @bitCast(value)) != golden_bits) {
            if (different < 4) {
                std.debug.print("output[{d}] is {x:0>8}, the golden holds {x:0>8}\n", .{
                    index, @as(u32, @bitCast(value)), golden_bits,
                });
            }
            different += 1;
        }
    }
    return different;
}

/// Test helper: the bits of one f32 as an ordered key that grows with the value: a negative float
/// keeps its sign bit and has its 31 magnitude bits inverted, and the whole is read as `i32`.
pub fn ulp_order(bits: u32) i32 {
    const flipped: u32 = if (bits & 0x8000_0000 != 0) bits ^ 0x7FFF_FFFF else bits;
    return @bitCast(flipped);
}

/// Test helper: how many f32 steps `made` sits from `golden`; every key is an `i32`, so the
/// distance fits a `u32`. A quiet NaN carries the key of a huge negative, over two billion steps
/// from any finite value: that is how an unwritten slot is caught, without an assert that would
/// panic before the report is printed.
pub fn ulp_difference(made: f32, golden: f32) u32 {
    const apart: i64 = @as(i64, ulp_order(@bitCast(made))) -
        @as(i64, ulp_order(@bitCast(golden)));
    return @intCast(if (apart < 0) -apart else apart);
}

/// What one comparison reports: the worst ulp difference, where it was reached, how many differ.
pub const Report = struct {
    worst_ulp: u32,
    worst_index: u32,
    differing_elements: u32,
};

/// Test helper: the worst ulp difference between the `made.len` values `made` holds and the f32
/// values `golden` holds, element by element. When any element differs, the worst one is printed -
/// its index, both bit patterns and its distance - before the Report is returned. This function
/// holds no bound: the bound lives in the caller's `<op>_ulp_max`. The `>` of the worst scan is
/// what names the first element of a tie.
pub fn worst_ulp_difference(made: []const f32, golden: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == golden.len); // one f32 per four bytes
    assert(made.len > 0); // an empty pair of sections would report a worst that never happened
    var report: Report = .{ .worst_ulp = 0, .worst_index = 0, .differing_elements = 0 };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, golden[at..][0..4], .little);
        const apart = ulp_difference(value, @bitCast(golden_bits));
        if (apart != 0) report.differing_elements += 1;
        if (apart > report.worst_ulp) {
            report.worst_ulp = apart;
            report.worst_index = @intCast(index);
        }
    }
    if (report.differing_elements != 0) {
        const at = report.worst_index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, golden[@intCast(at)..][0..4], .little);
        const line = "golden output[{d}] {x:0>8} is {d} ulps from {x:0>8}, {d} of {d} differ\n";
        std.debug.print(line, .{
            report.worst_index,
            @as(u32, @bitCast(made[@intCast(report.worst_index)])),
            report.worst_ulp,
            golden_bits,
            report.differing_elements,
            made.len,
        });
    }
    return report;
}

test "the ulp distance counts representable f32 steps, and an unwritten slot is over two billion" {
    const one: f32 = 1.0; // bits 0x3F80_0000, the ulp of this binade is 2^-23
    try expectEqual(@as(u32, 0), ulp_difference(one, one)); // a value against itself
    try expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001)))); // its next
    try expectEqual(@as(u32, 1), ulp_difference(@bitCast(@as(u32, 0x3F80_0001)), one)); // both ways
    // The two zeros are one step apart: -0.0 carries the key -1 and +0.0 the key 0.
    try expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try expectEqual(@as(u32, 1), ulp_difference(-0.0, 0.0));
    // A sign change crosses every value in between: -1.0 and 1.0 sit 2_130_706_433 steps apart.
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    try expectEqual(@as(u32, 2_130_706_433), ulp_difference(1.0, -1.0));
    // An output slot the op never wrote holds `unwritten`, over two billion steps from finite.
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(unwritten, 0.0));
    try expectEqual(@as(u32, 2_147_483_648), ulp_difference(0.0, unwritten));
    try expectEqual(@as(u32, 3_212_836_864), ulp_difference(unwritten, one)); // and from 1.0
    // The key itself is monotone, which is what makes the distance a subtraction of keys.
    const keys = [_]i32{
        ulp_order(@bitCast(-std.math.floatMax(f32))),
        ulp_order(@bitCast(@as(f32, -1.0))),
        ulp_order(@bitCast(@as(f32, -0.0))),
        ulp_order(@bitCast(@as(f32, 0.0))),
        ulp_order(@bitCast(@as(f32, 1.0))),
        ulp_order(@bitCast(std.math.floatMax(f32))),
    };
    assert(keys[0] < keys[1] and keys[1] < keys[2] and keys[2] < keys[3]);
    assert(keys[3] < keys[4] and keys[4] < keys[5]);
    assert(keys[2] == -1 and keys[3] == 0); // the two zeros, and the one step between them
}

test "the report counts the differences and names the first element of a tie for the worst" {
    // Elements 0 and 1 sit 3 ulps from their recorded value and element 2 agrees with it, so the
    // worst is a genuine tie and the scan's `>` must name element 0.
    const unit: u32 = @bitCast(@as(f32, 1.0));
    const off: u32 = unit + 3; // 3 ulps from 1.0, the same sign and exponent
    var golden: [12]u8 = undefined;
    std.mem.writeInt(u32, golden[0..4], off, .little); // 1.0 is 3 ulps from it
    std.mem.writeInt(u32, golden[4..8], unit, .little); // and the value 3 ulps away is 3 from it
    std.mem.writeInt(u32, golden[8..12], unit, .little); // the third element agrees with the golden
    const made = [_]f32{ @bitCast(unit), @bitCast(off), @bitCast(unit) };
    const report = worst_ulp_difference(&made, &golden);
    try expectEqual(@as(u32, 3), report.worst_ulp);
    try expectEqual(@as(u32, 2), report.differing_elements);
    try expectEqual(@as(u32, 0), report.worst_index);
    // The fixture's own shape: one f32 per four bytes, and only the middle value agrees.
    assert(golden.len == made.len * sample.f32_bytes_per_element);
    assert(@as(u32, @bitCast(made[2])) == std.mem.readInt(u32, golden[8..][0..4], .little));
}

test "the report returns a difference no bound holds instead of asserting it away" {
    // An op that never wrote this section at all: the one value still holds `unwritten`, and it is
    // the caller's own bound comparison that fails, after the print.
    const golden = [_]u8{ 0x00, 0x00, 0x80, 0x3F }; // 1.0f
    const made = [_]f32{unwritten};
    const report = worst_ulp_difference(&made, &golden);
    try expectEqual(@as(u32, 1), report.differing_elements); // the slot differs in every bit
    try expectEqual(@as(u32, 0), report.worst_index); // and it is the one the print names
    try expectEqual(@as(u32, 3_212_836_864), report.worst_ulp); // over two billion ulps
}

/// Test helper: a case of the byte-range walk and nothing else.
const Fixture = struct {
    range: CaseRange,
};

/// Test helper: two cases that tile a 180-byte file and meet at byte 100.
const tiling = [_]Fixture{
    .{ .range = .{ .first_byte = 0, .last_byte = 100 } },
    .{ .range = .{ .first_byte = 100, .last_byte = 180 } },
};

test "the shared walk accepts a table that tiles its file and names the two ways its end is off" {
    try expectEqual(Cover.ok, cover_of(&tiling, 180)); // the tiling at the file's own length
    // One byte more and one byte less than the tiling's end, at the bound itself.
    try expectEqual(Cover.ends_early, cover_of(&tiling, 181)); // a tail of the file no case claims
    try expectEqual(Cover.past_file_end, cover_of(&tiling, 179)); // a case longer than its file
    // The empty list, at a non-zero file length and at a length of zero.
    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 180));
    try expectEqual(Cover.no_cases, cover_of(&[_]Fixture{}, 0));
}

test "the shared walk refuses a table that starts late, leaves a byte out, or claims one twice" {
    // One byte into the file at the head, and one byte of gap at the seam where the cases meet.
    const late = [_]Fixture{
        .{ .range = .{ .first_byte = 1, .last_byte = 100 } },
        tiling[1],
    };
    try expectEqual(Cover.first_not_at_start, cover_of(&late, 180));
    const gap = [_]Fixture{
        tiling[0],
        .{ .range = .{ .first_byte = 101, .last_byte = 180 } },
    };
    try expectEqual(Cover.gap, cover_of(&gap, 180));
    const overlap = [_]Fixture{
        tiling[0],
        .{ .range = .{ .first_byte = 99, .last_byte = 180 } },
    };
    try expectEqual(Cover.overlap, cover_of(&overlap, 180));
}

test "the shared walk refuses a case that claims no byte, at the head of the list and in it" {
    // The guard runs twice, once for the first element and once for each later one, so each
    // position gets its own empty case: `[0, 0)` at the head and `[60, 60)` in the middle.
    const head = [_]Fixture{
        .{ .range = .{ .first_byte = 0, .last_byte = 0 } },
        .{ .range = .{ .first_byte = 0, .last_byte = 180 } },
    };
    try expectEqual(Cover.empty_case, cover_of(&head, 180));
    const middle = [_]Fixture{
        .{ .range = .{ .first_byte = 0, .last_byte = 60 } },
        .{ .range = .{ .first_byte = 60, .last_byte = 60 } },
        .{ .range = .{ .first_byte = 60, .last_byte = 180 } },
    };
    try expectEqual(Cover.empty_case, cover_of(&middle, 180));
}
```

## Appendix B: `tests/golden/sample.zig` (whole file, 464 lines)

```zig
//! The framing of the golden files, the reader every golden test shares. A sample of
//! `tests/golden/quant/` declares its format, its element count and the width of its block
//! section, and only the first two are taken at face value: the block section is priced by
//! `row_bytes` of `src/gguf/tensor_type.zig`. An op case of `tests/golden/ops/` declares four
//! counts and derives every section length from them. Every walk ends only when what it reads
//! covers the file exactly: a cut tail or trailing junk is a refusal rather than a short read.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const samples_q4_k = @embedFile("quant/q4_k.bin");
const samples_f16 = @embedFile("quant/f16.bin");

/// Bytes of one sample header: `u32 type_id`, `u32 element_count`, `u64 byte_count`.
pub const header_bytes: u64 = 16;
/// Bytes of one dequantized value. Units: bytes per element.
pub const f32_bytes_per_element: u64 = 4;
/// Most elements one sample may declare, the count every model sample holds. Units: elements.
pub const element_count_max: u32 = 4_096;
/// Samples each golden file takes from the model. Units: samples.
pub const model_sample_count: u32 = 2;
/// Most samples one golden file may hold, the model samples plus a synthetic one. Units: samples.
pub const sample_count_max: u32 = model_sample_count + 1;
/// Bytes of one whole sample of `q4_k.bin`; sizes the buffers the refusal tests corrupt.
const q4_k_sample_bytes: u64 = header_bytes + 2_304 + 4_096 * f32_bytes_per_element;
/// Bytes of one whole sample of `f16.bin`; sizes the buffers the byte-count tests corrupt.
const f16_sample_bytes: u64 = header_bytes + 8_192 + 4_096 * f32_bytes_per_element;

comptime {
    assert(header_bytes == @sizeOf(u32) + @sizeOf(u32) + @sizeOf(u64));
    // A model sample's element count is a whole number of blocks of each format these tests
    // read, so the size table prices one and meets no remainder.
    assert((quant.row_bytes(.q4_k, element_count_max) catch 0) == 2_304);
    assert((quant.row_bytes(.f16, element_count_max) catch 0) == 8_192);
    // The corrupt inputs below are whole `q4_k` samples: that file holds exactly two of them.
    assert(q4_k_sample_bytes * 2 == samples_q4_k.len);
    // Its first sample is a model sample of that width, so the F16 tests can copy one whole.
    assert(samples_f16.len > f16_sample_bytes);
}

const TensorType = quant.TensorType; // the 13 formats `from_u32` knows

/// One sample: its format, element count, the block cost its header states, and its two sections.
const Sample = struct {
    tensor_type: TensorType,
    element_count: u32,
    byte_count: u64, // what the header states, already checked against the size table
    block_bytes: []const u8, // both sections borrow the buffer the walk was handed
    value_bytes: []const u8,
};

const Progress = struct { sample: Sample, rest: []const u8 };

/// The sample at the front of `bytes`, and the bytes after it. `expected` is the format the file
/// is named for, so a sample that declares another type is corrupt, not a surprise.
fn read_sample(bytes: []const u8, expected: TensorType) !Progress {
    if (bytes.len < header_bytes) return error.TruncatedSample; // bounds the header read
    const type_id = std.mem.readInt(u32, bytes[0..4], .little);
    const element_count = std.mem.readInt(u32, bytes[4..8], .little);
    const byte_count = std.mem.readInt(u64, bytes[8..16], .little);
    const kind = try quant.from_u32(type_id); // refuses the ids outside the 13
    if (kind != expected) return error.TypeMismatch;
    if (element_count == 0) return error.EmptySample;
    if (element_count > element_count_max) return error.TooManyElements; // before any multiply
    // The width of a row comes from the size table, never from the file's own byte count, so a
    // count that is not a whole number of blocks is refused here as `NotBlockAligned`.
    const table_bytes: u64 = try quant.row_bytes(kind, element_count);
    if (byte_count != table_bytes) return error.ByteCountMismatch;
    const value_bytes: u64 = element_count * f32_bytes_per_element;
    // Neither term exceeds `element_count_max × 4` bytes, so the sum cannot wrap.
    if (byte_count + value_bytes > bytes.len - header_bytes) return error.TruncatedSample;
    const sample: Sample = .{
        .tensor_type = kind,
        .element_count = element_count,
        .byte_count = byte_count,
        .block_bytes = bytes[header_bytes..][0..byte_count],
        .value_bytes = bytes[header_bytes + byte_count ..][0..value_bytes],
    };
    // Every format in the table compresses: values are never narrower than their blocks.
    assert(sample.block_bytes.len <= sample.value_bytes.len);
    return .{ .sample = sample, .rest = bytes[header_bytes + byte_count + value_bytes ..] };
}

/// The samples of one golden file, in order: the walk ends only when they cover it exactly.
pub const Samples = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: TensorType,
    walked: u32, // samples handed out so far; never above `sample_count_max`

    /// Samples of `expected` and no other format. An empty file is a refusal, not an empty walk.
    pub fn init(all: []const u8, expected: TensorType) !Samples {
        if (all.len == 0) return error.TruncatedSample; // an empty file holds no sample
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next sample, or `null` once the file is covered; the limit fires before the next read.
    pub fn next(self: *Samples) !?Sample {
        if (self.rest.len == 0) return null; // the samples cover the file
        if (self.walked == sample_count_max) return error.SampleCountTooLarge; // bounds the walk
        const progress = try read_sample(self.rest, self.expected);
        // Every sample takes at least its header, so each call moves the walk forward.
        assert(progress.rest.len < self.rest.len);
        self.walked += 1;
        assert(self.walked <= sample_count_max); // Postcondition: the walk keeps its own limit.
        self.rest = progress.rest;
        return progress.sample;
    }
};

/// Test helper: every sample of a file, thrown away, for a refusal test's whole-buffer walk.
fn drain(all: []const u8, expected: TensorType) !void {
    var walk = try Samples.init(all, expected);
    while (try walk.next()) |_| {}
}

/// Bytes of one op case header: its four `u32` counts, from which the section lengths follow.
pub const case_header_bytes: u64 = 16;
/// Most elements one case may declare, for operand `b` and one row of operand `a`. Units: elements.
pub const case_vector_elements_max: u32 = element_count_max;
/// Most rows of operand `a` one case may declare. Units: rows. The matvec cases were generated
/// with 16 rows of one model tensor each, and that is the most any case declares.
pub const case_row_count_max: u32 = 16;
/// Most f32 values one op case's output section may hold. Units: values.
pub const case_output_values_max: u32 = case_vector_elements_max;
/// Most cases one op file may hold: `matvec.bin` holds five. Units: cases.
pub const case_count_max: u32 = 5;

/// One op case: what its header declares, and the three section lengths derived from it.
pub const Case = struct {
    tensor_type: TensorType,
    vector_elements: u32, // elements of operand b, and of one row of operand a
    row_count: u32, // rows of operand a
    output_values: u32, // f32 values ggml wrote
    tensor_bytes: u64, // operand a, the model's own block bytes
    vector_bytes: u64, // operand b, f32
    output_bytes: u64, // the op's result, f32
};

const CaseProgress = struct { case: Case, rest: []const u8 };

/// The case at the front of `bytes`, and the bytes after it. `expected` is the format the file is
/// named for, or `null` for a file that holds one case per format.
fn read_case(bytes: []const u8, expected: ?TensorType) !CaseProgress {
    if (bytes.len < case_header_bytes) return error.TruncatedCase; // bounds the header read
    const type_id = std.mem.readInt(u32, bytes[0..4], .little);
    const vector_elements = std.mem.readInt(u32, bytes[4..8], .little);
    const row_count = std.mem.readInt(u32, bytes[8..12], .little);
    const output_values = std.mem.readInt(u32, bytes[12..16], .little);
    const kind = try quant.from_u32(type_id); // refuses the ids outside the 13
    // A file that names one format refuses a case of any other; one that names none accepts all.
    const named: TensorType = expected orelse kind;
    if (kind != named) return error.TypeMismatch;
    // A case with nothing to read is refused before its counts are measured against the limits:
    // a header with no vector elements and 17 rows is an empty case, not an over-large one.
    if (vector_elements == 0 or row_count == 0 or output_values == 0) return error.EmptyCase;
    if (vector_elements > case_vector_elements_max) return error.TooManyElements; // before price
    if (row_count > case_row_count_max) return error.TooManyRows;
    if (output_values > case_output_values_max) return error.TooManyOutputValues;
    // The rows of operand `a` are priced by the size table, so a count that is not a whole
    // number of blocks of the declared format answers `NotBlockAligned` here.
    const row_elements: u64 = @as(u64, vector_elements) * row_count;
    const tensor_bytes: u64 = try quant.row_bytes(kind, row_elements);
    const vector_bytes: u64 = @as(u64, vector_elements) * f32_bytes_per_element;
    const output_bytes: u64 = @as(u64, output_values) * f32_bytes_per_element;
    // No term of the sum comes from the file, and each is bounded by the limits above, so it
    // cannot wrap in `u64`. The whole case must be in hand before anything is sliced.
    const consumed: u64 = case_header_bytes + tensor_bytes + vector_bytes + output_bytes;
    if (consumed > bytes.len) return error.TruncatedCase;
    const case: Case = .{
        .tensor_type = kind,
        .vector_elements = vector_elements,
        .row_count = row_count,
        .output_values = output_values,
        .tensor_bytes = tensor_bytes,
        .vector_bytes = vector_bytes,
        .output_bytes = output_bytes,
    };
    return .{ .case = case, .rest = bytes[consumed..] };
}

/// The cases of one op file, in order: the walk ends only when they cover it exactly.
pub const Cases = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: ?TensorType, // the format the file names, or `null` for a file of several formats
    walked: u32, // cases handed out so far; never above `case_count_max`

    /// Cases of `expected`, or of each case's own format when it is null; an empty file refuses.
    pub fn init(all: []const u8, expected: ?TensorType) !Cases {
        if (all.len == 0) return error.TruncatedCase; // an empty file holds no case
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next case, or `null` once the file is covered; the limit fires before the next read.
    pub fn next(self: *Cases) !?Case {
        if (self.rest.len == 0) return null; // the cases cover the file
        if (self.walked == case_count_max) return error.CasesCountTooLarge; // bounds the walk
        const progress = try read_case(self.rest, self.expected);
        // Every case takes at least its header, so each call moves the walk forward.
        assert(progress.rest.len < self.rest.len);
        self.walked += 1;
        assert(self.walked <= case_count_max); // Postcondition: the walk keeps its own limit.
        self.rest = progress.rest;
        return progress.case;
    }
};

/// Bytes of one second-framing case header: its four `u32` counts, from which lengths follow.
pub const op_header_bytes: u64 = 16;
/// The case kind of `mrope.bin`, from `ops_table.zig`. Units: none. Its first field is an op id.
pub const op_id_mrope: u32 = ops_table.op_id_of("mrope.bin");
/// The case kind of `dense_attn.bin`, from `ops_table.zig`. Units: none.
pub const op_id_dense_attn: u32 = ops_table.op_id_of("dense_attn.bin");
/// The case kind of `hc_mix.bin`, from `ops_table.zig`. Units: none.
pub const op_id_hc_mix: u32 = ops_table.op_id_of("hc_mix.bin");
/// Most elements one case of this framing may declare for the operand the op reads. Units:
/// elements. The recurrent-step case of `gdn_step.bin` sits exactly at the bound: 99 584
/// elements and 398 336 bytes, and the guard fires before that count is widened.
pub const op_element_count_max: u32 = 99_584;
/// Most values one case of this framing may declare for its second operand. Units: values.
pub const op_aux_count_max: u32 = 512;
/// Bytes of one value of the second operand's section. Units: bytes. That section holds `int32_t`
/// values for the rope and router kinds -- ggml/src/ggml.c, ggml_rope_impl, insists its second
/// operand is an `i32` tensor -- and the f32 kernel rows of the conv kind; both are 4 wide.
const aux_bytes_per_value: u64 = 4;
/// Most f32 values one case of this framing may write. Units: values. At the bound the output
/// section costs 396 288 bytes, the recurrent step's own count and not an alias of the
/// constant above.
pub const op_output_count_max: u32 = 99_072;
/// Cases one file of this framing holds: the rope file's query and key. Units: cases.
pub const op_case_count: u32 = 2;
/// Most cases one file of this framing may hold, one above what the rope file holds. Units: cases.
pub const op_case_count_max: u32 = op_case_count + 1;

/// One case of the second framing: its four header counts, the derived lengths, and the sections.
pub const OpCase = struct {
    op_id: u32, // which op's inputs these are
    element_count: u32, // f32 values of the operand the op reads
    aux_count: u32, // i32 positions, or the f32 kernel rows of a conv case
    output_count: u32, // f32 values the op wrote
    input_bytes: u64,
    aux_bytes: u64,
    output_bytes: u64,
    input: []const u8,
    aux: []const u8,
    output: []const u8,
};

const OpCaseProgress = struct { case: OpCase, rest: []const u8 };

/// The case at the front of `bytes`, and the bytes after it. `expected` is the op id the file is
/// named for, so a case that declares another is corrupt.
pub fn read_op_case(bytes: []const u8, expected: u32) !OpCaseProgress {
    if (bytes.len < op_header_bytes) return error.TruncatedOpCase; // bounds the header read
    const op_id = std.mem.readInt(u32, bytes[0..4], .little);
    const element_count = std.mem.readInt(u32, bytes[4..8], .little);
    const aux_count = std.mem.readInt(u32, bytes[8..12], .little);
    const output_count = std.mem.readInt(u32, bytes[12..16], .little);
    // A file of this framing holds one case kind, so there is no table of known ids to look
    // the id up in: anything but the one the file is named for is a corrupt header.
    if (op_id != expected) return error.UnknownOp;
    // A case with an empty section is refused before its counts are measured against the limits:
    // a header with no positions and a huge element count is an empty case, not a big one.
    if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase;
    if (element_count > op_element_count_max) return error.TooManyOpElements; // before any price
    if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues;
    if (output_count > op_output_count_max) return error.TooManyOpOutputValues;
    // Each count is at most its limit above, so no product wraps and the three sections sum to
    // at most 796 672 bytes. The whole case must be in hand before anything is sliced.
    const input_bytes: u64 = @as(u64, element_count) * f32_bytes_per_element;
    const aux_bytes: u64 = @as(u64, aux_count) * aux_bytes_per_value;
    const output_bytes: u64 = @as(u64, output_count) * f32_bytes_per_element;
    const consumed: u64 = op_header_bytes + input_bytes + aux_bytes + output_bytes;
    if (consumed > bytes.len) return error.TruncatedOpCase;
    const case: OpCase = .{
        .op_id = op_id,
        .element_count = element_count,
        .aux_count = aux_count,
        .output_count = output_count,
        .input_bytes = input_bytes,
        .aux_bytes = aux_bytes,
        .output_bytes = output_bytes,
        .input = bytes[op_header_bytes..][0..input_bytes],
        .aux = bytes[op_header_bytes + input_bytes ..][0..aux_bytes],
        .output = bytes[op_header_bytes + input_bytes + aux_bytes ..][0..output_bytes],
    };
    // The three sections tile the case: no gap and no overlap between them.
    assert(consumed == op_header_bytes + case.input.len + case.aux.len + case.output.len);
    return .{ .case = case, .rest = bytes[@intCast(consumed)..] };
}

/// The cases of a second-framing file, in order: the walk ends only when they cover it exactly.
pub const OpCases = struct {
    rest: []const u8, // the bytes not yet walked; empty when the file is covered
    expected: u32, // the op id the file names
    walked: u32, // cases handed out so far; never above `op_case_count_max`

    /// Cases of `expected` and no other op; an empty file is a refusal, not an empty walk.
    pub fn init(all: []const u8, expected: u32) !OpCases {
        if (all.len == 0) return error.TruncatedOpCase; // an empty file holds no case
        return .{ .rest = all, .expected = expected, .walked = 0 };
    }

    /// The next case, or `null` once the file is covered; the limit fires before the next read.
    pub fn next(self: *OpCases) !?OpCase {
        if (self.rest.len == 0) return null; // the cases cover the file
        if (self.walked == op_case_count_max) return error.OpCaseCountTooLarge; // bounds the walk
        const progress = try read_op_case(self.rest, self.expected);
        // Every case takes at least its header, so each call moves the walk forward.
        assert(progress.rest.len < self.rest.len);
        self.walked += 1;
        assert(self.walked <= op_case_count_max); // Postcondition: the walk keeps its own limit.
        self.rest = progress.rest;
        return progress.case;
    }
};

/// FNV-1a 64-bit start value, the hash of an empty input. Units: none.
const fnv_offset_basis: u64 = 14_695_981_039_346_656_037;
/// FNV-1a 64-bit prime, the multiplier of one round. Units: none.
const fnv_prime: u64 = 10_995_116_282_11;

/// FNV-1a over every byte of `bytes`, in order: it moves when any byte moves or two samples swap.
pub fn checksum(bytes: []const u8) u64 {
    assert(bytes.len > 0); // an empty range would pin nothing
    var hash: u64 = fnv_offset_basis;
    for (bytes) |byte| hash = (hash ^ byte) *% fnv_prime;
    return hash;
}

test "a sample that declares another format or an id outside the table is refused" {
    // A header and nothing else: the error can only come from the type check.
    var header: [header_bytes]u8 = undefined;
    @memcpy(&header, samples_q4_k[0..header_bytes]); // Q4_K, 4096 elements, 2304 block bytes
    try std.testing.expectError(error.TypeMismatch, read_sample(&header, .q5_k));
    std.mem.writeInt(u32, header[0..4], 2, .little); // Q4_0, a ggml type outside the 13
    try std.testing.expectError(error.UnsupportedTensorType, read_sample(&header, .q4_k));
    // Id 0 is F32, a golden format, so only the type check can refuse it.
    std.mem.writeInt(u32, header[0..4], 0, .little);
    std.mem.writeInt(u32, header[4..8], 0, .little);
    try std.testing.expectError(error.TypeMismatch, read_sample(&header, .q4_k));
    // The asked-for format with its real element count: only the length can refuse it.
    std.mem.writeInt(u32, header[0..4], 12, .little); // Q4_K, the format asked for
    std.mem.writeInt(u32, header[4..8], element_count_max, .little);
    try std.testing.expectError(error.TruncatedSample, read_sample(&header, .q4_k));
}

test "a byte count that disagrees with the element count is refused" {
    // One whole block section too high and one byte too low: both disagree with the size
    // table, which pins `!=` rather than a bound that would let the short one through.
    var q4_k: [q4_k_sample_bytes]u8 = undefined;
    @memcpy(&q4_k, samples_q4_k[0..q4_k_sample_bytes]);
    std.mem.writeInt(u64, q4_k[8..16], 2_304 + 144, .little); // one whole Q4_K block too many
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&q4_k, .q4_k));
    std.mem.writeInt(u64, q4_k[8..16], 2_304 - 1, .little); // equality, not "the bytes fit"
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&q4_k, .q4_k));
    std.mem.writeInt(u64, q4_k[8..16], 2_304, .little);
    std.mem.writeInt(u32, q4_k[4..8], 4_095, .little); // one short of sixteen whole blocks
    try std.testing.expectError(error.NotBlockAligned, read_sample(&q4_k, .q4_k));

    // A whole F16 sample priced as an F32 row of the same 4096 elements.
    var wide: [f16_sample_bytes]u8 = undefined;
    @memcpy(&wide, samples_f16[0..f16_sample_bytes]);
    const stored: u64 = std.mem.readInt(u64, wide[8..16], .little);
    try std.testing.expectEqual(@as(u64, 8_192), stored); // 4096 elements at two bytes each
    std.mem.writeInt(u64, wide[8..16], element_count_max * f32_bytes_per_element, .little);
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&wide, .f16));
    // One byte under the price of the same 4096 F16 elements with every byte present: a guard
    // reading `byte_count > table_bytes` would hand this header back as a whole sample.
    std.mem.writeInt(u64, wide[8..16], 8_192 - 1, .little);
    try std.testing.expectError(error.ByteCountMismatch, read_sample(&wide, .f16));
}

test "an element count over the limit is refused before its size is trusted" {
    // The limit, not the size table, is what answers here: `maxInt(u32)` elements is not a whole
    // number of Q4_K blocks, so a guard that sized the row first would say `NotBlockAligned`.
    var header: [header_bytes]u8 = undefined;
    @memcpy(&header, samples_q4_k[0..header_bytes]);
    std.mem.writeInt(u32, header[4..8], std.math.maxInt(u32), .little);
    try std.testing.expectError(error.TooManyElements, read_sample(&header, .q4_k));

    // One element over the limit with the byte count that count really prices: a legal row.
    std.mem.writeInt(u32, header[0..4], 0, .little); // F32, whose block is one element
    std.mem.writeInt(u32, header[4..8], element_count_max + 1, .little);
    std.mem.writeInt(u64, header[8..16], 16_388, .little); // 4097 elements at four bytes each
    const priced: u64 = try quant.row_bytes(.f32, element_count_max + 1);
    try std.testing.expectEqual(@as(u64, 16_388), priced); // the guard below this one accepts it
    try std.testing.expectError(error.TooManyElements, read_sample(&header, .f32));
}

test "an empty sample is refused, whatever its header states" {
    var header: [header_bytes]u8 = undefined;
    std.mem.writeInt(u32, header[0..4], 12, .little); // Q4_K, the format asked for
    std.mem.writeInt(u32, header[4..8], 0, .little); // no elements
    std.mem.writeInt(u64, header[8..16], 0, .little); // and no bytes: zero elements is not a row
    try std.testing.expectError(error.EmptySample, read_sample(&header, .q4_k));
    // The same no elements declaring 8 block bytes: the empty answer has to come before the
    // price is taken, or this header answers `ByteCountMismatch`.
    std.mem.writeInt(u64, header[8..16], 8, .little);
    try std.testing.expectError(error.EmptySample, read_sample(&header, .q4_k));
}

test "truncation inside a sample is refused" {
    // A header plus eight bytes of blocks: the block section is cut, not the value section.
    const cut_blocks: []const u8 = samples_q4_k[0 .. header_bytes + 8];
    try std.testing.expectError(error.TruncatedSample, read_sample(cut_blocks, .q4_k));
    // One whole block section and a single value byte: the value section is cut instead.
    const cut_values: []const u8 = samples_q4_k[0 .. header_bytes + 2_304 + 1];
    try std.testing.expectError(error.TruncatedSample, read_sample(cut_values, .q4_k));
    // One whole sample and a header one byte short: the walk reads the next 15 of 16 bytes.
    const tail: []const u8 = samples_q4_k[0 .. q4_k_sample_bytes + header_bytes - 1];
    var junk = try Samples.init(tail, .q4_k);
    _ = try junk.next(); // the whole sample at the front
    try std.testing.expectError(error.TruncatedSample, junk.next());
    // The file stops inside its third sample; only a walk that read two reaches this one.
    const cut_file: []const u8 = samples_f16[0..49_239];
    var walk = try Samples.init(cut_file, .f16);
    _ = try walk.next(); // the first model sample, whole
    _ = try walk.next(); // and the second
    try std.testing.expectError(error.TruncatedSample, walk.next());
    // The header-length guard belongs to the read, not to `init`.
    var short = try Samples.init(samples_q4_k[0 .. header_bytes - 1], .q4_k);
    try std.testing.expectError(error.TruncatedSample, short.next());
}

test "a file with more samples than the limit is refused, not walked to its end" {
    // Three whole samples and a fourth header: the count answers before that header is read.
    var many: [3 * q4_k_sample_bytes + header_bytes]u8 = undefined;
    const one: []const u8 = samples_q4_k[0..q4_k_sample_bytes];
    for (0..3) |copy| @memcpy(many[copy * one.len ..][0..one.len], one);
    @memcpy(many[3 * one.len ..][0..header_bytes], samples_q4_k[0..header_bytes]);
    try std.testing.expectError(error.SampleCountTooLarge, drain(&many, .q4_k));
    // `f16.bin` twice: six well-formed samples where the limit allows three.
    const doubled_f16 = samples_f16 ++ samples_f16;
    try std.testing.expectError(error.SampleCountTooLarge, drain(doubled_f16, .f16));
    // `q4_k.bin` twice: four whole samples where the limit allows three, nothing after them.
    const doubled_q4_k = samples_q4_k ++ samples_q4_k;
    try std.testing.expectError(error.SampleCountTooLarge, drain(doubled_q4_k, .q4_k));
}

test "the walk covers a file exactly, and an empty file is refused" {
    const File = struct { bytes: []const u8, kind: TensorType, samples: u32 };
    // Each count is read off the generated file, not derived from the limit above it.
    const files = [_]File{
        .{ .bytes = samples_q4_k, .kind = .q4_k, .samples = 2 },
        .{ .bytes = samples_f16, .kind = .f16, .samples = 3 },
    };
    for (files) |file| {
        var walk = try Samples.init(file.bytes, file.kind);
        var before: u64 = file.bytes.len;
        var covered: u64 = 0;
        while (try walk.next()) |one| {
            const consumed: u64 = header_bytes + one.block_bytes.len + one.value_bytes.len;
            assert(consumed == before - walk.rest.len); // one sample at a time, no overlap
            covered += consumed;
            before = walk.rest.len;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the samples cover the file
        try std.testing.expectEqual(file.bytes.len, covered); // and every byte of it is a sample
        try std.testing.expectEqual(file.samples, walk.walked); // the walk counts its samples
    }
    try std.testing.expectError(error.TruncatedSample, Samples.init("", .q4_k));
}
```

## Appendix C: `tests/golden/ops_table.zig` (whole file, 128 lines)

```zig
//! The golden op set of `tests/golden/ops/` in one table: one row per op file, holding the name
//! the generated README gives it, the case kind its cases declare (null for a file of the case
//! framing), its bytes and the length they were measured at. A new golden op is a row here and a
//! name in `tests/golden/gen/run.sh`'s `ops_gen` list; the tests walk this table for everything.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectStringEqual = std.testing.expectEqualStrings;

/// One golden op file. `file` is its name inside `tests/golden/ops/`, `op_id` the case kind its
/// header declares or null for a file of the case framing, `bytes` the file's bytes as embedded,
/// and `file_bytes` the length they were measured at.
pub const Entry = struct {
    file: []const u8,
    op_id: ?u32,
    bytes: []const u8,
    file_bytes: u64, // units: bytes, measured from the generated file
};

/// The bytes of `tests/golden/ops/<name>`, embedded relative to this file.
fn embed(comptime name: []const u8) []const u8 {
    return @embedFile("ops/" ++ name);
}

/// The set, in the order `tests/golden/gen/run.sh`'s `ops_gen` list builds the generators.
pub const entries = blk: {
    const spec = [_]struct { file: []const u8, op_id: ?u32, file_bytes: u64 }{
        .{ .file = "rms_norm.bin", .op_id = null, .file_bytes = 30_736 },
        .{ .file = "matvec.bin", .op_id = null, .file_bytes = 229_840 },
        .{ .file = "swiglu.bin", .op_id = null, .file_bytes = 7_696 },
        .{ .file = "mrope.bin", .op_id = 0, .file_bytes = 213_152 },
        .{ .file = "router.bin", .op_id = 1, .file_bytes = 4_288 },
        .{ .file = "conv1d.bin", .op_id = 2, .file_bytes = 9_248 },
        .{ .file = "gdn_step.bin", .op_id = 3, .file_bytes = 1_589_376 },
        .{ .file = "dense_attn.bin", .op_id = 4, .file_bytes = 307_380 },
        .{ .file = "hc_mix.bin", .op_id = 5, .file_bytes = 445_528 },
        .{ .file = "ple_rows.bin", .op_id = 6, .file_bytes = 2_440 },
    };
    var table: [spec.len]Entry = undefined;
    for (&table, spec) |*entry, one| {
        entry.* = .{
            .file = one.file,
            .op_id = one.op_id,
            .bytes = embed(one.file),
            .file_bytes = one.file_bytes,
        };
    }
    break :blk table;
};

/// The row the lookups answer with when no row of `entries` names the file they were given.
const no_row: Entry = .{ .file = "", .op_id = null, .bytes = &.{}, .file_bytes = 0 };

/// The case kind `op_id_of` answers with for a file the table has no row for. Units: none: no
/// case header holds it, so a reader handed it reads no case of any file.
pub const op_id_absent: u32 = std.math.maxInt(u32);

/// The row of the golden file named `name`, or `no_row` when the table holds no such row: the
/// lookups stay total, and the test below pins what a name outside the set gives.
pub fn entry_of(comptime name: []const u8) Entry {
    for (entries) |item| if (std.mem.eql(u8, item.file, name)) return item;
    return no_row;
}

/// The case kind the table records for `name`, the value every case of that file declares in the
/// first field of its header; `op_id_absent` for a case-framing file or an unknown name.
pub fn op_id_of(comptime name: []const u8) u32 {
    return entry_of(name).op_id orelse op_id_absent;
}

/// The bytes of the golden file named `name`, as embedded by this table; empty for a name the table
/// has no row for.
pub fn bytes_of(comptime name: []const u8) []const u8 {
    return entry_of(name).bytes;
}

/// Bytes over every file of the table together. Units: bytes. Summed from the embedded lengths,
/// which the tests pin to the length each row records, so it is the number `run.sh` arrives at
/// when it sums the sizes of the files it has just written.
pub const total_bytes: u64 = sum: {
    var total: u64 = 0;
    for (entries) |item| total += item.bytes.len;
    break :sum total;
};

/// The sentence the generated README records for that total, spelled with the plain decimal digits
/// `run.sh` prints, and with the file count of this table.
pub const total_sentence = std.fmt.comptimePrint(
    "The {d} .bin files this run writes cost {d} bytes in all.",
    .{ entries.len, total_bytes },
);

test "the table holds each file once, at its own length and case kind, and sums them" {
    try expectEqual(@as(u32, 0), op_id_of("mrope.bin"));
    try expectEqual(@as(u32, 5), op_id_of("hc_mix.bin"));
    try expectEqual(@as(u32, 6), op_id_of("ple_rows.bin"));
    try expectEqual(@as(u32, op_id_absent), op_id_of("rms_norm.bin"));
    try expectEqual(@as(u64, 30_736), bytes_of("rms_norm.bin").len);
    try expectEqual(@as(u64, 445_528), bytes_of("hc_mix.bin").len);
    try expectEqual(@as(u64, 2_440), bytes_of("ple_rows.bin").len);
    // What a name outside the set gives: the empty row, and a case kind no header can hold.
    try expectStringEqual("", entry_of("no_such_op.bin").file);
    try expectEqual(@as(u32, op_id_absent), op_id_of("no_such_op.bin"));
    try expect(bytes_of("no_such_op.bin").len == 0); // the absent row holds no bytes
    try expectEqual(@as(u64, no_row.bytes.len), no_row.file_bytes);
    // The table is the whole set: the byte total is the sum of the rows, and the sentence the
    // generated document carries states that sum for that count of files.
    try expectEqual(@as(u64, 2_839_684), total_bytes);
    try expectStringEqual(
        "The 10 .bin files this run writes cost 2839684 bytes in all.",
        total_sentence,
    );
    for (entries, 0..) |one, index| {
        assert(one.bytes.len == one.file_bytes); // the row and its embedded file agree
        assert(one.bytes.len > 0); // an empty file would hold no op at all
        for (entries[index + 1 ..]) |other| {
            try expect(!std.mem.eql(u8, one.file, other.file)); // a name picks one row
            try expect(one.file_bytes != other.file_bytes); // and so does its length
            if (one.op_id != null and other.op_id != null) {
                // Two rows sharing a case kind would let a reader that asks for one file accept
                // the bytes of the other.
                try expect(one.op_id.? != other.op_id.?);
            }
        }
    }
}
```

## Appendix D: `tests/golden/framing_test.zig` (whole file, 282 lines)

```zig
//! The framing of the golden samples in `tests/golden/quant/`, checked against the size table of
//! `src/gguf/tensor_type.zig`: the type id a file declares, its `byte_count` against
//! `element_count / block elements × block bytes`, and the samples covering the file exactly.
//! Beyond the framing, a checksum per file and the F32 rule pin the sample bytes themselves.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the header reader and the walk over a file

const samples_f32 = @embedFile("quant/f32.bin");
const samples_f16 = @embedFile("quant/f16.bin");
const samples_bf16 = @embedFile("quant/bf16.bin");
const samples_q8_0 = @embedFile("quant/q8_0.bin");
const samples_q2_0 = @embedFile("quant/q2_0.bin");
const samples_q4_k = @embedFile("quant/q4_k.bin");
const samples_q5_k = @embedFile("quant/q5_k.bin");
const samples_q6_k = @embedFile("quant/q6_k.bin");
const samples_iq3_xxs = @embedFile("quant/iq3_xxs.bin");
const samples_iq4_nl = @embedFile("quant/iq4_nl.bin");
const samples_iq3_s = @embedFile("quant/iq3_s.bin");
const samples_iq2_s = @embedFile("quant/iq2_s.bin");
const samples_iq4_xs = @embedFile("quant/iq4_xs.bin");

/// Size budget of the quant goldens. Units: bytes, over the thirteen files of
/// `tests/golden/quant/` together.
const file_bytes_max: u64 = 1_048_576;
/// Boundary values in the synthetic F16 and BF16 samples: +0, -0, +inf, -inf, NaN, the smallest
/// subnormal and the largest finite value. Units: elements.
const special_count: u32 = 7;
const special_sample_bytes: u64 = sample.header_bytes + special_count * 2 + special_count * 4;
/// Byte pairs the F32 rule compares: both samples of `f32.bin`, each holding `element_count_max`
/// elements in its block section and its value section. Units: byte pairs.
const f32_compared_pairs: u64 = 32_768;

/// One row per golden file. Units: bytes, and samples.
const Golden = struct {
    bytes: []const u8,
    kind: TensorType,
    samples: u32,
    model_bytes: u64, // `byte_count` of a 4096-element model sample of this format
    file_bytes: u64, // the whole file's length
    checksum: u64, // FNV-1a over those bytes, read off the generated file
};

const golden = [_]Golden{
    .{
        .bytes = samples_f32,
        .kind = .f32,
        .samples = 2,
        .model_bytes = 16_384,
        .file_bytes = 65_568,
        .checksum = 0xe5d9_c213_7e11_e615,
    },
    .{
        .bytes = samples_f16,
        .kind = .f16,
        .samples = 3,
        .model_bytes = 8_192,
        .file_bytes = 49_242,
        .checksum = 0xc860_2626_c415_0cf6,
    },
    .{
        .bytes = samples_bf16,
        .kind = .bf16,
        .samples = 3,
        .model_bytes = 8_192,
        .file_bytes = 49_242,
        .checksum = 0x5c52_56bd_d9c3_302e,
    },
    .{
        .bytes = samples_q8_0,
        .kind = .q8_0,
        .samples = 2,
        .model_bytes = 4_352,
        .file_bytes = 41_504,
        .checksum = 0x690b_aa59_1d65_04fd,
    },
    .{
        .bytes = samples_q2_0,
        .kind = .q2_0,
        .samples = 2,
        .model_bytes = 1_152,
        .file_bytes = 35_104,
        .checksum = 0x6fc2_96ae_5903_00bb,
    },
    .{
        .bytes = samples_q4_k,
        .kind = .q4_k,
        .samples = 2,
        .model_bytes = 2_304,
        .file_bytes = 37_408,
        .checksum = 0x76e1_d569_0f98_1150,
    },
    .{
        .bytes = samples_q5_k,
        .kind = .q5_k,
        .samples = 2,
        .model_bytes = 2_816,
        .file_bytes = 38_432,
        .checksum = 0xc494_3c02_959a_ba52,
    },
    .{
        .bytes = samples_q6_k,
        .kind = .q6_k,
        .samples = 2,
        .model_bytes = 3_360,
        .file_bytes = 39_520,
        .checksum = 0x8fa5_ede2_6547_3788,
    },
    .{
        .bytes = samples_iq3_xxs,
        .kind = .iq3_xxs,
        .samples = 2,
        .model_bytes = 1_568,
        .file_bytes = 35_936,
        .checksum = 0x808d_3963_f860_8754,
    },
    .{
        .bytes = samples_iq4_nl,
        .kind = .iq4_nl,
        .samples = 2,
        .model_bytes = 2_304,
        .file_bytes = 37_408,
        .checksum = 0x8777_b997_e04a_36c9,
    },
    .{
        .bytes = samples_iq3_s,
        .kind = .iq3_s,
        .samples = 2,
        .model_bytes = 1_760,
        .file_bytes = 36_320,
        .checksum = 0xeb63_4c03_ee73_af4c,
    },
    .{
        .bytes = samples_iq2_s,
        .kind = .iq2_s,
        .samples = 2,
        .model_bytes = 1_312,
        .file_bytes = 35_424,
        .checksum = 0x7986_ee3b_cecf_6427,
    },
    .{
        .bytes = samples_iq4_xs,
        .kind = .iq4_xs,
        .samples = 2,
        .model_bytes = 2_176,
        .file_bytes = 37_152,
        .checksum = 0xfdb4_d380_bb0b_f0c6,
    },
};

comptime {
    // The table names every format `tensor_type.zig` declares, not a sample of them.
    assert(golden.len == @typeInfo(TensorType).@"enum".field_names.len);
}

test "every golden file is whole samples of the format its name names" {
    for (golden) |file| {
        var walk = try sample.Samples.init(file.bytes, file.kind);
        var walked: u32 = 0;
        for (0..file.samples) |index| {
            const before: u64 = walk.rest.len;
            const one = (try walk.next()).?; // a short file ends this test on `?`, not silently
            try std.testing.expectEqual(file.kind, one.tensor_type);
            const model = index < sample.model_sample_count;
            const want_elements: u32 = if (model) sample.element_count_max else special_count;
            const want_bytes: u64 = if (model) file.model_bytes else special_count * 2;
            try std.testing.expectEqual(want_elements, one.element_count);
            try std.testing.expectEqual(want_bytes, one.byte_count);
            const consumed: u64 = sample.header_bytes + one.block_bytes.len + one.value_bytes.len;
            try std.testing.expectEqual(consumed, before - walk.rest.len);
            walked += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the samples cover the file
        try std.testing.expectEqual(file.samples, walked); // and the walk handed out exactly them
    }
}

test "each golden file's size is the samples that hold it, and all thirteen fit the budget" {
    var total: u64 = 0;
    for (golden) |file| {
        try std.testing.expectEqual(file.file_bytes, file.bytes.len);
        total += file.file_bytes;
    }
    // The sum is bounded, not summed again: each literal above is pinned to its file's length.
    try std.testing.expect(total < file_bytes_max);
}

test "the f16 and bf16 synthetic samples hold what ggml made of the special bit patterns" {
    const Case = struct {
        bytes: []const u8,
        kind: TensorType,
        patterns: [special_count]u16, // the stored bit patterns the sample's blocks hold
        made: [special_count]u32, // the f32 bit patterns ggml made from them
    };
    const cases = [_]Case{
        .{
            .bytes = samples_f16,
            .kind = .f16,
            .patterns = .{ 0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x0001, 0x7BFF },
            .made = .{
                0x0000_0000, // +0
                0x8000_0000, // -0
                0x7F80_0000, // +inf
                0xFF80_0000, // -inf
                0x7FC0_0000, // NaN
                0x3380_0000, // 2^-24 = 5.9604645e-8
                0x477F_E000, // 65504.0, the largest finite f16
            },
        },
        .{
            .bytes = samples_bf16,
            .kind = .bf16,
            .patterns = .{ 0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x7F7F },
            .made = .{
                0x0000_0000, // +0
                0x8000_0000, // -0
                0x7F80_0000, // +inf
                0xFF80_0000, // -inf
                0x7FC0_0000, // NaN
                0x0001_0000, // 2^-133 = 9.1834763e-41
                0x7F7F_0000, // 3.3895314e38, the largest finite bf16
            },
        },
    };
    for (cases) |case| {
        const tail: []const u8 = case.bytes[case.bytes.len - special_sample_bytes ..];
        const declared_id: u32 = std.mem.readInt(u32, tail[0..4], .little);
        try std.testing.expectEqual(@backingInt(case.kind), declared_id);
        const declared_elements: u32 = std.mem.readInt(u32, tail[4..8], .little);
        try std.testing.expectEqual(@as(u32, special_count), declared_elements);
        const declared_bytes: u64 = std.mem.readInt(u64, tail[8..16], .little);
        try std.testing.expectEqual(@as(u64, special_count) * 2, declared_bytes);
        const block_bytes: u64 = special_count * 2; // two stored bytes per element
        const value_bytes: u64 = special_count * 4; // one f32 per element
        const blocks: []const u8 = tail[sample.header_bytes..][0..block_bytes];
        const values: []const u8 = tail[sample.header_bytes + block_bytes ..][0..value_bytes];
        for (case.patterns, 0..) |pattern, index| {
            const stored: u32 = std.mem.readInt(u16, blocks[index * 2 ..][0..2], .little);
            try std.testing.expectEqual(@as(u32, pattern), stored);
        }
        for (case.made, 0..) |made, index| {
            const value: u32 = std.mem.readInt(u32, values[index * 4 ..][0..4], .little);
            try std.testing.expectEqual(made, value);
        }
        // The bit patterns above stand for these values; `isNan` is the only way to name NaN.
        try std.testing.expect(@as(f32, @bitCast(case.made[0])) == 0.0); // +0
        try std.testing.expect(@as(f32, @bitCast(case.made[1])) == 0.0); // -0
        try std.testing.expect(std.math.signbit(@as(f32, @bitCast(case.made[1]))));
        try std.testing.expect(std.math.isInf(@as(f32, @bitCast(case.made[2])))); // +inf
        try std.testing.expect(std.math.isInf(@as(f32, @bitCast(case.made[3])))); // -inf
        try std.testing.expect(std.math.isNan(@as(f32, @bitCast(case.made[4])))); // NaN
    }
}

test "every golden file holds the bytes the generator wrote" {
    for (golden) |file| {
        // It moves when one byte of a model sample flips, or two samples trade places.
        try std.testing.expectEqual(file.checksum, sample.checksum(file.bytes));
    }
}

test "the f32 samples hold their own block bytes as their values" {
    // ggml gives F32 no `to_float` (the `type_traits` entry of GGML_TYPE_F32 sets no such field),
    // so an F32 sample's values are its block bytes copied.
    var walk = try sample.Samples.init(samples_f32, .f32);
    var samples: u32 = 0;
    var compared: u64 = 0;
    while (try walk.next()) |one| {
        for (one.block_bytes, one.value_bytes) |block, value| {
            try std.testing.expectEqual(block, value);
            compared += 1;
        }
        samples += 1;
    }
    // `f32.bin` holds its two model samples and no synthetic one.
    try std.testing.expectEqual(sample.model_sample_count, samples);
    // A comparison loop that walked the samples but compared none of their bytes lands here on 0.
    try std.testing.expectEqual(f32_compared_pairs, compared);
}
```

