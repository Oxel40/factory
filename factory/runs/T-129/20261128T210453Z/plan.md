PLAN
## T-129: Comments in the golden test harness, part 2: fewer, and cite functions, not lines

## 1. Goal

Cut the comment volume of the three golden test files in their half of the task's file list by at
least a half, and leave no comment in them that cites reference code by line: each ported helper
carries one verified file-and-function citation, and every comment that narrated the code under it
is gone.

## 2. Assumptions

- The three files in `task.md` are `tests/golden/ops_test.zig`, `tests/golden/conv1d_test.zig` and
  `tests/golden/gdn_step_test.zig`; nothing else in the tree is touched, so the 107 `path:N`
  citations of the other twelve test files (T-116's and T-115's halves) stay for their own tasks.
- A `path:N` inside a string literal is data, not a comment: the needle tables that pin the
  generated `tests/golden/ops/README.md` keep their citations, because the acceptance check blanks
  string literals before counting (T-115's lesson).
- The file header comment blocks are comments, not doc comments on a declaration, so they are in
  the sweep's scope and are cut, not deleted whole.
- The task's "comment-only lines fall by at least half" counts the three listed files together:
  base 373, so 186 or fewer after. This plan lands 181.

## 3. Files

| File | Appendix | Action | comment-only base → after | total lines base → after |
|---|---|---|---|---|
| `tests/golden/ops_test.zig` | Appendix A | whole file | 165 → 65 | 590 → 490 |
| `tests/golden/conv1d_test.zig` | Appendix B | whole file | 82 → 40 | 687 → 645 |
| `tests/golden/gdn_step_test.zig` | Appendix C | whole file | 126 → 76 | 699 → 649 |

No other file changes: no `src/`, no `build.zig`, no fixture, no `tests/golden/ops/README.md`.

## 4. Design

No types, functions, constants or signatures change. Stripping every comment from each of the three
after-files reproduces the base file's code lines byte for byte (§7 item 3). What changes is prose:

1. **Citations.** The five comment citations in these files, and the bare-relative citations that
   sat next to them, are replaced by one file-and-function citation in the doc comment of the ported
   helper, or deleted where no declaration is ported. Verified names, grepped in the reference
   checkout before dictating them:
   - `conv1d_test.zig`: `Ported from ggml-cpu/ops.cpp, ggml_compute_forward_ssm_conv_f32.` --
     `grep -c 'ggml_compute_forward_ssm_conv_f32' ` of
     `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` is 3, the
     definition and its two call sites. The file's two comment citations of
     `ggml/src/ggml-cpu/ops.cpp:9741-9750` go; the one in the header of the file is replaced by the
     same function name in `dot4`'s doc comment.
   - `gdn_step_test.zig`: `The graph is ported from src/models/delta-net-base.cpp,
     `llm_build_delta_net_base::build_delta_net_autoregressive`, and its row sums from
     ggml-cpu/ops.cpp, `ggml_compute_forward_sum_rows_f32`.` in `rederive_case`'s doc comment --
     `build_delta_net_autoregressive` is declared in that tree's `src/models/models.h` and defined
     in `src/models/delta-net-base.cpp`; `ggml_compute_forward_sum_rows_f32` is in
     `ggml/src/ggml-cpu/ops.cpp`. The three comment citations of `delta-net-base.cpp:319`,
     `delta-net-base.cpp:339-345` and `ops.cpp:1483-1486`, and the bare `:358-361`, `:365-366` and
     `:319-321`, are gone: the step formulas they annotated stay as the expression text
     (`sum_rows(mul(mul(s, exp(g)), k))` and friends), which names the graph node without a number.
   - `ops_test.zig`: its three `path:N` occurrences are all inside string literals and stay.
2. **Narration deleted.** A comment that restates the declaration or the line under it goes with no
   replacement: the `@embedFile` note above the import, the four `@import` glosses, the `header()`
   glosses that repeat the four parameters, `// the row's own measure`, the four copies of
   `// 4 097, one past the bound`, the 12 `// case N: ...` restatements of the following assert in
   `conv1d_test.zig`, the `/// Units: none.` line that repeated the constant's own name, and the
   `/// Test helper: the `index`th f32 of the `case_index`th case's input section.` lines whose
   body is one line of code the name already says.
3. **Guard-order comments kept, shortened to one or two lines.** The tests that pin which of two
   adjacent guards answers first (`ops_test.zig`, `gdn_step_test.zig`) keep the sentence naming the
   order, because the assert below shows only the winner's error tag, not the guard above it. The
   ulp-bound rationale in `gdn_step_test.zig` keeps its measured worst (11 ulps in case 1's state
   section, 8 in case 0) because the asserts compare against a named constant.
4. **File headers** are cut to what a reader needs: what the file's bytes are, where they come from
   (the generator's path, no line numbers), and what this file checks that no other file checks.
   The cross-file ownership sentences that listed four other test files' designs are cut: those
   files carry their own doc comments.
5. **Nothing is reworded except where it is cut.** Every kept comment line in the after-files is a
   verbatim prefix or whole line of the base comment it sits in (visible in the appendices' diff),
   so no new claim is introduced and no base sentence is re-wrapped.

## 5. Template

This is a comment sweep, not new code: the implementer applies the three appendices, which are the
compiled scratch files. Structure to copy for any further trim: `tests/golden/rms_norm_test.zig` as
swept by T-115 -- a file header of six to eight lines, a doc comment per helper naming its purpose
and units, and at most one *why* comment per guard-order test.

## 6. Steps

1. `git rev-parse --short HEAD` at the task base; paste it into the report.
2. Apply Appendix A, B and C over the three files (whole-file replacement; the counts in §3).
3. `zig fmt --check tests/golden/ops_test.zig tests/golden/conv1d_test.zig
   tests/golden/gdn_step_test.zig` -> exit 0 (scratch: exit 0, nothing wrapped).
4. Run the two acceptance counts of §7 items 1-2 -> 0 citations, 181 comment-only lines.
5. Run §7 item 3 (comment strip == base code) -> all three files identical.
6. `zig build test` (exit 0) and `fitness/run.sh . "$TMPDIR/fit"` -> every gate passes as in §8.
7. Report: the two counts per file from §3, the tree `line_citations` before/after, and the exact
   commands of §7 with their output.

## 7. Tests

No test is added, renamed or reordered: the three files hold 14, 22 and 14 `test "..."` blocks in
both base and after, and the tree keeps `tests: 538` (see §8 `tests-never-shrink`). The checks
below are the ones the report pastes; all were run on the scratch copy that holds Appendices A-C.

1. No line-number citation in a comment, per file (the acceptance form, literals blanked first):
   `sed -E 's#"([^"\\]|\\.)*"#""#g' tests/golden/ops_test.zig | grep -E '//' | grep -cE
   '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'` -> `0`; likewise `conv1d_test.zig` (base `2`) and
   `gdn_step_test.zig` (base `3`). Scratch: `0`, `0`, `0`.
2. Comment-only lines: `grep -c '^[[:space:]]*//'` per file -> `65`, `40`, `76` (base `165`, `82`,
   `126`); the three sums `181` against base `373`, a fall of 192, more than half.
3. Comments changed, code did not: for each file
   `git show <base>:tests/golden/<f> | sed -E 's#[[:space:]]*//.*##' | grep . > a.txt` and the same
   `sed | grep .` on the after-file into `b.txt`, then `cmp a.txt b.txt` -> no output, exit 0 for
   all three (scratch: `CODE IDENTICAL` three times). This is the negative check: a deleted or
   edited statement fails here even though every gate in §8 still passes.
4. The needle literals survive item 3 by construction; the strings that pin the generated README are
   listed here so the implementer knows not to "clean" them: `ops_test.zig` keeps
   `rms_norm.bin:27-32`, `q4_0.bin:54`, `q4_K_65536.bin:11500-11505` inside `ops_table.zig`'s and
   this file's literals, `conv1d_test.zig` keeps `qwen4exp.cpp:920`,
   `ggml/src/ggml-cpu/ops.cpp:9741-9750`, `ops/conv1d.bin:26` and `ops/conv1d.bin:21` inside its
   README needles, and `gdn_step_test.zig` keeps `src/models/delta-net-base.cpp:295`,
   `delta-net-base.cpp:319`, `delta-net-base.cpp:339-345` inside `delta net graph nodes and shapes`
   and `the byte map, in the sentence the regenerated README prints`.
5. `zig fmt --check` on the three files -> exit 0; `awk 'length > 100'` on them -> no output
   (scratch: nothing printed).
6. The kept citation names exist in the reference tree, so the `symbols` gate keeps passing:
   `grep -rl ggml_compute_forward_ssm_conv_f32 /home/erik/Documents/gits/Strata/third_party/llama.cpp`
   , `grep -rl ggml_compute_forward_sum_rows_f32 .../ggml/src/ggml-cpu/ops.cpp` and
   `grep -rl build_delta_net_autoregressive .../src/models/models.h` each print a path (scratch).
7. `fitness/run.sh` `line_citations` metric: 122 at base -> 117 after (five comment citations, all
   comments, were removed: `ops_test.zig` 3 occurrences before and after, `conv1d_test.zig` 6 -> 4,
   `gdn_step_test.zig` 6 -> 3), and `files_with_line_citations` 15 -> 12.

## 8. Fitness

Base measured this session by `fitness/run.sh` on the task tree; after measured on the scratch copy
holding Appendices A-C (fit-after, §7).

| op | gate | base | after |
|---|---|---|---|
| build, tests, format | always | pass | pass (`tests: 538` unchanged) |
| style | `line-length <= 100` | 100 | 100 |
| style | `fn-lines <= 80` | 65 | 65 |
| tests | `tests-never-shrink` (only grows) | 538 | 538 |
| symbols | always | pass | pass -- the only new backtick names are the three reference functions of §4, each `grep -rl`-verified in the reference tree |
| citations | always | pass (`citations_bad: 0`) | pass |
| comment-ratio | `whole_tree` (falls) | 0.336 | 0.333 |
| line-citations | `falls` (report-only) | 122 | 117 |

The sweep cannot break a behavioural gate because no statement changes (§7 item 3), so `build`,
`tests`, `inspect`, `golden-regen` and `fuzz` behave as at base. The two risks are counts: a
`test "..."` name lost to a stray deletion would drop `tests` below 538 (guarded by §7 item 3), and
deleting a README needle literal would break `golden-regen`/`ops-needles` (guarded by the same
item, and listed in §7 item 4).

```fitness-prediction
{"files": 65, "functions": 406, "tests": 538, "loc": 27420, "fn_lines_max": 65, "line_length_max": 100, "asserts": 684, "assert_density": 2.11, "density_functions": 314, "recursive_fns": 0, "usize_count": 0, "todo_count": 0, "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "unreferenced_files": 0, "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "dependencies": 0, "inspect_real_ok": 1, "fuzz_ok": 1, "fuzz_edges": 868, "golden_regen_ok": 1, "citations_bad": 0, "symbols_bad": 1, "line_citations": 117, "comment_ratio": 0.333, "pub_undocumented": 20}
```

## 9. Out of scope

- Any file outside the three in §3. In particular `tests/golden/rms_norm_test.zig`,
  `swiglu_test.zig`, `matvec_test.zig`, `sample.zig`, `compare.zig`, `framing_test.zig`,
  `ops_table.zig`, `src/`, `bench/`, `build.zig`: leave them alone, citations and all.
- Any change to code: statements, expressions, identifiers, string literals, `test "..."` names,
  imports, `@embedFile` paths, fixtures, constants. §7 item 3 fails if one moves.
- Editing or deleting a `path:N` inside a string literal (the needle tables named in §7 item 4), or
  regenerating `tests/golden/ops/README.md` or any `.bin`.
- Rewording a kept comment: cut whole lines or whole clauses. Do not re-wrap a sentence to fit the
  column limit, and do not write a new sentence about what the code does.
- No mutation pass over the tree beyond what the implementer's prompt shows for the named files, and
  no run of the golden generators.

## Appendix A: `tests/golden/ops_test.zig` (whole file, 490 lines)

```zig
//! The golden CPU ops of `tests/golden/ops/`, one file per reference op of milestone M2, read
//! through the case framing of `sample.zig`: what each case declares, what its three sections
//! cost, and the byte ranges the generated file gives them. The op generators of
//! `tests/golden/gen/` build each case as a one-thread ggml graph and write ggml's answer, so
//! these tests pin the framing and the bytes rather than re-deriving the arithmetic. The bytes
//! come from `@embedFile` -- the table's and this file's -- so nothing here opens a file or
//! reads the model, and the case tables and comparison helpers those files share are in
//! `compare.zig`.
//!
//! `ops_table.zig` holds one row per op file of `tests/golden/ops/`: the file's name, the case
//! kind its cases declare, its bytes and the length they were measured at. The byte budget and
//! the generated README's own count of the set are read from that table, so a new golden file is
//! a row there and no edit here.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader and the walk over a file
const compare = @import("compare.zig"); // the case tables and the helpers an op test file shares
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const rms_norm_bin = compare.rms_norm_bin;
const matvec_bin = compare.matvec_bin;
const swiglu_bin = compare.swiglu_bin;
const files = compare.files;
const rms_norm_cases = compare.rms_norm_cases;
const matvec_cases = compare.matvec_cases;
const swiglu_cases = compare.swiglu_cases;
const f32_at = compare.f32_at;

const ops_readme = @embedFile("ops/README.md");

/// Size budget of the op goldens. Units: bytes, over the files of `tests/golden/ops/`
/// together. The files of the set are the rows of `ops_table.zig`.
const op_file_bytes_max: u64 = 4_194_304; // four mebibytes, an exclusive bound

comptime {
    // The fixtures, not the reader: every file of the set is within the budget on its
    // own, which is the invariant the budget over the whole set is built on.
    for (ops_table.entries) |item| assert(item.bytes.len < op_file_bytes_max);
    // One table row per case of each file, and the matvec file is the one at the case limit.
    assert(rms_norm_cases.len == 1);
    assert(matvec_cases.len == sample.case_count_max);
    assert(swiglu_cases.len == 1);
    // The widest case the two limits allow prices its operand `a` without the size
    // table refusing it: 65 536 elements of q4_K is 256 whole blocks, 36 864 bytes.
    const widest_elements: u64 = sample.case_vector_elements_max * sample.case_row_count_max;
    assert((quant.row_bytes(.q4_k, widest_elements) catch 0) == 36_864);
}

/// Test helper: one case header as the generator writes it, four little-endian `u32` and nothing
/// else. Sixteen bytes is enough for every guard that fires before a length is derived.
fn header(type_id: u32, vector_elements: u32, row_count: u32, output_values: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], type_id, .little);
    std.mem.writeInt(u32, bytes[4..8], vector_elements, .little);
    std.mem.writeInt(u32, bytes[8..12], row_count, .little);
    std.mem.writeInt(u32, bytes[12..16], output_values, .little);
    return bytes;
}

/// Test helper: the first case of `bytes`, thrown away. The walk is the only public way into the
/// reader, so a refusal test hands `init` its buffer and asks the first `next` what it answers.
fn first_case(bytes: []const u8, expected: ?TensorType) !void {
    var walk = try sample.Cases.init(bytes, expected);
    _ = try walk.next();
}

/// Test helper: the whole walk of `bytes`, thrown away, so a limit test can ask what it answers.
fn drain(bytes: []const u8, expected: ?TensorType) !void {
    var walk = try sample.Cases.init(bytes, expected);
    while (try walk.next()) |_| {}
}

/// Test helper: whether `total` bytes of op goldens fit the budget above. Units: bytes.
fn fits_budget(total: u64) bool {
    return total < op_file_bytes_max;
}

/// Test helper: how many times `needle` occurs in `haystack`.
fn count(haystack: []const u8, needle: []const u8) u32 {
    assert(needle.len > 0); // an empty needle would count every position
    var found: u32 = 0;
    var rest: []const u8 = haystack;
    while (std.mem.indexOf(u8, rest, needle)) |hit| {
        found += 1;
        rest = rest[hit + needle.len ..];
    }
    return found;
}

test "every case is framed as its op and shaped as its header says" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var index: u32 = 0;
        var position: u64 = 0;
        while (try walk.next()) |got| {
            const want = file.cases[index];
            index += 1;
            try std.testing.expectEqual(want.kind, got.tensor_type);
            try std.testing.expectEqual(want.vector_elements, got.vector_elements);
            try std.testing.expectEqual(want.row_count, got.row_count);
            try std.testing.expectEqual(want.output_values, got.output_values);
            try std.testing.expectEqual(want.tensor_bytes, got.tensor_bytes);
            const consumed: u64 = sample.case_header_bytes + got.tensor_bytes + got.vector_bytes +
                got.output_bytes;
            try std.testing.expectEqual(want.range.first_byte, position);
            try std.testing.expectEqual(want.range.last_byte, position + consumed);
            const output_start: u64 = position + sample.case_header_bytes + got.tensor_bytes +
                got.vector_bytes;
            assert(output_start + got.output_bytes == want.range.last_byte);
            position += consumed;
        }
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
        try std.testing.expectEqual(index, walk.walked);
    }
}

test "the op files fit their budget and each holds what its name says" {
    const counts = [_]u32{ 1, 5, 1 };
    for (files, counts) |file, case_count| {
        try std.testing.expectEqual(file.file_bytes, file.bytes.len); // the table's own measure
        try std.testing.expectEqual(case_count, @as(u32, @intCast(file.cases.len)));
        assert(file.bytes.len > 0); // an empty file would hold no op at all
    }
    // The files of the second framing are not in the `files` table above.
    for (ops_table.entries) |item| {
        try std.testing.expectEqual(item.file_bytes, item.bytes.len); // the row's own measure
        assert(item.bytes.len > 0);
    }
    // The generated document records the count and byte total of the set its own
    // generators wrote, summed by `run.sh` from the files it has just written.
    try std.testing.expect(std.mem.indexOf(u8, ops_readme, ops_table.total_sentence) != null);
    assert(fits_budget(ops_table.total_bytes)); // the files of the set, against their budget
    // The budget on both sides of its own exclusive bound, four mebibytes.
    assert(fits_budget(4_194_303)); // one byte under four mebibytes fits
    assert(!fits_budget(4_194_304)); // and four whole mebibytes do not
    try std.testing.expectEqual(sample.case_count_max, counts[1]);
    const rms = &rms_norm_cases[0];
    try std.testing.expectEqual(
        sample.case_header_bytes + rms.tensor_bytes + rms.vector_elements * 4 +
            rms.output_values * 4,
        rms.range.last_byte - rms.range.first_byte,
    );
}

test "a case that declares a type its file does not hold is refused" {
    // An F16 case where `rms_norm.bin` names F32, in a buffer of the header's 16 bytes.
    try std.testing.expectError(
        error.TypeMismatch,
        first_case(&header(1, 2_560, 1, 2_560), .f32),
    );
    // Id 2 is q4_0, a ggml id outside the thirteen the product knows.
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560), .f32),
    );
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(2, 2_560, 1, 2_560), null),
    );
    try std.testing.expectError(
        error.UnsupportedTensorType,
        first_case(&header(0xFFFF_FFFF, 2_560, 1, 2_560), null),
    );
    // The type check sits above the empty check: no elements and an F16 id still answers by type.
    try std.testing.expectError(error.TypeMismatch, first_case(&header(1, 0, 1, 0), .f32));
    // A format the table knows in a file that names none: q8_0 is not a matvec case.
    var q8: [12_980]u8 = undefined;
    @memcpy(q8[0..16], &header(8, 2_560, 1, 1));
    var walk = try sample.Cases.init(&q8, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 2_720); // 2 560 elements of q8_0: 80 blocks of 34 bytes
    assert(walk.rest.len == 0);
}

test "a case header field used as a section length is refused" {
    // The whole of `rms_norm.bin` with its output section one value longer.
    var rms: [30_736]u8 = undefined;
    @memcpy(&rms, rms_norm_bin);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // One value shorter, with every byte of the file still there: the case reads, and
    // the walk refuses the four bytes left over.
    std.mem.writeInt(u32, rms[12..16], 2_559, .little);
    var short = try sample.Cases.init(&rms, .f32);
    const one = try short.next();
    assert(one != null);
    assert(one.?.output_bytes == 2_559 * sample.f32_bytes_per_element);
    assert(short.rest.len == 4); // four bytes of a section the header no longer claims
    try std.testing.expectError(error.TruncatedCase, short.next());
    // One element wider, so all three sections grow.
    std.mem.writeInt(u32, rms[4..8], 2_561, .little);
    std.mem.writeInt(u32, rms[12..16], 2_561, .little);
    try std.testing.expectError(error.TruncatedCase, first_case(&rms, .f32));
    // A q4_K case one whole q4_K block wider than the first matvec case.
    var wide_a: [33_424]u8 = undefined;
    @memcpy(&wide_a, matvec_bin[0..33_424]);
    @memcpy(wide_a[0..16], &header(12, 2_816, 16, 32));
    try std.testing.expectError(error.TruncatedCase, first_case(&wide_a, null));
    // One row more than the RMSNorm case declares, in a buffer one byte short of it.
    var rows: [40_976]u8 = undefined;
    @memcpy(rows[0..16], &header(0, 2_560, 2, 2_560));
    try std.testing.expectError(error.TruncatedCase, first_case(rows[0 .. 40_976 - 1], .f32));
    try first_case(&rows, .f32);
}

test "the tensor length comes from the size table applied to both counts" {
    // 2 555 elements x 16 rows is not a whole number of q4_K blocks.
    try std.testing.expectError(
        error.NotBlockAligned,
        first_case(&header(12, 2_555, 16, 32), null),
    );
    // 128 elements x 2 rows is 256 elements, one whole q4_K block: the product of the
    // two counts is what is sized.
    var narrow: [1_168]u8 = undefined;
    @memcpy(narrow[0..16], &header(30, 128, 2, 32));
    try std.testing.expectError(error.TruncatedCase, first_case(narrow[0 .. 1_168 - 1], null));
    var walk = try sample.Cases.init(&narrow, null);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.tensor_bytes == 512); // 256 elements of bf16, priced by the table
    assert(one.?.vector_bytes == 512); // 128 elements, f32
    assert(one.?.output_bytes == 128); // 32 values, f32
    assert(walk.rest.len == 0); // the buffer is exactly that case
    // The same counts as a q4_K case, where 256 elements is 144 bytes rather than 512.
    var q4: [800]u8 = undefined;
    @memcpy(q4[0..16], &header(12, 128, 2, 32));
    var q4_walk = try sample.Cases.init(&q4, null);
    const q4_case = try q4_walk.next();
    assert(q4_case != null);
    assert(q4_case.?.tensor_bytes == 144);
    assert(q4_walk.rest.len == 0);
}

test "a case header that is truncated or declares an empty section is refused" {
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. sample.case_header_bytes - 1], .f32),
    );
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 1, 2_560), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 0, 2_560), .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 2_560, 1, 0), .f32));
    // No elements *and* seventeen rows: the empty guard sits above the limit guards.
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 17, 0), .f32));
    // An empty field paired with an element count past its own bound: still an empty
    // case, because the empty guard sits above the element limit.
    const past_elements = sample.case_vector_elements_max + 1; // 4 097, one past the bound
    const no_rows_past = header(0, past_elements, 0, 1);
    const no_output_past = header(0, past_elements, 1, 0);
    try std.testing.expectError(error.EmptyCase, first_case(&no_rows_past, .f32));
    try std.testing.expectError(error.EmptyCase, first_case(&no_output_past, .f32));
    const past_output = sample.case_output_values_max + 1; // 4 097, one past the value bound
    try std.testing.expectError(error.EmptyCase, first_case(&header(0, 0, 1, past_output), .f32));
    try std.testing.expectError(error.TruncatedCase, sample.Cases.init("", .f32));
}

test "a declared element or row count over the limit is refused before it is priced" {
    const past_elements = sample.case_vector_elements_max + 1;
    const past_rows = sample.case_row_count_max + 1;
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, 1_000_000_000, 1, 1), .f32),
    );
    // A billion rows with seventeen elements: the row limit answers.
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 17, 1_000_000_000, 1), .f32),
    );
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, 1), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 2_560, past_rows, 1), .f32),
    );
    // Both counts past their bound: the element guard sits above the row guard.
    const both_past = header(0, past_elements, past_rows, 1);
    try std.testing.expectError(error.TooManyElements, first_case(&both_past, .f32));
    // A case at each limit exactly is refused by nothing: `>` and not `>=` on both.
    var wide: [16 + 16_384 + 16_384 + 4]u8 = undefined;
    @memcpy(wide[0..16], &header(0, sample.case_vector_elements_max, 1, 1));
    var walk = try sample.Cases.init(&wide, .f32);
    const at_max = try walk.next();
    assert(at_max != null);
    assert(at_max.?.tensor_bytes == 16_384);
    assert(at_max.?.vector_bytes == 16_384);
}

test "a declared output value count over the limit is refused before it is priced" {
    const past_output = sample.case_output_values_max + 1;
    // Sixteen bytes hold only the header, so the guard further down that requires the
    // whole case in hand would answer `TruncatedCase` if no limit refused first.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(&header(0, 1, 1, past_output), .f32),
    );
    // The same header in a buffer long enough for the whole case it declares.
    var over: [16_412]u8 = undefined;
    @memcpy(over[0..16], &header(0, 1, 1, past_output));
    try std.testing.expectError(error.TooManyOutputValues, first_case(&over, .f32));
    // One byte less trips the output limit and the whole-case guard at once: the
    // limit sits above the guard on `consumed > bytes.len`.
    try std.testing.expectError(
        error.TooManyOutputValues,
        first_case(over[0 .. 16_412 - 1], .f32),
    );
    // The bound exactly is refused by nothing: 4 096 values cost 16 384 bytes.
    var at: [16_408]u8 = undefined;
    @memcpy(at[0..16], &header(0, 1, 1, sample.case_output_values_max));
    var walk = try sample.Cases.init(&at, .f32);
    const one = try walk.next();
    assert(one != null);
    assert(one.?.output_bytes == 16_384); // 4 096 values at four bytes each
    assert(walk.rest.len == 0); // and the buffer is exactly that case
    // The two count guards sit above this one: past the element bound and past the
    // output bound answers `TooManyElements`; past the row bound, `TooManyRows`.
    const past_elements = sample.case_vector_elements_max + 1;
    const past_rows = sample.case_row_count_max + 1;
    try std.testing.expectError(
        error.TooManyElements,
        first_case(&header(0, past_elements, 1, past_output), .f32),
    );
    try std.testing.expectError(
        error.TooManyRows,
        first_case(&header(0, 1, past_rows, past_output), .f32),
    );
}

test "more cases than the limit are refused, not walked to their end" {
    // `matvec.bin` plus its own first case again: six well-formed cases, five allowed.
    const six = matvec_bin ++ matvec_bin[0..33_424];
    assert(six.len == 263_264); // five cases of the file plus its first case again
    try std.testing.expectError(error.CasesCountTooLarge, drain(six, null));
    try std.testing.expectError(error.CasesCountTooLarge, drain(matvec_bin ++ matvec_bin, null));
    // Five cases are allowed: a guard that fired one case earlier would stop here.
    var walk = try sample.Cases.init(matvec_bin, null);
    var handed: u32 = 0;
    while (try walk.next()) |_| handed += 1;
    try std.testing.expectEqual(sample.case_count_max, handed);
}

test "the cases of a file cover it exactly, and a cut file is refused" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var covered: u64 = 0;
        var before: u64 = file.bytes.len;
        while (try walk.next()) |one| {
            const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
                one.output_bytes;
            assert(consumed == before - walk.rest.len); // one case at a time, no overlap
            covered += consumed;
            before = walk.rest.len;
        }
        try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the cases cover the file
        try std.testing.expectEqual(file.bytes.len, covered); // and every byte of it is a case
    }
    // The last 128 bytes of `matvec.bin` are its bf16 case's output section.
    var cut = try sample.Cases.init(matvec_bin[0..229_712], null);
    var read: u32 = 0;
    while (read < sample.case_count_max) : (read += 1) {
        const one = cut.next() catch |err| {
            assert(err == error.TruncatedCase); // the fifth case is the one that is cut
            break;
        };
        assert(one != null);
    }
    try std.testing.expectEqual(@as(u32, 4), read); // four cases read before the refusal
    try std.testing.expectError(
        error.TruncatedCase,
        first_case(rms_norm_bin[0 .. 30_736 - 1], .f32),
    );
}

test "every output value of every case of the case framing is finite" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var position: u64 = 0;
        while (try walk.next()) |one| {
            const output_start: u64 = position + sample.case_header_bytes + one.tensor_bytes +
                one.vector_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            var index: u32 = 0;
            while (index < one.output_values) : (index += 1) {
                const value = f32_at(output, index * sample.f32_bytes_per_element);
                assert(!std.math.isNan(value)); // ggml wrote a number, not a NaN
                assert(!std.math.isInf(value)); // and a finite one, at that
            }
            position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
                one.output_bytes;
        }
    }
}

test "the output sections of the op goldens are pinned bit for bit" {
    for (files) |file| {
        var walk = try sample.Cases.init(file.bytes, file.kind);
        var index: u32 = 0;
        var position: u64 = 0;
        while (try walk.next()) |one| {
            const output_start: u64 = position + sample.case_header_bytes + one.tensor_bytes +
                one.vector_bytes;
            const output: []const u8 = file.bytes[output_start..][0..one.output_bytes];
            const want: u64 = file.cases[index].output_checksum;
            try std.testing.expectEqual(want, sample.checksum(output));
            index += 1;
            position = file.cases[index - 1].range.last_byte;
        }
        try std.testing.expectEqual(@as(u32, @intCast(file.cases.len)), index);
    }
}

test "the op golden files are pinned bit for bit" {
    for (files) |file| {
        try std.testing.expectEqual(file.checksum, sample.checksum(file.bytes));
    }
    assert(sample.checksum(rms_norm_bin) != sample.checksum(swiglu_bin));
    assert(sample.checksum(swiglu_bin) != sample.checksum(matvec_bin));
}

test "the README names the tensors, the metadata and the ggml build the run recorded" {
    const named = [_][]const u8{
        "blk.0.hc_attn_norm.weight", // the RMSNorm weight
        "blk.0.attn_gate.weight", // the q4_K matvec rows
        "blk.0.attn_qkv.weight", // the q6_K matvec rows
        "blk.17.ffn_gate_exps.weight", // the iq3_s matvec rows
        "blk.0.ffn_up_shexp.weight", // the iq4_xs matvec rows
        "blk.0.ffn_gate_inp.weight", // the bf16 matvec rows
        "general.architecture", // the key that names the two widths
        "general.name", // the key that names the model
        "qwen4exp.embedding_length", // the width the matvec and RMSNorm cases declare
        "qwen4exp.expert_feed_forward_length", // the width the SwiGLU case declares
        "qwen4exp.attention.layer_norm_rms_epsilon", // the key the epsilon comes from
        "qwen4exp.rope.dimension_count", // the width of the rope rotation
        "qwen4exp.rope.dimension_sections", // the section widths of the position operand
        "qwen4exp.attention.head_count_kv", // the head count of the key case
        "qwen4exp.attention.key_length", // the elements per head of both rope cases
        "qwen4exp.context_length", // the original context the rope call is given
        "qwen4exp.rope.freq_base", // the base of the rope frequencies
        "GGML_ROPE_TYPE_IMROPE", // the rope type this architecture is given
        "ggml_rope_multi", // the op whose node made the rope bytes
        "qwen4exp.cpp:822", // the model's own call of that op
        "src/models/qwen4exp.cpp:824)", // the line that passes `n_rot` to it
        "ggml_v_expf` (ggml-cpu/vec.h:1278-1306)", // the overload that made these words
        "_mm_sub_ps(z, _mm_mul_ps(x, y))", // how its MADD128/NMADD128 expand with no `__FMA__`
        "another polynomial: `_mm512_scalef_ps` (:1190)", // the `__m512` pair scales
        "Hyper-connections", // the heading of that file's own README section
        "qwen4exp.ssm.conv_kernel", // the width the conv cases declare
        "0x4C6165644F664C65", // the seed of the input generator
        "Strata commit:", // which ggml made these bytes
    };
    for (named) |name| {
        try std.testing.expect(std.mem.indexOf(u8, ops_readme, name) != null);
    }
    for (ops_table.entries) |item| {
        try std.testing.expect(std.mem.indexOf(u8, ops_readme, item.file) != null);
    }
    // The order `run.sh` appends the nine programs' ten stdouts in is a fact about
    // these bytes: the Cases rows, then the accuracy block, then the second framing.
    const swiglu_row = std.mem.indexOf(u8, ops_readme, "| swiglu.bin | swiglu |") orelse
        return error.TestUnexpectedResult; // the last row of the Cases table
    const accuracy = std.mem.indexOf(u8, ops_readme, "## Matvec accuracy") orelse
        return error.TestUnexpectedResult; // the block `matvec --accuracy` prints
    const rope_section = std.mem.indexOf(u8, ops_readme, "## mRoPE (the second op framing)") orelse
        return error.TestUnexpectedResult; // the first second-framing section
    const step_section = std.mem.indexOf(
        u8,
        ops_readme,
        "## DeltaNet recurrent step (the second framing's fourth case kind)",
    ) orelse return error.TestUnexpectedResult; // the fourth second-framing section
    const attn_section = std.mem.indexOf(
        u8,
        ops_readme,
        "## Dense attention (the second framing's fifth case kind)",
    ) orelse return error.TestUnexpectedResult; // the fifth second-framing section
    const hc_section = std.mem.indexOf(
        u8,
        ops_readme,
        "## Hyper-connections (the second framing's sixth case kind)",
    ) orelse return error.TestUnexpectedResult; // the sixth second-framing section
    assert(swiglu_row < accuracy and accuracy < rope_section); // the order the file reads
    // Each section follows the one the program before it appended.
    assert(rope_section < step_section and step_section < attn_section);
    assert(attn_section < hc_section);
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "unknown"));
    try std.testing.expectEqual(@as(u32, 0), count(ops_readme, "not found"));
}
```

## Appendix B: `tests/golden/conv1d_test.zig` (whole file, 645 lines)

```zig
//! The golden bytes of one head of the DeltaNet causal conv1d, `ops/conv1d.bin`: the window, the
//! kernel rows and the output of `ggml_ssm_conv` with a kernel of 4 taps, for the first 128 of the
//! model's 10 240 conv channels, the kernel read from the model tensor `blk.0.ssm_conv1d.weight`.
//! A case's input section holds the state before and the new token column, its output section what
//! the conv wrote, and the state after is the window's last three columns of every channel. Four
//! of its tests hand the same two cases to `src/ops/conv1d.zig` and compare its 128 outputs and the
//! state it leaves with that record.
const std = @import("std");
const sample = @import("sample.zig");
const compare = @import("compare.zig"); // the unwritten-slot pattern an op output starts at
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`
const assert = std.debug.assert;
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const conv1d_bin: []const u8 = ops_table.bytes_of("conv1d.bin");

/// The case kind of `tests/golden/ops/conv1d.bin`, read from the table of `ops_table.zig`;
/// `sample.zig` compares it with the header word it reads. Units: none.
const op_id_conv1d: u32 = ops_table.op_id_of("conv1d.bin");
const readme: []const u8 = @embedFile("ops/README.md");

const case_bytes: u64 = 4_624; // one case: 16 + 512 * 4 + 512 * 4 + 128 * 4
const window_bytes: u64 = 2_048; // 512 window values, channel fastest, oldest column first
const kernel_bytes: u64 = 2_048; // 512 kernel values: taps 0..3 of channels 0..127
const output_bytes: u64 = 512; // 128 output values, one per channel
const window_values: u64 = 512;
const channel_count: u64 = 128;
const taps: u64 = 4;
const state_columns: u64 = 3;
const state_values: u64 = 384; // state_columns columns of every one of 128 channels

comptime {
    assert(conv1d_bin.len == 9_248);
    assert(conv1d_bin.len == 2 * case_bytes); // the framing's two cases
    assert(case_bytes == sample.op_header_bytes + window_bytes + kernel_bytes + output_bytes);
    assert(window_bytes == window_values * sample.f32_bytes_per_element);
    assert(kernel_bytes == window_values * sample.f32_bytes_per_element);
    assert(output_bytes == channel_count * sample.f32_bytes_per_element);
    assert(state_values == channel_count * state_columns); // the state the op is handed
    // The taps the op is handed are what the case's own counts price: 512 over 128.
    assert(taps == sample.op_aux_count_max / channel_count);
}

/// Test helper: the little-endian `u32` bits of f32 word `index` of `bytes`.
fn word(bytes: []const u8, index: u64) u32 {
    assert((index + 1) * sample.f32_bytes_per_element <= bytes.len); // the word is in the section
    return std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
}

/// Test helper: the f32 that word holds.
fn value(bytes: []const u8, index: u64) f32 {
    return @bitCast(word(bytes, index));
}

/// Test helper: one section of case `number`, its length as the header prices it.
fn section(number: u64, offset: u64, length: u64) []const u8 {
    assert(number * case_bytes + offset + length <= conv1d_bin.len); // the range is in the file
    return conv1d_bin[number * case_bytes + offset ..][0..length];
}

/// Test helper: the four bytes of window element `element + offset` of case 1.
fn bytes_at(element: u64, offset: u64) []const u8 {
    const window: []const u8 = section(1, 16, window_bytes);
    const at = (element + offset) * sample.f32_bytes_per_element;
    assert(at + sample.f32_bytes_per_element <= window.len); // the element is in the section
    return window[at..][0..sample.f32_bytes_per_element];
}

/// Test helper: the words of `bytes` as f32 values, in the file's order.
fn fill(bytes: []const u8, out: []f32) void {
    assert(out.len * 4 == bytes.len); // the values are the bytes, nothing dropped
    for (0..out.len) |i| out[i] = value(bytes, i);
}

/// Test helper: ggml's f32 dot for the token in window `column` of one channel, summing
/// taps 0..3 in tap order with `float sumf = 0.0f`. Ported from ggml-cpu/ops.cpp,
/// `ggml_compute_forward_ssm_conv_f32`. The window is `columns` columns wide and channel
/// fastest, the kernel is `taps` values per channel.
fn conv_dot(
    window: []const f32,
    columns: u64,
    channel: u64,
    column: u64,
    kernel: []const f32,
) f32 {
    assert(column + 1 >= taps); // the conv reads back `taps` columns, so the window starts at 3
    assert((channel + 1) * columns <= window.len); // the channel's columns are in the window
    assert((channel + 1) * taps <= kernel.len); // the channel's taps are in the kernel
    var sum: f32 = 0;
    for (0..taps) |tap| {
        sum += window[channel * columns + (column + 1 - taps) + tap] * kernel[channel * taps + tap];
    }
    return sum;
}

/// Test helper: a case header of the second framing.
fn case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8 {
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], op_id, .little);
    std.mem.writeInt(u32, head[4..8], elements, .little);
    std.mem.writeInt(u32, head[8..12], aux, .little);
    std.mem.writeInt(u32, head[12..16], outputs, .little);
    return head;
}

/// Test helper: walk `bytes` to the end, refusing what the framing refuses.
fn drain(bytes: []const u8) !void {
    var walk = try sample.OpCases.init(bytes, op_id_conv1d);
    while (try walk.next()) |_| {}
}

/// Test helper: the split of a case's window that `src/ops/conv1d.zig` takes: channel `j`'s four
/// words at `4 * j .. 4 * j + 3` go to `state` as its three oldest columns, at `3 * j .. 3 * j + 2`
/// oldest first, and to `token[j]` as its newest.
fn split(window: []const f32, state: []f32, token: []f32) void {
    assert(window.len == window_values); // the record's window: four columns of 128 channels
    assert(@as(u64, state.len) == state_values); // three columns per channel, oldest first
    assert(@as(u64, token.len) == channel_count); // and one new token value per channel
    for (0..channel_count) |channel| {
        for (0..state_columns) |column| {
            state[channel * state_columns + column] = window[channel * taps + column];
        }
        token[channel] = window[channel * taps + state_columns]; // the new token is column 3
    }
}

/// Test helper: the word the output section of case `number` holds for `channel`.
fn recorded(number: u64, channel: u64) u32 {
    return word(section(number, 16 + window_bytes + kernel_bytes, output_bytes), channel);
}

/// An f32 that no sum of these cases can produce: every window, kernel and output value of both
/// cases is a small finite number, so a slot of an op's output still holding it was never written.
const unwritten = compare.unwritten;

const file_checksum: u64 = 13_650_197_201_117_584_110;
const window_checksum = [2]u64{ 16_782_419_956_829_631_402, 8_218_953_438_121_201_527 };
const kernel_checksum: u64 = 6_803_928_865_741_964_098;
const output_checksum = [2]u64{ 5_708_269_636_534_343_588, 9_263_239_116_064_635_126 };

test "the two conv cases are framed as their header says and sit where the byte map says" {
    var walk = try sample.OpCases.init(conv1d_bin, op_id_conv1d);
    for (0..2) |number| {
        const got = (try walk.next()) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(op_id_conv1d, got.op_id);
        try std.testing.expectEqual(@as(u32, 512), got.element_count);
        try std.testing.expectEqual(@as(u32, 512), got.aux_count);
        try std.testing.expectEqual(@as(u32, 128), got.output_count);
        try std.testing.expectEqual(window_bytes, got.input.len);
        try std.testing.expectEqual(kernel_bytes, got.aux.len);
        try std.testing.expectEqual(output_bytes, got.output.len);
        try std.testing.expectEqual(section(number, 16, window_bytes).ptr, got.input.ptr);
        const left: u64 = conv1d_bin.len - (number + 1) * case_bytes;
        try std.testing.expectEqual(left, walk.rest.len);
    }
    try std.testing.expectEqual(@as(?sample.OpCase, null), try walk.next());
    try std.testing.expectEqual(@as(u32, 2), sample.op_case_count);
}

test "the file's bytes are the ones its checksums record" {
    try std.testing.expectEqual(file_checksum, sample.checksum(conv1d_bin));
    for (0..2) |number| {
        const window: []const u8 = section(number, 16, window_bytes);
        const rows: []const u8 = section(number, 16 + window_bytes, kernel_bytes);
        const output: []const u8 = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        try std.testing.expectEqual(window_checksum[number], sample.checksum(window));
        try std.testing.expectEqual(kernel_checksum, sample.checksum(rows));
        try std.testing.expectEqual(output_checksum[number], sample.checksum(output));
    }
}

test "case 0 starts from a zero state and every channel's token is its window's last column" {
    var stateless: u64 = 0;
    var blank_token: u64 = 0;
    for (0..window_values) |i| {
        if (i % taps < state_columns) {
            if (word(section(0, 16, window_bytes), i) != 0) stateless += 1;
        } else if (word(section(0, 16, window_bytes), i) == 0) blank_token += 1;
    }
    try std.testing.expectEqual(@as(u64, 0), stateless); // 384 state words, all zero bits
    try std.testing.expectEqual(@as(u64, 0), blank_token); // 128 drawn tokens, none zero
    const want = [4][4]u32{
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f6a331e }, // case 0, channel 0
        .{ 0x00000000, 0x00000000, 0x00000000, 0x3f3d82a8 }, // case 0, channel 127
        .{ 0xbec19669, 0x3f041f6c, 0xbf6ba2b2, 0xbf188d52 }, // case 1, channel 0
        .{ 0xbe59c68c, 0xbf4f5200, 0x3f74e1ad, 0x3ea9f9b7 }, // case 1, channel 127
    };
    for (want, 0..) |words, i| {
        const which: u64 = i / 2;
        const base: u64 = if (i % 2 == 0) 0 else window_values - taps;
        const window = section(which, 16, window_bytes);
        for (0..taps) |tap| try std.testing.expectEqual(words[tap], word(window, base + tap));
    }
}

test "both cases convolve the same kernel rows and they are the model's" {
    const first = section(0, 16 + window_bytes, kernel_bytes);
    const second = section(1, 16 + window_bytes, kernel_bytes);
    try std.testing.expectEqual(kernel_checksum, sample.checksum(first));
    try std.testing.expectEqual(kernel_checksum, sample.checksum(second));
    try std.testing.expectEqualSlices(u8, first, second); // the same 512 kernel values
    var zero: u64 = 0;
    var blank: u64 = 0;
    for (0..window_values) |i| {
        if (word(first, i) & 0x007f_ffff == 0) zero += 1;
        if (word(first, i) == 0) blank += 1;
    }
    try std.testing.expectEqual(@as(u64, 5), zero);
    try std.testing.expectEqual(@as(u64, 0), blank);
    const want = [2][4]u32{
        .{ 0x3b1a0000, 0xbb3c0000, 0xbd300000, 0xbc710000 },
        .{ 0xbc060000, 0xbca50000, 0xbd000000, 0x3ce00000 },
    };
    for (want, 0..) |w, i| {
        const base: u64 = if (i == 0) 0 else window_values - taps;
        for (0..taps) |tap| try std.testing.expectEqual(w[tap], word(first, base + tap));
    }
}

test "the recorded output is the f32 dot of the four window columns that end at the token" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel);
        const out = section(number, 16 + window_bytes + kernel_bytes, output_bytes);
        var forward: u64 = 0;
        var backward: u64 = 0;
        for (0..channel_count) |channel| {
            const got_bits: u32 = @bitCast(conv_dot(&window, taps, channel, 3, &kernel));
            if (word(out, channel) == got_bits) {
                forward += 1;
            }
            var reversed: f32 = 0;
            for (0..taps) |tap| {
                reversed += window[channel * taps + 3 - tap] * kernel[channel * taps + tap];
            }
            const back_bits: u32 = @bitCast(reversed);
            if (word(out, channel) == back_bits) backward += 1;
        }
        try std.testing.expectEqual(@as(u64, channel_count), forward); // oldest column first
        try std.testing.expectEqual(@as(u64, 0), backward); // the tap order moves every output
    }
}

test "the zero-state case multiplies its token by the kernel's last tap" {
    const window = section(0, 16, window_bytes);
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var last_tap: u64 = 0;
    var first_tap: u64 = 0;
    for (0..channel_count) |channel| {
        const token = value(window, channel * taps + 3);
        const last_bits: u32 = @bitCast(token * value(kernel, channel * taps + 3));
        if (word(out, channel) == last_bits) last_tap += 1;
        const first_bits: u32 = @bitCast(token * value(kernel, channel * taps));
        if (word(out, channel) == first_bits) first_tap += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), last_tap); // the token is column 3 of 0..3
    try std.testing.expectEqual(@as(u64, 0), first_tap); // the other taps multiply zero
}

test "changing a value after the current token leaves the recorded output unchanged" {
    const kernel = section(0, 16 + window_bytes, kernel_bytes);
    const out0 = section(0, 16 + window_bytes + kernel_bytes, output_bytes);
    var window: [window_values]f32 = undefined;
    fill(section(0, 16, window_bytes), &window);
    var kernel_values: [window_values]f32 = undefined;
    fill(kernel, &kernel_values);
    // The same window with one more column per channel, after the recorded token's.
    const columns: u64 = taps + 1;
    var extended: [channel_count * 5]f32 = undefined;
    for (0..channel_count) |channel| {
        for (0..taps) |column| {
            extended[channel * columns + column] = window[channel * taps + column];
        }
    }
    var futures = [2][channel_count]f32{ undefined, undefined };
    for (0..channel_count) |channel| {
        futures[0][channel] = value(section(1, 16, window_bytes), channel * taps + 3);
        futures[1][channel] = 1.0e30;
    }
    for (futures) |future| {
        for (0..channel_count) |channel| extended[channel * columns + taps] = future[channel];
        var same: u64 = 0;
        var next_differs: u64 = 0;
        for (0..channel_count) |channel| {
            const held: u32 = @bitCast(conv_dot(&extended, columns, channel, 3, &kernel_values));
            const later: u32 = @bitCast(conv_dot(&extended, columns, channel, 4, &kernel_values));
            if (word(out0, channel) == held) same += 1;
            if (word(out0, channel) != later) next_differs += 1;
        }
        try std.testing.expectEqual(@as(u64, channel_count), same);
        try std.testing.expectEqual(@as(u64, channel_count), next_differs);
    }
    var drawn: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &drawn);
    var kernel1: [window_values]f32 = undefined;
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel1);
    const out1 = section(1, 16 + window_bytes + kernel_bytes, output_bytes);
    var dropped: u64 = 0;
    var tokenless: u64 = 0;
    for (0..channel_count) |channel| {
        var sum: f32 = 0;
        for (1..taps) |tap| sum += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        const part_bits: u32 = @bitCast(sum);
        if (word(out1, channel) != part_bits) dropped += 1;
        var state: f32 = 0;
        for (0..state_columns) |tap| {
            state += drawn[channel * taps + tap] * kernel1[channel * taps + tap];
        }
        const state_bits: u32 = @bitCast(state);
        if (word(out1, channel) != state_bits) tokenless += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), dropped); // the oldest column counts
    try std.testing.expectEqual(@as(u64, channel_count), tokenless); // the token's column too
}

test "the state after is the window's last three columns and not its first three" {
    var window: [window_values]f32 = undefined;
    var kernel: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &window);
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel);
    const zero_state = section(0, 16, window_bytes);
    var newest_last: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        const blank = word(zero_state, base) == 0 and word(zero_state, base + 1) == 0 and
            word(zero_state, base + 2) == 0;
        if (blank and word(zero_state, base + 3) != 0) newest_last += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), newest_last);
    var tail_moves: u64 = 0;
    var tail_bytes: u64 = 0;
    for (0..channel_count) |channel| {
        const base = channel * taps;
        var next_from_tail: f32 = 0;
        var next_from_head: f32 = 0;
        for (0..state_columns) |column| {
            next_from_tail += window[base + 1 + column] * kernel[base + column];
            next_from_head += window[base + column] * kernel[base + column];
        }
        next_from_tail += 1.0 * kernel[base + 3];
        next_from_head += 1.0 * kernel[base + 3];
        const tail_bits: u32 = @bitCast(next_from_tail);
        const head_bits: u32 = @bitCast(next_from_head);
        if (tail_bits != head_bits) tail_moves += 1;
        if (!std.mem.eql(u8, bytes_at(base, 1), bytes_at(base, 0))) tail_bytes += 1;
    }
    try std.testing.expectEqual(@as(u64, channel_count), tail_moves);
    try std.testing.expectEqual(@as(u64, channel_count), tail_bytes);
}

test "the op writes every output the two cases record, bit for bit" {
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel_values);
        split(&window, &state, &token);
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        // Every one of the 128 slots written: the record holds no word with the unwritten bits, so
        // a slot the op left alone would show up in the count below instead of matching by luck.
        var moved: u64 = 0;
        for (0..channel_count) |channel| {
            if (recorded(number, channel) != @as(u32, @bitCast(made[channel]))) moved += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), moved); // 128 channels, every bit equal
    }
}

test "the state the op leaves is every channel's window without its oldest column" {
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    var head_zero: u64 = 0; // case 0 only: its state came in as all-zero words
    var tail_is_token: u64 = 0;
    for (0..2) |number| {
        const window_here = section(number, 16, window_bytes);
        fill(window_here, &window);
        fill(section(number, 16 + window_bytes, kernel_bytes), &kernel_values);
        split(&window, &state, &token);
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        var kept: u64 = 0;
        for (0..channel_count) |channel| {
            for (0..state_columns) |column| {
                const left = @as(u32, @bitCast(state[channel * state_columns + column]));
                if (left == word(window_here, channel * taps + 1 + column)) kept += 1;
            }
        }
        try std.testing.expectEqual(@as(u64, state_values), kept); // 384 columns, all of them
        if (number == 0) {
            for (0..channel_count) |channel| {
                const oldest = @as(u32, @bitCast(state[channel * state_columns]));
                const middle = @as(u32, @bitCast(state[channel * state_columns + 1]));
                const newest = @as(u32, @bitCast(state[channel * state_columns + 2]));
                if (oldest == 0 and middle == 0) head_zero += 1;
                if (newest == word(window_here, channel * taps + 3) and newest != 0) {
                    tail_is_token += 1;
                }
            }
        }
    }
    try std.testing.expectEqual(@as(u64, channel_count), head_zero);
    try std.testing.expectEqual(@as(u64, channel_count), tail_is_token);
}

test "a state read one column late answers nothing the record holds" {
    // The other reading of the same input section: channel j's state taken as columns
    // 1 to 3, the token's own column included and the oldest column dropped.
    var window: [window_values]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    fill(section(1, 16, window_bytes), &window);
    fill(section(1, 16 + window_bytes, kernel_bytes), &kernel_values);
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    for (0..channel_count) |channel| {
        for (0..state_columns) |column| {
            state[channel * state_columns + column] = window[channel * taps + 1 + column];
        }
        token[channel] = window[channel * taps + 3];
    }
    var made: [channel_count]f32 = @splat(unwritten);
    try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
    var agreed: u64 = 0;
    for (0..channel_count) |channel| {
        if (recorded(1, channel) == @as(u32, @bitCast(made[channel]))) agreed += 1;
    }
    try std.testing.expectEqual(@as(u64, 0), agreed);
}

test "a kernel row read in the other tap order answers nothing the record holds" {
    // Both cases with every channel's four taps reversed: the window keeps its order,
    // so the oldest column is multiplied by what was tap 3 and the token by tap 0.
    var window: [window_values]f32 = undefined;
    var state: [state_values]f32 = undefined;
    var token: [channel_count]f32 = undefined;
    var kernel_values: [window_values]f32 = undefined;
    for (0..2) |number| {
        fill(section(number, 16, window_bytes), &window);
        split(&window, &state, &token);
        const rows = section(number, 16 + window_bytes, kernel_bytes);
        for (0..window_values) |element| {
            const channel: u64 = element / taps;
            const tap: u64 = element % taps;
            kernel_values[channel * taps + tap] = value(rows, channel * taps + (taps - 1 - tap));
        }
        var made: [channel_count]f32 = @splat(unwritten);
        try ops.conv1d(made[0..], state[0..], token[0..], kernel_values[0..], @intCast(taps));
        var agreed: u64 = 0;
        for (0..channel_count) |channel| {
            if (recorded(number, channel) == @as(u32, @bitCast(made[channel]))) agreed += 1;
        }
        try std.testing.expectEqual(@as(u64, 0), agreed);
    }
}

test "a case header shorter than its 16 bytes is refused" {
    for ([_]u64{ 1, 15 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
}

test "a case that names an op this framing does not define is refused" {
    const foreign = case_header(sample.op_id_mrope, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&foreign, op_id_conv1d),
    );
    const outside = case_header(op_id_conv1d + 1, 512, 512, 128);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&outside, op_id_conv1d),
    );
    var room: [case_bytes]u8 = undefined;
    @memset(&room, 0x5c); // three sections; no guard reads their bytes
    room[0..16].* = foreign;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    room[0..16].* = outside;
    try std.testing.expectError(error.UnknownOp, drain(&room));
    var reversed: [case_bytes]u8 = undefined;
    @memcpy(reversed[0..16], conv1d_bin[0..16]);
    std.mem.writeInt(u32, reversed[0..4], 0x0200_0000, .little); // `2` written far-end first
    assert(conv1d_bin[0] == 2); // the id byte sits at the near end of the field
    assert(reversed[3] == 2); // and at the far end here, which reads as 0x0200_0000
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&reversed, op_id_conv1d),
    );
    try std.testing.expectError(error.UnknownOp, drain(&reversed));
    var other = try sample.OpCases.init(conv1d_bin, sample.op_id_mrope);
    try std.testing.expectError(error.UnknownOp, other.next());
}

test "the conv id is read as the little-endian number it is" {
    try std.testing.expectEqual(op_id_conv1d, std.mem.readInt(u32, conv1d_bin[0..4], .little));
    const magic = [4]u8{ 0x02, 0x00, 0x00, 0x00 };
    try std.testing.expectEqualSlices(u8, &magic, conv1d_bin[0..4]);
    var head: [16]u8 = undefined;
    @memcpy(&head, conv1d_bin[0..16]);
    std.mem.writeInt(u32, head[0..4], 33_554_432, .little); // the same bytes read big-endian
    try std.testing.expectError(error.UnknownOp, sample.read_op_case(&head, op_id_conv1d));
}

test "a case with an empty section is refused" {
    const blanks = [3][3]u32{ .{ 0, 512, 128 }, .{ 512, 0, 128 }, .{ 512, 512, 0 } };
    for (blanks) |counts| {
        const head = case_header(op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            error.EmptyOpCase,
            sample.read_op_case(&head, op_id_conv1d),
        );
        try std.testing.expectError(error.EmptyOpCase, drain(&head));
    }
}

test "a count over its named maximum is refused before it sizes anything" {
    const over = [3][3]u32{ .{ 99_585, 512, 128 }, .{ 512, 513, 128 }, .{ 512, 512, 99_073 } };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, TooManyOpOutputValues };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.TooManyOpOutputValues,
    };
    for (over, 0..) |counts, i| {
        const head = case_header(op_id_conv1d, counts[0], counts[1], counts[2]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "a header that trips two guards answers the guard that comes first" {
    const pairs = [3][4]u32{
        .{ op_id_conv1d, 99_585, 513, 128 },
        .{ op_id_conv1d, 512, 513, 99_073 },
        .{ op_id_conv1d, 99_585, 0, 128 },
    };
    const refused = error{ TooManyOpElements, TooManyOpAuxValues, EmptyOpCase };
    const errors = [_]refused{
        error.TooManyOpElements,
        error.TooManyOpAuxValues,
        error.EmptyOpCase,
    };
    for (pairs, 0..) |fields, i| {
        const head = case_header(fields[0], fields[1], fields[2], fields[3]);
        try std.testing.expectError(
            errors[i],
            sample.read_op_case(&head, op_id_conv1d),
        );
        try std.testing.expectError(errors[i], drain(&head));
    }
}

test "the aux limit prices 512 values and refuses the 513th" {
    var at_limit: [case_bytes]u8 = undefined;
    @memcpy(at_limit[0..16], &case_header(op_id_conv1d, 512, 512, 128));
    @memset(at_limit[16..], 0x5c); // three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&at_limit, op_id_conv1d);
    const got = (try walk.next()) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 2_048), got.aux.len); // 512 values priced before a slice
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    // The 513th value, in a 16-byte header: 2 052 bytes this buffer does not hold, so a limit guard
    // below the total length guard would answer `TruncatedOpCase`, and a limit of 513 reads it.
    const one_past = case_header(op_id_conv1d, 512, 513, 128);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        sample.read_op_case(&one_past, op_id_conv1d),
    );
}

test "a file cut inside a case is refused" {
    for ([_]u64{ 16, 20, 4_623 }) |length| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(conv1d_bin[0..length], op_id_conv1d),
        );
        try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..length]));
    }
    const got = try sample.read_op_case(conv1d_bin[0..6_000], op_id_conv1d);
    try std.testing.expectEqual(@as(u64, 6_000 - case_bytes), got.rest.len);
    try std.testing.expectError(error.TruncatedOpCase, drain(conv1d_bin[0..6_000]));
    var padded: [conv1d_bin.len + 1]u8 = undefined;
    @memcpy(padded[0..conv1d_bin.len], conv1d_bin);
    padded[conv1d_bin.len] = 0; // one byte no case claims, so the walk refuses it
    try std.testing.expectError(error.TruncatedOpCase, drain(&padded));
}

test "the file holds two cases and a third is refused, not walked" {
    var three: [3 * case_bytes]u8 = undefined;
    @memcpy(three[0..conv1d_bin.len], conv1d_bin);
    @memcpy(three[conv1d_bin.len..], section(0, 0, case_bytes));
    var walk = try sample.OpCases.init(&three, op_id_conv1d);
    var walked: u32 = 0;
    while (try walk.next()) |_| walked += 1;
    try std.testing.expectEqual(@as(u32, 3), walked); // `op_case_count_max` values, and it reads
    var doubled: [2 * conv1d_bin.len]u8 = undefined;
    @memcpy(doubled[0..conv1d_bin.len], conv1d_bin);
    @memcpy(doubled[conv1d_bin.len..], conv1d_bin);
    try std.testing.expectError(error.OpCaseCountTooLarge, drain(&doubled));
}

test "the README names the sources and every parameter the case is built from" {
    const needles = [_][]const u8{
        "conv1d.bin",                                                   "ggml_ssm_conv",
        "build_conv_state_at",                                          "blk.0.ssm_conv1d.weight",
        "qwen4exp.cpp:920",                                             "qwen4exp.ssm.conv_kernel",
        "qwen4exp.ssm.state_size",                                      "qwen4exp.ssm.group_count",
        "qwen4exp.ssm.time_step_rank",                                  "qwen4exp.ssm.inner_size",
        "src/models/qwen4exp.cpp:911",                                  "ggml/src/ggml.c:5666",
        "ggml/src/ggml-cpu/ops.cpp:9741-9750",                          "ggml_silu",
        // The case header this generator writes, as the file's bytes hold it: the first section
        // names the whole 4-column window, not one head's column.
        "element_count, aux_count, output_count} = {2, 512, 512, 128}",
    };
    // The rest of the paragraph's generated numbers: the three section counts, the
    // window's channel and column counts, the state's own columns, and the table row.
    const numbers = [_][]const u8{
        "section holds the 512 values of the window ggml read",
        "the second the 512 kernel values of",
        "the third the 128 values ggml wrote",
        "four columns of `128` channels,",
        "the state's `3` columns",
        "| conv1d.bin | ssm_conv | `128` | `4` | `512` | `512` | `f32` |",
    };
    inline for (.{ needles, numbers }) |list| {
        for (list) |needle| {
            if (std.mem.indexOf(u8, readme, needle) == null) {
                std.debug.print("the README does not name {s}\n", .{needle});
                return error.TestUnexpectedResult;
            }
        }
    }
}
```

## Appendix C: `tests/golden/gdn_step_test.zig` (whole file, 649 lines)

```zig
//! The DeltaNet recurrent step of `tests/golden/ops/gdn_step.bin`, the fourth case kind of the
//! second op framing: two cases of one token of the autoregressive gated delta rule of one layer,
//! `q` and `k` at the model's head size after its L2 norm, `v`, a log decay `g`, a sigmoid `beta`
//! and a starting state, and what the step writes: `o` and the state after it. The bytes come from
//! `tests/golden/gen/gdn_step.c`, which builds the plain ggml graph of
//! `llm_build_delta_net_base::build_delta_net_autoregressive` and computes it on one thread.
//!
//! Three things are checked here and nowhere else: the framing of a case this wide (it sits
//! exactly at `sample.op_element_count_max` and `sample.op_output_count_max`), which recorded key
//! head each recorded value head reads, and the step itself, re-derived in f32 and compared per
//! element against a named ulp bound.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const sample = @import("sample.zig");
const compare = @import("compare.zig"); // the ulp harness the golden op test files share
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`
const ulp_difference = compare.ulp_difference; // the three the shared harness holds
const worst_ulp_difference = compare.worst_ulp_difference;
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const gdn_step_bin: []const u8 = ops_table.bytes_of("gdn_step.bin");
const ops_readme: []const u8 = @embedFile("ops/README.md");

/// The case kind of `tests/golden/ops/gdn_step.bin`, read from the table of `ops_table.zig`.
/// Units: none.
const gdn_op_id: u32 = ops_table.op_id_of("gdn_step.bin");
/// Elements of one head, `qwen4exp.ssm.state_size`. Units: elements.
const head_size: u32 = 128;
/// Key heads the file records, the smallest count with a neighbour pair. Units: heads.
const key_heads: u32 = 2;
/// Value heads the file records, three per key head. Units: heads.
const value_heads: u32 = 6;
/// Elements of one key-head operand: `q`, and `k`. Units: elements.
const key_elements: u32 = key_heads * head_size; // 256
/// Elements of `v`. Units: elements.
const v_elements: u32 = value_heads * head_size; // 768
/// Elements of one value head's state block. Units: elements.
const state_block_elements: u32 = head_size * head_size; // 16 384
/// Elements of both state sections. Units: elements.
const state_elements: u32 = value_heads * state_block_elements; // 98 304
/// Elements of the input section: q, k, v and the starting state. Units: elements.
const input_elements: u32 = 2 * key_elements + v_elements + state_elements; // 99 584
/// Values of the aux section: g then beta. Units: values.
const aux_elements: u32 = 2 * value_heads; // 12
/// Values of the output section: o and the state after the step. Units: values.
const output_elements: u32 = v_elements + state_elements; // 99 072
/// Input element offset of the starting state. Units: elements.
const state_at: u32 = 2 * key_elements + v_elements; // 1280
/// Output element offset of the state after the step. Units: elements.
const state_out_at: u32 = v_elements; // 768
/// Bytes of one case: the header and the three sections. Units: bytes.
const case_bytes: u64 = 16 + (input_elements + aux_elements + output_elements) * 4; // 794 688
/// The step scale the reference graph multiplies `q` by, `1/sqrt(head_size)`. Units: none.
const step_scale: f32 = 0.08838834764831845;
/// Widest f32 difference the re-derived step may have from the recorded one. Units: ulps.
/// It is the worst the two cases measure, reached by case 1 in its state section.
const gdn_ulp_max: u32 = 4_096;
/// FNV-1a of the whole file, read off the generated bytes.
const file_checksum: u64 = 1_611_768_748_236_928_866;

/// One case of the file, measured from the generated bytes.
const Case = struct {
    range: compare.CaseRange,
    input_checksum: u64,
    aux_checksum: u64,
    output_checksum: u64,
};

/// The two cases in file order: the zero starting state, then the drawn one.
const cases = [_]Case{
    .{
        .range = .{ .first_byte = 0, .last_byte = 794_688 },
        .input_checksum = 4_347_292_151_835_290_458,
        .aux_checksum = 17_477_501_570_045_302_309,
        .output_checksum = 17_454_572_458_904_762_286,
    },
    .{
        .range = .{ .first_byte = 794_688, .last_byte = 1_589_376 },
        .input_checksum = 1_023_390_746_090_915_823,
        .aux_checksum = 15_315_034_086_238_217_227,
        .output_checksum = 17_256_858_895_895_098_954,
    },
};

comptime {
    // The fixture, not the reader: a file that is not the one this table describes would
    // make every range and checksum below agree with the wrong bytes.
    assert(gdn_step_bin.len == 1_589_376);
    assert(cases.len == sample.op_case_count);
    assert(compare.cover_of(&cases, gdn_step_bin.len) == .ok);
    assert(input_elements == sample.op_element_count_max);
    assert(output_elements == sample.op_output_count_max);
    assert(aux_elements < sample.op_aux_count_max);
    assert(key_elements == 256);
    assert(key_elements > head_size); // the second `q` head starts inside the input section
    assert(2 * key_elements == 512);
    assert(v_elements < state_at); // `v` ends before the starting state begins
    assert(state_at < input_elements);
    assert(input_elements == state_at + state_elements);
    assert(v_elements < state_out_at + state_elements);
    assert(output_elements == state_out_at + state_elements);
    assert(cases[0].range.last_byte == case_bytes);
    assert(case_bytes * cases.len == gdn_step_bin.len);
    assert(cases[0].input_checksum != cases[1].input_checksum);
    assert(cases[0].output_checksum != cases[1].output_checksum);
}

/// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
fn at(section: []const u8, index: u32) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
}

fn input_at(case_index: u32, index: u32) f32 {
    assert(index < input_elements); // the input section, not the aux section next to it
    return at(gdn_step_bin[cases[case_index].range.first_byte + 16 ..], index);
}

/// Test helper: the `index`th f32 of the `case_index`th case's aux section, `g` first.
fn aux_at(case_index: u32, index: u32) f32 {
    assert(index < aux_elements); // the aux section, not the output section next to it
    return at(gdn_step_bin[cases[case_index].range.first_byte + 16 + input_elements * 4 ..], index);
}

fn output_at(case_index: u32, index: u32) f32 {
    assert(index < output_elements);
    return at(output_section(case_index), index);
}

/// Test helper: the step of one value head, re-derived in f32 from the operands the
/// file holds. The graph is ported from src/models/delta-net-base.cpp,
/// `llm_build_delta_net_base::build_delta_net_autoregressive`, and its row sums from
/// ggml-cpu/ops.cpp, `ggml_compute_forward_sum_rows_f32`. `key_of` says which recorded
/// key head the value head reads, which is the mapping under test; `o_out` and
/// `state_out` are written in the file's own element order.
fn rederive_head(
    case_index: u32,
    head: u32,
    key_of: u32,
    o_out: []f32,
    state_out: []f32,
) void {
    assert(o_out.len == head_size);
    assert(state_out.len == state_block_elements);
    const decay = @exp(aux_at(case_index, head));
    const beta = aux_at(case_index, value_heads + head);
    const q_base = key_of * head_size;
    const k_base = key_elements + key_of * head_size;
    assert(q_base < key_elements and k_base < 2 * key_elements); // inside `q`, and inside `k`
    const v_base = 2 * key_elements + head * head_size;
    const state_base = state_at + head * state_block_elements;
    var sums: [head_size]f32 = undefined;
    // `sum_rows(mul(mul(s, exp(g)), k))`: the decay is its own tensor, and the sum runs
    // over dimension 0 of the state, so `column` indexes dimension 1 and `row` the other.
    for (0..head_size) |c| {
        const column: u32 = @intCast(c); // the readers above take a u32 element index
        var total: f32 = 0;
        for (0..head_size) |r| {
            const row: u32 = @intCast(r);
            const decayed = input_at(case_index, state_base + row + column * head_size) * decay;
            total += decayed * input_at(case_index, k_base + row);
        }
        sums[column] = (input_at(case_index, v_base + column) - total) * beta;
    }
    // `add(s, mul(repeat(k), transpose(d)))`, then `sum_rows(mul(s, q))`.
    for (0..head_size) |c| {
        const column: u32 = @intCast(c); // the readers above take a u32 element index
        var total: f32 = 0;
        for (0..head_size) |r| {
            const row: u32 = @intCast(r);
            const decayed = input_at(case_index, state_base + row + column * head_size) * decay;
            const cell = decayed + input_at(case_index, k_base + row) * sums[column];
            state_out[row + column * head_size] = cell;
            total += cell * (input_at(case_index, q_base + row) * step_scale);
        }
        o_out[column] = total;
    }
}

/// Test helper: one case's whole output section, `o` and the state after the step, in
/// the file's own element order. `made` is written in place.
fn rederive_case(case_index: u32, key_of: fn (u32) u32, made: []f32) void {
    assert(made.len == output_elements);
    assert(key_of(0) < key_heads and key_of(value_heads - 1) < key_heads); // a recorded head
    var state_out: [state_block_elements]f32 = undefined;
    for (0..value_heads) |h| {
        const head: u32 = @intCast(h); // the readers above take a u32 head index
        var o_out: [head_size]f32 = undefined;
        rederive_head(case_index, head, key_of(head), &o_out, &state_out);
        const state_first = v_elements + head * state_block_elements;
        @memcpy(made[head * head_size ..][0..head_size], &o_out);
        @memcpy(made[state_first..][0..state_block_elements], &state_out);
    }
}

/// Test helper: the two key-head selectors the mapping test compares: the one the file records,
/// and the one that swaps each pair of neighbours.
fn key_head_recorded(head: u32) u32 {
    assert(head < value_heads); // a recorded value head of this file
    return head % key_heads;
}

/// Test helper: the output section of the `case_index`th case, as the bytes the file holds.
fn output_section(case_index: u32) []const u8 {
    const first = cases[case_index].range.first_byte + 16 + (input_elements + aux_elements) * 4;
    assert(first + output_elements * 4 <= gdn_step_bin.len); // the section lies inside the file
    return gdn_step_bin[first .. first + output_elements * 4];
}

test "the second framing's fourth kind walks two cases that cover the file exactly" {
    var walk = try sample.OpCases.init(gdn_step_bin, gdn_op_id);
    for (0..cases.len) |index| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(gdn_op_id, found.op_id);
        try expectEqual(input_elements, found.element_count);
        try expectEqual(aux_elements, found.aux_count);
        try expectEqual(output_elements, found.output_count);
        try expectEqual(@as(u64, input_elements * 4), found.input_bytes);
        try expectEqual(@as(u64, aux_elements * 4), found.aux_bytes);
        try expectEqual(@as(u64, output_elements * 4), found.output_bytes);
        assert(found.input.len == input_elements * 4);
        assert(found.aux.len == aux_elements * 4);
        assert(found.output.len == output_elements * 4);
        const first = cases[index].range.first_byte + 16;
        assert(first == found.input.ptr - gdn_step_bin.ptr);
        const aux_first = first + input_elements * 4;
        assert(aux_first == found.aux.ptr - gdn_step_bin.ptr);
        const out_first = aux_first + aux_elements * 4;
        assert(out_first == found.output.ptr - gdn_step_bin.ptr);
        assert(first < aux_first and aux_first < out_first); // the three sections do not overlap
    }
    assert(try walk.next() == null); // the two cases cover the file, so the walk is done
    // A file cut inside a case is refused rather than read short, and neither reads a
    // second case.
    try expectError(error.TruncatedOpCase, walk_all(gdn_step_bin[0 .. case_bytes * 2 - 1], 1));
    const cut_input = gdn_step_bin[0 .. 16 + input_elements * 4 - 1];
    try expectError(error.TruncatedOpCase, walk_all(cut_input, 0));
    try expectError(
        error.TruncatedOpCase,
        walk_all(gdn_step_bin[0 .. 16 + (input_elements + aux_elements) * 4 - 1], 0),
    );
}

/// Test helper: `sample.OpCases` over `bytes`, refusing without reading a case, after
/// reading `read` whole ones. A walk that read a case and then refused is different.
fn walk_all(bytes: []const u8, read: u32) !void {
    assert(bytes.len >= 16); // long enough to hold a header at all
    var counter: u32 = 0;
    var walker = try sample.OpCases.init(bytes, gdn_op_id);
    while (try walker.next() != null) : (counter += 1) {}
    try expectEqual(read, counter);
}

test "the two cases' bytes carry the checksums the run measured" {
    try expectEqual(file_checksum, sample.checksum(gdn_step_bin));
    var walk = try sample.OpCases.init(gdn_step_bin, gdn_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(expect_case.input_checksum, sample.checksum(found.input));
        try expectEqual(expect_case.aux_checksum, sample.checksum(found.aux));
        try expectEqual(expect_case.output_checksum, sample.checksum(found.output));
    }
    assert(try walk.next() == null);
    assert(cases[0].aux_checksum != cases[1].aux_checksum);
}

test "case 0's starting state is all zeros and case 1's is drawn" {
    // The operand that makes the state update move: a step that left its state alone would copy
    // zeros into the output section and pass on nothing.
    for (0..value_heads) |h| {
        const head: u32 = @intCast(h); // the readers of this file take a u32 element index
        var non_zero: u32 = 0;
        for (0..state_block_elements) |column| {
            const element: u32 = @intCast(column);
            if (input_at(0, state_at + head * state_block_elements + element) != 0) non_zero += 1;
        }
        try expectEqual(@as(u32, 0), non_zero);
    }
    for (0..value_heads) |h| {
        const head: u32 = @intCast(h); // the readers of this file take a u32 element index
        var non_zero: u32 = 0;
        for (0..state_block_elements) |column| {
            const element: u32 = @intCast(column);
            if (input_at(1, state_at + head * state_block_elements + element) != 0) non_zero += 1;
        }
        assert(non_zero > state_block_elements / 2); // a drawn block is not all zeros
    }
    for (0..value_heads) |h| {
        const head: u32 = @intCast(h); // the readers of this file take a u32 element index
        var non_zero: u32 = 0;
        for (0..state_block_elements) |column| {
            const element: u32 = @intCast(column);
            const made = output_at(0, state_out_at + head * state_block_elements + element);
            if (made != 0) non_zero += 1;
        }
        assert(non_zero > 0);
    }
}

test "the recorded q and k heads are unit length and v's are not" {
    for ([_]u32{ 0, 1 }) |case_index| {
        for ([_]u32{ 0, 1 }) |head| {
            for ([_]u32{ 0, 1 }) |which| {
                const base = which * key_elements + head * head_size;
                var sum: f32 = 0;
                for (0..head_size) |element| {
                    const value = input_at(case_index, @intCast(base + element));
                    sum += value * value;
                }
                assert(@abs(sum - 1) <= 0.000015); // 1.0 within 2^-16, the L2 norm's own slack
            }
        }
        var v_sum: f32 = 0;
        for (0..head_size) |element| {
            const value = input_at(case_index, @intCast(2 * key_elements + element));
            v_sum += value * value;
        }
        assert(v_sum > 100); // `v` is drawn in (-8, 8), never normalised
    }
}

test "both gates lie in the ranges the README records" {
    for ([_]u32{ 0, 1 }) |case_index| {
        for (0..value_heads) |h| {
            const head: u32 = @intCast(h); // the readers of this file take a u32 head index
            assert(value_heads + head < aux_elements); // beta's offset stays inside the aux section
            const gate = aux_at(case_index, head);
            const beta = aux_at(case_index, value_heads + head);
            assert(gate <= 0 and gate > -4); // a log decay, drawn over -u/256 with u < 1024
            assert(gate * 256 == @floor(gate * 256)); // and on that lattice exactly
            const decay = @exp(gate);
            assert(decay > 0 and decay <= 1); // so exp of it never grows the state
            assert(decay > 0.018315); // and never below exp(-4), the gate's own floor
            assert(beta >= 0 and beta < 1); // the range a sigmoid's output lies in
            assert(beta * 2048 == @floor(beta * 2048));
            assert(decay != 1 or gate == 0); // `exp` is monotone, so a factor of 1 means g = 0
        }
    }
}

test "the step re-derived in f32 matches the recorded o and state within gdn_ulp_max" {
    // The measured worst of each case, over the whole output section.
    const measured_ulp = [_]u32{ 8, 4_096 };
    const measured_index = [_]u32{ 202, 80_049 };
    const measured_differing = [_]u32{ 645, 20_918 };
    var made: [output_elements]f32 = undefined;
    var measured_worst: u32 = 0;
    for (0..cases.len) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        rederive_case(case_index, key_head_recorded, &made);
        const report = worst_ulp_difference(&made, output_section(case_index));
        if (report.worst_ulp > measured_worst) measured_worst = report.worst_ulp;
        std.debug.print("gdn_step case {d}: {d} of {d} elements differ, worst {d} ulps at {d}\n", .{
            case_index,
            report.differing_elements,
            output_elements,
            report.worst_ulp,
            report.worst_index,
        });
        assert(report.worst_ulp <= gdn_ulp_max); // inside the bound this file names
        assert(report.differing_elements > 0); // the bound is about a real set of roundings
        try expectEqual(measured_ulp[case_index], report.worst_ulp);
        try expectEqual(measured_index[case_index], report.worst_index);
        try expectEqual(measured_differing[case_index], report.differing_elements);
    }
    // The bound is that worst itself and not a round number padded above it: one ulp wider and
    // every `<= gdn_ulp_max` above still passes, so this is what says where the bound sits.
    assert(gdn_ulp_max == measured_worst);
}

test "value head h reads recorded key head h mod 2, and a swapped pair moves the output" {
    // The mapping the file's own bytes show, as a table of literals: value heads 1, 3 and 5 read
    // recorded key head 1 and heads 0, 2 and 4 read key head 0.
    const key_head_of = [_]u32{ 0, 1, 0, 1, 0, 1 };
    assert(key_head_of.len == value_heads); // the table covers every recorded value head
    for (0..value_heads) |head| {
        try expectEqual(key_head_of[head], key_head_recorded(@intCast(head)));
    }
    for ([_]u32{ 0, 1 }) |case_index| {
        for (0..value_heads) |h| {
            const head: u32 = @intCast(h); // the helpers of this file take a u32 head index
            var kept: [head_size]f32 = undefined;
            var swapped: [head_size]f32 = undefined;
            var state_kept: [state_block_elements]f32 = undefined;
            var state_swapped: [state_block_elements]f32 = undefined;
            rederive_head(case_index, head, key_head_of[head], &kept, &state_kept);
            rederive_head(case_index, head, (head + 1) % key_heads, &swapped, &state_swapped);
            var worst: u32 = 0;
            for (0..head_size) |c| {
                const column: u32 = @intCast(c); // the readers of this file take a u32 index
                const golden = output_at(case_index, head * head_size + column);
                worst = @max(worst, ulp_difference(kept[column], golden));
            }
            assert(worst <= gdn_ulp_max); // the recorded mapping reproduces this head
            var apart: u32 = 0;
            for (0..head_size) |column| {
                apart = @max(apart, ulp_difference(kept[column], swapped[column]));
            }
            assert(apart > gdn_ulp_max); // the other key head is a different step, not a rounding
            var state_worst: u32 = 0;
            var state_swap_apart: u32 = 0;
            for (0..state_block_elements) |e| {
                const element: u32 = @intCast(e); // the readers of this file take a u32 index
                const golden = output_at(case_index, state_out_at + head * state_block_elements +
                    element);
                state_worst = @max(state_worst, ulp_difference(state_kept[element], golden));
                state_swap_apart = @max(state_swap_apart, ulp_difference(
                    state_kept[element],
                    state_swapped[element],
                ));
            }
            assert(state_worst <= gdn_ulp_max); // the recorded mapping reproduces this state block
            assert(state_swap_apart > gdn_ulp_max); // and the other key head would move it
        }
    }
}

test "a case of another kind is refused at both entry points" {
    const header = gdn_step_bin[0..16];
    var other: [16]u8 = undefined;
    other[0..4].* = gdn_step_bin[0..4].*;
    other[4..16].* = gdn_step_bin[4..16].*;
    std.mem.writeInt(u32, other[0..4], 2, .little); // the conv1d kind, in a step file
    assert(std.mem.readInt(u32, other[0..4], .little) == 2); // the forged id is the one written
    try expectError(error.UnknownOp, sample.read_op_case(&other, gdn_op_id));
    var walk = try sample.OpCases.init(&other, gdn_op_id);
    try expectError(error.UnknownOp, walk.next());
    try expectError(error.TruncatedOpCase, sample.read_op_case(header, gdn_op_id));
}

test "an empty case of this kind is refused at both entry points" {
    const empty = header_bytes(gdn_op_id, 0, 0, 0);
    try expectError(error.EmptyOpCase, sample.read_op_case(&empty, gdn_op_id));
    var walk = try sample.OpCases.init(&empty, gdn_op_id);
    try expectError(error.EmptyOpCase, walk.next());
    // Empty and over-large at once: the empty case is the one that is refused.
    const empty_and_past = header_bytes(gdn_op_id, 99_585, 0, 99_072);
    try expectError(error.EmptyOpCase, sample.read_op_case(&empty_and_past, gdn_op_id));
    // An over-large element count and an empty aux section: elements are priced first.
    const past_and_empty_aux = header_bytes(gdn_op_id, 1, 0, 1);
    try expectError(error.EmptyOpCase, sample.read_op_case(&past_and_empty_aux, gdn_op_id));
}

test "the two raised count limits refuse one value more and accept the bound" {
    const past_elements = header_bytes(gdn_op_id, 99_585, aux_elements, output_elements);
    try expectError(error.TooManyOpElements, sample.read_op_case(&past_elements, gdn_op_id));
    const past_outputs = header_bytes(gdn_op_id, input_elements, aux_elements, 99_073);
    try expectError(error.TooManyOpOutputValues, sample.read_op_case(&past_outputs, gdn_op_id));
    const past_aux = header_bytes(gdn_op_id, input_elements, 513, output_elements);
    try expectError(error.TooManyOpAuxValues, sample.read_op_case(&past_aux, gdn_op_id));
    {
        var walk = try sample.OpCases.init(&past_elements, gdn_op_id);
        try expectError(error.TooManyOpElements, walk.next());
    }
    {
        var walk = try sample.OpCases.init(&past_outputs, gdn_op_id);
        try expectError(error.TooManyOpOutputValues, walk.next());
    }
    {
        var walk = try sample.OpCases.init(&past_aux, gdn_op_id);
        try expectError(error.TooManyOpAuxValues, walk.next());
    }
    const at_the_bound = header_bytes(gdn_op_id, 99_584, aux_elements, 99_072);
    assert(std.mem.readInt(u32, at_the_bound[4..8], .little) == 99_584); // the count it claims
    try expectError(error.TruncatedOpCase, sample.read_op_case(&at_the_bound, gdn_op_id));
    var walk = try sample.OpCases.init(&at_the_bound, gdn_op_id);
    try expectError(error.TruncatedOpCase, walk.next());
}

test "the three count guards keep their order at the new limits" {
    // Each header trips two guards and answers the earlier one's error.
    const elements_before_aux = header_bytes(gdn_op_id, 99_585, 513, output_elements);
    try expectError(error.TooManyOpElements, sample.read_op_case(&elements_before_aux, gdn_op_id));
    const over_both = header_bytes(gdn_op_id, 99_585, aux_elements, 99_073);
    try expectError(error.TooManyOpElements, sample.read_op_case(&over_both, gdn_op_id));
    const aux_before_output = header_bytes(gdn_op_id, 1, 513, 99_073);
    try expectError(error.TooManyOpAuxValues, sample.read_op_case(&aux_before_output, gdn_op_id));
    var walk = try sample.OpCases.init(&aux_before_output, gdn_op_id);
    try expectError(error.TooManyOpAuxValues, walk.next());
    const output_before_truncation = header_bytes(gdn_op_id, 1, 12, 99_073);
    try expectError(
        error.TooManyOpOutputValues,
        sample.read_op_case(&output_before_truncation, gdn_op_id),
    );
}

test "the README section names the step, its source lines and the head mapping" {
    const named = [_][]const u8{
        "gdn_step.bin", // the file this test reads
        "## DeltaNet recurrent step (the second framing's fourth case kind)",
        "src/models/delta-net-base.cpp:289-371", // the graph the bytes come from
        "build_delta_net_fused", // the op the golden deliberately does not use
        "qwen4exp.ssm.state_size", // the head size, from the model's own metadata
        "qwen4exp.ssm.group_count", // the key-head count
        "qwen4exp.ssm.time_step_rank", // the value-head count
        "src/models/qwen4exp.cpp:960-964", // where the model repeats the key heads
        "value head h of the file reads key head h mod 2", // the mapping this test re-checks
        "ggml/src/ggml-cpu/ops.cpp:1723-1732", // the repeat kernel that fixes that order
        // the byte map, in the sentence the regenerated README prints
        "One case costs 16 + 398336 + 48 + 396288 bytes, so the file costs 794688 bytes",
        "| 19 | all zeros | 398336 | 396288 |", // case 0's stream and section sizes
        "| 20 | drawn values | 398336 | 396288 |", // case 1's
    };
    for (named) |name| {
        try expect(std.mem.indexOf(u8, ops_readme, name) != null);
    }
    // The heading order is a fact about the printed bytes: the conv section comes before the step
    // section, and the step section before the commit line the run appends last.
    const conv = std.mem.indexOf(u8, ops_readme, "## DeltaNet causal conv1d") orelse
        return error.TestUnexpectedResult;
    const step = std.mem.indexOf(u8, ops_readme, "## DeltaNet recurrent step") orelse
        return error.TestUnexpectedResult;
    const commit = std.mem.indexOf(u8, ops_readme, "Strata commit:") orelse
        return error.TestUnexpectedResult;
    assert(conv < step and step < commit);
}

/// Test helper: a header of the second framing, four little-endian `u32`.
fn header_bytes(op_id: u32, element_count: u32, aux_count: u32, output_count: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], op_id, .little);
    std.mem.writeInt(u32, bytes[4..8], element_count, .little);
    std.mem.writeInt(u32, bytes[8..12], aux_count, .little);
    std.mem.writeInt(u32, bytes[12..16], output_count, .little);
    return bytes;
}

/// What no output of the op can produce: the operands of both cases are drawn values and small
/// integers, so a slot of `o` still carrying this pattern (a quiet NaN) was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the `case_index`th case's operands in the element order the op takes
/// them, written into the slices the caller owns: `q` and `k` of `key_elements` each,
/// `v` of `v_elements`, `g` and `beta` of `value_heads` each, and `state` of
/// `state_elements`, the starting state the input section holds.
fn operands_into(
    case_index: u32,
    q: []f32,
    k: []f32,
    v: []f32,
    g: []f32,
    beta: []f32,
    state: []f32,
) void {
    assert(q.len == key_elements and k.len == key_elements); // the byte map's two key operands
    assert(v.len == v_elements); // `v` follows them
    assert(g.len == value_heads and beta.len == value_heads); // the aux section's two gates
    assert(state.len == state_elements); // and the starting state after `v`
    for (0..key_elements) |i| {
        const index: u32 = @intCast(i); // the readers of this file take a u32 element index
        q[index] = input_at(case_index, index);
        k[index] = input_at(case_index, key_elements + index);
    }
    for (0..v_elements) |i| {
        const index: u32 = @intCast(i);
        v[index] = input_at(case_index, 2 * key_elements + index);
    }
    for (0..state_elements) |i| {
        const index: u32 = @intCast(i);
        state[index] = input_at(case_index, state_at + index);
    }
    for (0..value_heads) |h| {
        const head: u32 = @intCast(h); // the aux section's two gates, one per value head
        g[head] = aux_at(case_index, head); // `g` first in the aux section, then `beta`
        beta[head] = aux_at(case_index, value_heads + head);
    }
}

/// Test helper: how many of the `values.len` f32 values `values` hold differ, in bits, from the
/// `values.len` values the `case_index`th case's output section holds from element `first` on.
fn bits_differing(case_index: u32, first: u32, values: []const f32) u32 {
    assert(first + values.len <= output_elements); // inside that case's output section
    var apart: u32 = 0;
    for (values, 0..) |value, index| {
        const golden: u32 = @bitCast(output_at(case_index, @intCast(first + index)));
        if (golden != @as(u32, @bitCast(value))) apart += 1;
    }
    return apart;
}

test "the op of src/ops writes both cases' o and state bit for bit" {
    var q: [key_elements]f32 = undefined;
    var k: [key_elements]f32 = undefined;
    var v: [v_elements]f32 = undefined;
    var g: [value_heads]f32 = undefined;
    var beta: [value_heads]f32 = undefined;
    var state: [state_elements]f32 = undefined;
    var out: [v_elements]f32 = undefined;
    for (0..cases.len) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        operands_into(case_index, &q, &k, &v, &g, &beta, &state);
        assert(!std.mem.eql(f32, q[0..head_size], q[head_size..]));
        assert(!std.mem.eql(f32, k[0..head_size], k[head_size..]));
        assert(g[0] != g[1] and beta[0] != beta[1]); // head 0's gate pair differs from head 1's
        @memset(&out, unwritten); // no output slot arrives with a value the op could answer
        const state_before: [state_elements]f32 = state;
        try ops.recurrent_step(out[0..], state[0..], &q, &k, &v, &g, &beta, head_size);
        var untouched: u32 = 0;
        for (out) |value| {
            if (@as(u32, @bitCast(value)) == 0xFFFF_FFFF) untouched += 1;
        }
        try expectEqual(@as(u32, 0), untouched); // every one of the 768 output slots was written
        try expectEqual(@as(u32, 0), bits_differing(case_index, 0, &out));
        try expectEqual(@as(u32, 0), bits_differing(case_index, state_out_at, &state));
        if (case_index == 1) {
            var changed: u32 = 0;
            for (state, 0..) |cell, index| {
                if (@as(u32, @bitCast(cell)) != @as(u32, @bitCast(state_before[index]))) {
                    changed += 1;
                }
            }
            try expectEqual(state_elements, changed); // every cell decayed
        }
    }
}

test "the op reads its value head's own key head, and the swapped pair moves every output" {
    var q: [key_elements]f32 = undefined;
    var k: [key_elements]f32 = undefined;
    var v: [v_elements]f32 = undefined;
    var g: [value_heads]f32 = undefined;
    var beta: [value_heads]f32 = undefined;
    var state: [state_elements]f32 = undefined;
    var out: [v_elements]f32 = undefined;
    for (0..cases.len) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        operands_into(case_index, &q, &k, &v, &g, &beta, &state);
        const q_recorded: [key_elements]f32 = q;
        const k_recorded: [key_elements]f32 = k;
        for (0..key_heads) |head| {
            const other = (head + 1) % key_heads;
            const other_elements = other * head_size; // the swapped head's first element
            const q_head = q[head * head_size ..][0..head_size]; // this head's `q` vector
            const k_head = k[head * head_size ..][0..head_size]; // and its `k` vector
            @memcpy(q_head, q_recorded[other_elements..][0..head_size]);
            @memcpy(k_head, k_recorded[other_elements..][0..head_size]);
        }
        assert(std.mem.eql(f32, q[0..head_size], q_recorded[head_size..])); // the swap happened
        @memset(&out, unwritten);
        try ops.recurrent_step(out[0..], state[0..], &q, &k, &v, &g, &beta, head_size);
        try expectEqual(v_elements, bits_differing(case_index, 0, &out));
        try expectEqual(state_elements, bits_differing(case_index, state_out_at, &state));
    }
}
```
