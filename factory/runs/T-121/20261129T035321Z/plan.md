PLAN
## T-121: Comments in the remaining golden op tests, part 2: fewer, and cite functions, not lines

## 1. Goal

Bring the four golden test files the task lists to TigerStyle commenting: no comment cites a
reference line number, every ported block cites its reference file and function once, and the
comment-only lines across the four files fall by at least half. Each Appendix is the whole swept
file; the code in it is byte-identical to the base once comments are stripped.

## 2. Assumptions

- The sweep is the four listed files only: `tests/golden/mrope_test.zig`,
  `tests/golden/ple_rows_test.zig`, `tests/golden/matvec_test.zig`,
  `tests/golden/dequantize_test.zig`. No other file, no `src/`, no golden, no README changes.
- A `path:N` inside a string literal is test data and stays. At the base the acceptance grep (string
  literals blanked) prints 3 hits in `mrope_test.zig` and 5 in `ple_rows_test.zig`; the raw grep (no
  blanking) prints 3 and 7, so `ple_rows_test.zig` holds 2 more inside the README needle table
  (`qwen4exp.cpp:85` on line 513 and `src/llama-hparams.h:322-323` on line 517). Those two stay
  byte for byte, and they keep counting in `line_citations`, which does not blank literals.
- Comment-only means `^[[:space:]]*//`, the acceptance's own grep. The fall is measured over the four
  files as a sum: 449 comment-only lines at the base, so at most 224 after.
- Kept base sentences keep their words: shortening deletes whole sentences or whole clauses, and a
  kept clause may be re-wrapped onto different lines. No sentence is compressed into a shorter
  sentence with different words.
- `fitness/symbols.sh` at the base lists one bad name in the whole tree, `src/cli/inspect.zig:134
  dual_hidden_size`, which is not one of these four files, so no listed file has a bad symbol to fix.
  Every reference name this sweep writes into a comment was grepped in Strata's checkout first (§4).

## 3. Files

| File | Change | Comment-only lines base → after (fence) | Line citations base → after |
| --- | --- | --- | --- |
| `tests/golden/mrope_test.zig` | comments only; Appendix A is the whole file (635 lines) | 201 → 105 | 3 → 0 |
| `tests/golden/ple_rows_test.zig` | comments only; Appendix B is the whole file (474 lines) | 124 → 59 | 7 → 2 |
| `tests/golden/matvec_test.zig` | comments only; Appendix C is the whole file (256 lines) | 62 → 25 | 0 → 0 |
| `tests/golden/dequantize_test.zig` | comments only; Appendix D is the whole file (218 lines) | 62 → 26 | 0 → 0 |

Base counts are from `grep -c '^[[:space:]]*//'` on the task-base files: 201 + 124 + 62 + 62 = 449
comment-only lines over 1 818 file lines. The after column is the same command over each fence,
measured in scratch: 105 + 59 + 25 + 26 = 215 comment-only lines over 1 583 file lines, a fall of 234
of 449 (52.1%), where the task asks for half.

## 4. Design

**No declaration changes.** Every `fn`, every `test "..."` name, every constant, literal, import,
`@embedFile` path and statement is untouched: `sed -E 's#[[:space:]]*//.*##' <file> | grep .` on each
appendix is byte-identical to the same pipeline on the base file. The only text the sweep adds is the
reference-file-and-function citations below, in comments.

**The ten `path:N` comment citations of the four files** (raw grep: 3 in `mrope_test.zig`, 7 in
`ple_rows_test.zig`; the acceptance grep of §2 sees 3 and 5 of them), each replaced by the reference
file and function, with the base line it sits on.

| Base line (raw grep) | Base citation | Replacement the fence holds |
| --- | --- | --- |
| `mrope_test.zig:34` | `` (`ggml/src/ggml.c:4289`) `` | `` (`ggml.c`, `ggml_rope_impl`) `` |
| `mrope_test.zig:333` | `all (src/llama-graph.cpp:140).` | the sentence goes with the citation |
| `mrope_test.zig:586` | `(`ggml-cpu/ops.cpp:6076-6077`)` | `of `ggml-cpu/ops.cpp`` |
| `ple_rows_test.zig:3` | `` (`src/models/qwen4exp.cpp:1199`) `` | `` in `src/models/qwen4exp.cpp`, `build_inp_ple` `` |
| `ple_rows_test.zig:40` | `of qwen4exp.cpp:95` | ``of `qwen4exp.cpp`, `load_arch_hparams` `` |
| `ple_rows_test.zig:55` | `` `LLAMA_MAX_PLE_HEADS` of `llama-hparams.h:14` `` | `` `LLAMA_MAX_PLE_HEADS` of `llama-hparams.h` `` |
| `ple_rows_test.zig:57` | `` `LLAMA_MAX_PLE_NGRAM` of `llama-hparams.h:13` `` | `` `LLAMA_MAX_PLE_NGRAM` of `llama-hparams.h` `` |
| `ple_rows_test.zig:214` | `` `idx[i * n_heads + h_i]` of qwen4exp.cpp:1120 `` | `` `idx[i * n_heads + h_i]` of `qwen4exp.cpp`, `llm_graph_input_ple::set_input` `` |

The two further raw hits, `ple_rows_test.zig:513` (`qwen4exp.cpp:85`) and `:517`
(`src/llama-hparams.h:322-323`), are string literals in the README needle table and are byte for byte
unchanged in Appendix B; they are the reason `ple_rows_test.zig` still prints 2 after the acceptance
grep blanks literals, while every file prints 0 under the acceptance grep itself.

Every replacement name was grepped in Strata's checkout before it was written, and the same grep in
the fence's file finds it. `ggml_rope_impl` is the definition `ggml.c` holds (`static void
ggml_rope_impl(...)`), the function `ggml_rope_multi` builds; `rotate_pairs` and
`ggml_compute_forward_rope_flt` are both in `ggml-cpu/ops.cpp`; `build_inp_ple`, `load_arch_hparams`
and `llm_graph_input_ple::set_input` are all in `src/models/qwen4exp.cpp`; `LLAMA_MAX_PLE_HEADS` and
`LLAMA_MAX_PLE_NGRAM` are `#define`s of `src/llama-hparams.h`. `fitness/symbols.sh . /home/erik/
Documents/gits/Strata` over the scratch tree with the four fences applied prints `symbols 851 bad 1`,
and the one bad name is the base's `src/cli/inspect.zig:134 dual_hidden_size` of §9.

`mrope_test.zig:251-252` holds no `path:N` at the base: it names "the fill loop that follows
`rotate_pairs` in `ggml-cpu/ops.cpp`". The fence cites the function that holds that loop,
`ggml_compute_forward_rope_flt`, in the same sentence.

**Classes of comment deleted**, the same in all four files: (1) a comment that restates the assert or
declaration it sits on; (2) a per-line walkthrough of the reference that the ported code already says;
(3) a doc comment whose whole content is the parameter names in prose; (4) a rationale for a fixture
that the fixture's own literals carry. Kept comments are doc comments on declarations (what it is for,
its units, its source) and the few line comments that state a *why* the code cannot: the ulp bound's
provenance, the guard-order pins, the byte-layout claims, and the arithmetic behind a pinned count.

**After every deletion, the surviving neighbours are re-read**: a `Units:` clause must still cover
every declaration under it, a sentence that relates two declarations must still name both, and every
comment line ends its last sentence with closing punctuation and is never cut at the line width.

## 5. Template

`tests/golden/dense_attn_test.zig` (swept by T-130) and `tests/golden/ops_test.zig` (T-129) hold the
shape these four copy: a `//!` header naming the golden file and the generator, one `///` doc per
helper with units and, for ported code, `Ported from <file>, <function>.` The form to copy is
`dense_attn_test.zig`'s `/// Ported from ggml-cpu/ops.cpp, `ggml_compute_forward_soft_max_f32`.`; the
four base files already carry that shape in places, with the line numbers stripped.

## 6. Steps

1. `git rev-parse --short HEAD` at the task base: `c0a79ee`. Copy Appendices A-D over the four files,
   each fence whole. Nothing else is touched.
2. Code identity, per file: `diff <(sed -E 's#[[:space:]]*//.*##' <base-file> | grep .) <(sed -E
   's#[[:space:]]*//.*##' <file> | grep .)` prints nothing.
3. Citation grep, the acceptance's own, per file: `sed -E 's#"([^"\\]|\\.)*"#""#g' <file> | grep '//'
   | grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'` → `0` for all four.
4. Comment count, per file: `grep -c '^[[:space:]]*//' <file>` → 105, 59, 25, 26 as §3 gives; the four
   sum to 215, at most the 224 the task's half of 449 allows.
5. `zig fmt --check` on the four files exits 0, and `awk 'length > 100'` over them prints nothing. Both
   were measured on the fences in scratch: exit 0 and no line printed.
6. `zig build test` with a `$TMPDIR` cache dir: exit 0 (measured in scratch with all four fences in
   place), with the same `test "..."` count in each file as at the base, 18, 9, 4, 6.
7. `fitness/run.sh . "$TMPDIR/fit"` → exit 0, `pass: true`, with `line_citations` 108 → 100 and
   `comment_ratio` 0.319 → 0.313. Both rows are `fitness/run.sh` runs taken in this session: the base
   tree and then the same tree with the four fences applied. §8 holds both columns.
8. The report gives the per-file before/after comment counts of §3.

## 7. Tests

No test is added, renamed, deleted or reworded: this task changes no code. What the implementer checks
instead, each a measurement:

1. *Code identity*, the task's own command, per file: `sed -E 's#[[:space:]]*//.*##' <file> | grep .`
   is identical at the base and after. Catches any edit inside a statement.
2. *Test and declaration counts*: `grep -c '^test "'` gives 18, 9, 4, 6 and `grep -c '^fn '` gives 8,
   7, 3, 2 in the four files, at the base and in the fences. Catches a declaration lost to a comment
   cut, which is also what `tests-never-shrink` holds at 538.
3. *Citations*: the acceptance grep of §6 step 3 prints `0` for all four, measured over the fences.
   The raw grep without blanking still prints exactly the two `ple_rows_test.zig` needle literals of
   §2, at fence lines 449 and 453 (`qwen4exp.cpp:85`, `src/llama-hparams.h:322-323`), verbatim: they
   pin `tests/golden/ops/README.md`, and editing one breaks the README test and `golden-regen`.
4. *The needle table is intact*: the `const needles` literals of `ple_rows_test.zig` are byte for byte
   the base's, in the base order.
5. *The kept doc citations resolve*: `bash fitness/symbols.sh . /home/erik/Documents/gits/Strata` over
   the scratch tree with the fences prints `symbols 851 bad 1`, and the one line it names is
   `src/cli/inspect.zig:134 dual_hidden_size`, the base's bad name outside §3's files. `citations_bad`
   stays 0. `zig ast-check` on each fence exits 0: a `///` moved into a statement position is a compile
   error, and the sweep's re-wrapping must keep each comment block's own marker (`//`, `///`, `//!`)
   and indentation, which is what `zig fmt --check` of §6 step 5 then holds.
6. *No comment is cut mid-sentence*: every comment block of each appendix, one line or many, ends with
   closing punctuation. Measured: a scan of the four fences printed no block whose last line lacks it.
7. *Negative space*: the sweep adds nothing, so the negatives are the checks above returning the base's
   numbers - 0 acceptance citations rather than 3 and 5, 215 comment-only lines rather than 449, 10 raw
   citations gone but the 2 string-literal needles of §2 still present, and `line_citations` 100 rather
   than the base's 108.

## 8. Fitness

Both rows are `fitness/run.sh` runs taken in this session on one scratch copy of the task base
(`c0a79ee`): first as it stands, then with the four fences of Appendices A-D applied over it.

| Gate (manifest id) | op | description | base | after appendices |
| --- | --- | --- | --- | --- |
| `tests-never-shrink` | `no_decrease` | The number of test declarations never decreases. | 538 | 538 |
| `line-length` | `<= 100` | No line longer than 100 columns. | 100 | 100 |
| `comment-ratio` | `<= 0.33` | Share of non-blank Zig lines in `src/` and `tests/` carrying a comment. | 0.319 | 0.313 |
| `line-citations-never-grow` | `no_increase` | Ported code names its source by file and function, never by line number. | 108 | 100 |
| `citations-never-grow` | `<= 0` | Zero unresolvable citations. | 0 | 0 |
| `symbols-never-grow` | `no_increase` | No new cited name that exists nowhere. | 1 | 1 |
| `no-history-comments` | `<= 0` | Comments say what the code does, not how it came to be. | 0 | 0 |
| `golden-regen` | `== 1` | The committed goldens are what their generator writes. | 1 | 1 |
| `tests` | gate | `zig build test succeeds.` (`test_ok`) | 1 | 1 |
| `build` | gate | `zig build succeeds.` (`build_ok`) | 1 | 1 |
| `format` | gate | `zig fmt --check` reports nothing. (`fmt_ok`) | 1 | 1 |
| `function-length` | `<= 65` | No function longer than 65 lines. (`fn_lines_max`) | 65 | 65 |
| `assertion-density` | `>= 2.0` | Asserts per function. (`assert_density`) | 2.092 | 2.092 |
| `size` | track | Total lines of Zig in `src/` and `tests/`. (`loc`) | 27113 | 26878 |

The risks: a stray deletion inside a statement fails `build`/`tests` and §7 items 1-2; a deleted
README needle literal breaks the README test and `golden-regen`; a lost `test "..."` name drops
`tests` below 538; a kept-but-reworded sentence ships a false claim. Each is guarded by §7 items 1-4.
`comment_ratio` could *rise* if kept comments were re-wrapped onto more lines than they used, and
re-wrapping inside a statement body costs a line every time the indent is added: §6 step 4 measures the
per-file counts over the fences (215, against the task's 224), and the scratch run's `comment_ratio`
0.313 is that tree's number. `line_citations` falls 8 because the four files hold 10 raw hits and the
fences keep 2.

```fitness-prediction
{"alloc_untested_files": 0, "allocation_sites": 3, "assert_density": 2.0923566878980893, "asserts": 684, "build_ok": 1, "citations_bad": 0, "comment_ratio": 0.313, "density_functions": 314, "dependencies": 0, "files": 66, "fmt_ok": 1, "fn_lines_max": 65, "functions": 406, "fuzz_ok": 1, "fuzz_tests": 6, "golden_regen_ok": 1, "history_refs": 0, "import_cycles": 0, "inspect_real_ok": 1, "layer_violations": 0, "line_citations": 100, "line_length_max": 100, "loc": 26878, "parse_errors": 0, "pub_undocumented": 20, "recursive_fns": 0, "swallowed_errors": 0, "symbols_bad": 1, "test_ok": 1, "tests": 538, "todo_count": 0, "unbounded_loops": 0, "unlisted_areas": 0, "unreferenced_files": 0, "unregistered_files": 0, "usize_count": 0, "vacuous_asserts": 0}
```

## 9. Out of scope

- Any file outside §3's four rows: `src/`, `bench/`, `build.zig`, `tests/golden/compare.zig`,
  `tests/golden/ops_table.zig`, `tests/golden/sample.zig`, `tests/golden/framing_test.zig`, every
  other `tests/golden/*_test.zig`, `tests/golden/gen/`, `tests/golden/ops/README.md`, and every `.bin`
  and `.bin` table file: leave them alone, citations and all. `src/cli/inspect.zig:134`'s
  `dual_hidden_size` belongs to another sweep.
- Any change to code: statements, expressions, identifiers, string literals, `test "..."` names,
  imports, `@embedFile` paths, fixtures, constants, array sizes. §7 item 1 fails if one moves.
- Editing, reordering or deleting a `path:N` inside a string literal (the two `ple_rows_test.zig`
  needles of §2), or regenerating a README or a golden.
- No new comment that the appendix does not hold. Do not re-wrap a kept sentence to fit the column
  limit by adding a line, do not add a line-number citation back, and do not add a comment naming a
  task, a round, the planner, the evaluator, the acceptance, or a mutant - `no-history-comments` is a
  hard zero.
- No run of the golden generators, and no mutation pass over the tree beyond what the implementer's
  prompt shows for the four named files. Appending to `tests/equivalent_mutants.jsonl` is allowed.

## Appendices

Each fence is the whole file of the scratch tree that the §8 after column measures, copied with , not retyped.

## Appendix A: `tests/golden/mrope_test.zig` (whole file, 635 lines)

```zig
//! The rope golden of `tests/golden/ops/mrope.bin`, read through the second op framing of
//! `sample.zig`: the two cases `mrope.c` wrote for one attention layer of the model, what each
//! header declares, what its three sections cost, and the byte ranges the generated file gives
//! them. The same two cases, cut into one-token operands and handed to `src/ops/rope.zig`, are
//! compared value by value with the output section ggml wrote: those tests are in this file too,
//! one file per op of the golden set.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig"); // the second framing and the walk over a file
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/
const compare = @import("compare.zig");
const ops = @import("ops");
// `sample.zig` imports the quant area root, so `build.zig` gives this module the name `quant` even
// though no declaration here uses it.

const mrope_bin: []const u8 = ops_table.bytes_of("mrope.bin");

/// Dimensions of one head of the rotated operand. Units: f32 values. The GGUF key
/// `qwen4exp.attention.key_length`, and `rope_head_elements` in `mrope.c`.
const head_elements: u32 = 256;
const query_heads: u32 = 24;
const key_heads: u32 = 2;
/// Tokens of the ubatch both cases were generated with. Units: tokens. `rope_token_count` in
/// `mrope.c`; ggml's rope node insists the position operand holds four values per token for this
/// rope type (`ggml.c`, `ggml_rope_impl`).
const token_count: u32 = 4;
/// Dimensions the rotation touches: the pairs `(d, d + rot_dimensions / 2)` for `d` below half of
/// them. Units: f32 values. `qwen4exp.rope.dimension_count`, `rope_rot_dimensions` in `mrope.c`.
const rot_dimensions: u32 = 64;
/// Position values the second operand holds per token. Units: values. `GGML_MROPE_SECTIONS`, the
/// length of the section array `ggml_rope_multi` takes, and `rope_scale_count` in `mrope.c`.
const scale_count: u32 = 4;

/// One case of `mrope.bin`: the four header fields, the three derived section lengths, the
/// half-open byte range the generated file gives the case, and the FNV-1a of each of its three
/// sections.
const Case = struct {
    op_id: u32,
    element_count: u32,
    aux_count: u32,
    output_count: u32,
    input_bytes: u64,
    aux_bytes: u64,
    output_bytes: u64,
    range: compare.CaseRange,
    input_checksum: u64,
    aux_checksum: u64,
    output_checksum: u64,
};

/// The two cases in file order: the query, then the key.
const cases = [_]Case{
    .{
        .op_id = 0,
        .element_count = 24_576,
        .aux_count = 16,
        .output_count = 24_576,
        .input_bytes = 98_304,
        .aux_bytes = 64,
        .output_bytes = 98_304,
        .range = .{ .first_byte = 0, .last_byte = 196_688 },
        .input_checksum = 2_995_375_256_648_771_191,
        .aux_checksum = 18_247_613_259_166_133_391,
        .output_checksum = 15_884_707_872_895_860_203,
    },
    .{
        .op_id = 0,
        .element_count = 2_048,
        .aux_count = 16,
        .output_count = 2_048,
        .input_bytes = 8_192,
        .aux_bytes = 64,
        .output_bytes = 8_192,
        .range = .{ .first_byte = 196_688, .last_byte = 213_152 },
        .input_checksum = 927_373_564_612_484_734,
        .aux_checksum = 18_247_613_259_166_133_391,
        .output_checksum = 6_860_540_002_307_379_228,
    },
};

const file_checksum: u64 = 7_266_179_506_480_686_375;

const positions = [_]i32{
    0, 1, 4_096, 131_071, // section 0, tokens 0..3
    0, 1, 4_096, 131_071, // section 1
    0, 1, 4_096, 131_071, // section 2
    0, 0, 0, 0, // section 3, whose width the metadata gives as zero
};

comptime {
    assert(mrope_bin.len == 213_152);
    assert(cases.len == sample.op_case_count);
    assert(cases[0].range.last_byte - cases[0].range.first_byte ==
        sample.op_header_bytes + cases[0].input_bytes + cases[0].aux_bytes + cases[0].output_bytes);
    assert(compare.cover_of(&cases, mrope_bin.len) == .ok);
    // The widest of the two rope cases holds 24 576 elements and as many outputs, under both
    // limits.
    assert(cases[0].element_count == @as(u32, 24_576));
    assert(cases[0].output_count == @as(u32, 24_576));
    assert(cases[0].aux_count == token_count * scale_count);
    assert(token_count * scale_count == positions.len);
}

/// Test helper: the `i32` of a section that starts `at` bytes into it.
fn i32_at(bytes: []const u8, at: u64) i32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return std.mem.readInt(i32, bytes[@intCast(at)..][0..4], .little);
}

/// Test helper: one case header of the second op framing as the generator writes it, four
/// little-endian `u32` and nothing else.
fn op_header(op_id: u32, element_count: u32, aux_count: u32, output_count: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    std.mem.writeInt(u32, bytes[0..4], op_id, .little);
    std.mem.writeInt(u32, bytes[4..8], element_count, .little);
    std.mem.writeInt(u32, bytes[8..12], aux_count, .little);
    std.mem.writeInt(u32, bytes[12..16], output_count, .little);
    return bytes;
}

/// Test helper: the first case of `bytes`, thrown away.
fn first_op_case(bytes: []const u8, expected: u32) !void {
    var walk = try sample.OpCases.init(bytes, expected);
    _ = try walk.next();
}

/// Test helper: the whole walk of `bytes`, thrown away, so a limit test can ask what it answers.
fn drain(bytes: []const u8, expected: u32) !void {
    var walk = try sample.OpCases.init(bytes, expected);
    while (try walk.next()) |_| {}
}

/// Test helper: the bits of the f32 that starts `at` bytes into `bytes`.
fn bits_at(bytes: []const u8, at: u64) u32 {
    assert(at + 4 <= bytes.len); // the value is inside the section the caller named
    return std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little);
}

test "the two mRoPE cases are framed as their header says and sit where the byte map says" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    var seen: u32 = 0;
    var position: u64 = 0;
    while (try walk.next()) |got| {
        const want = cases[seen];
        seen += 1;
        try std.testing.expectEqual(want.op_id, got.op_id);
        try std.testing.expectEqual(want.element_count, got.element_count);
        try std.testing.expectEqual(want.aux_count, got.aux_count);
        try std.testing.expectEqual(want.output_count, got.output_count);
        try std.testing.expectEqual(want.input_bytes, got.input_bytes);
        try std.testing.expectEqual(want.aux_bytes, got.aux_bytes);
        try std.testing.expectEqual(want.output_bytes, got.output_bytes);
        try std.testing.expectEqual(@as(u64, got.input.len), got.input_bytes);
        try std.testing.expectEqual(@as(u64, got.aux.len), got.aux_bytes);
        try std.testing.expectEqual(@as(u64, got.output.len), got.output_bytes);
        try std.testing.expectEqual(want.range.first_byte, position);
        const consumed: u64 =
            sample.op_header_bytes + got.input_bytes + got.aux_bytes + got.output_bytes;
        try std.testing.expectEqual(want.range.last_byte, position + consumed);
        position += consumed;
        const header_end: u64 = want.range.first_byte + sample.op_header_bytes;
        const input_section = mrope_bin[@intCast(header_end)..][0..got.input_bytes];
        try std.testing.expect(std.mem.eql(u8, got.input, input_section));
        const aux_start: u64 = header_end + got.input_bytes;
        try std.testing.expect(std.mem.eql(
            u8,
            got.aux,
            mrope_bin[@intCast(aux_start)..][0..got.aux_bytes],
        ));
    }
    try std.testing.expectEqual(@as(u32, sample.op_case_count), seen);
    try std.testing.expectEqual(@as(u32, sample.op_case_count), walk.walked);
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the walk ends at the file's end
    assert(position == cases[1].range.last_byte);
}

test "the mRoPE file holds one case for the query and one for the key" {
    const query_case_heads: u32 = cases[0].element_count / (head_elements * token_count);
    const key_case_heads: u32 = cases[1].element_count / (head_elements * token_count);
    try std.testing.expectEqual(query_heads, query_case_heads);
    try std.testing.expectEqual(key_heads, key_case_heads);
    try std.testing.expectEqual(query_heads * head_elements * token_count, cases[0].element_count);
    try std.testing.expectEqual(key_heads * head_elements * token_count, cases[1].element_count);
    for (cases) |row| {
        try std.testing.expectEqual(token_count * scale_count, row.aux_count);
        try std.testing.expectEqual(row.element_count, row.output_count);
        try std.testing.expectEqual(row.input_bytes, row.output_bytes);
    }
    try std.testing.expectEqual(cases[0].aux_count, cases[1].aux_count);
    const element_ratio: u32 = cases[0].element_count / cases[1].element_count;
    try std.testing.expectEqual(query_heads / key_heads, element_ratio);
}

test "RoPE copies every dimension past its rotation and leaves the token at position 0 alone" {
    var copied: u64 = 0; // values the op hands through untouched
    var moved = [2][token_count]u64{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } };
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    while (try walk.next()) |row| {
        const case_row: u1 = if (row.element_count == cases[0].element_count) 0 else 1;
        const heads: u64 = row.element_count / (head_elements * token_count);
        const values_per_head: u64 = @as(u64, head_elements) * heads;
        for (0..token_count) |token| {
            for (0..heads) |head| {
                for (0..head_elements) |dimension| {
                    const token_start: u64 = @as(u64, @intCast(token)) * values_per_head;
                    const head_start: u64 = @as(u64, @intCast(head)) * head_elements;
                    const dim: u64 = @intCast(dimension);
                    const at: u64 = (token_start + head_start + dim) * 4;
                    const same = bits_at(row.input, at) == bits_at(row.output, at);
                    // Two reasons a value comes back as it went in. ggml rotates the pairs `(d, d +
                    // n_rot / 2)` for `d` below its `n_rot` and copies the channels past `n_rot`
                    // straight from its input - `ggml_compute_forward_rope_flt` of
                    // `ggml-cpu/ops.cpp` - so with the model's `n_rot` of 64 that is dimensions
                    // 64..255 of every head of every token. And every position of the first token
                    // is 0, so its `cos 0` is 1 and its `sin 0` is 0 and all 256 dimensions of that
                    // token come back unchanged, rotated span included.
                    if (token == 0 or dimension >= rot_dimensions) {
                        try std.testing.expect(same);
                        copied += 1;
                    } else if (!same) {
                        moved[case_row][token] += 1;
                    }
                }
            }
        }
    }
    // The count of copied values, from the shape of the two cases and not from the loop: the 192
    // dimensions past the rotation of each of 24 + 2 heads of each of 4 tokens, plus the 64
    // dimensions of the rotation of the one token whose positions are all zero -
    // 192 x 26 x 4 + 64 x 26 = 19 968 + 1 664 = 21 632.
    try std.testing.expectEqual(@as(u64, 21_632), copied);
    try std.testing.expectEqual(@as(u64, 1_536), moved[0][2]);
    try std.testing.expectEqual(@as(u64, 1_536), moved[0][3]);
    try std.testing.expectEqual(@as(u64, 128), moved[1][2]);
    try std.testing.expectEqual(@as(u64, 128), moved[1][3]);
    try std.testing.expectEqual(@as(u64, 1_523), moved[0][1]);
    try std.testing.expectEqual(@as(u64, 127), moved[1][1]);
    try std.testing.expectEqual(@as(u64, 4_595), moved[0][1] + moved[0][2] + moved[0][3]);
    try std.testing.expectEqual(@as(u64, 383), moved[1][1] + moved[1][2] + moved[1][3]);
}

test "the four tokens of a case rotate by different amounts" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    while (try walk.next()) |row| {
        const heads: u32 = row.element_count / (head_elements * token_count);
        const token_bytes: u64 = @as(u64, head_elements) * @as(u64, heads) * 4;
        var written: [token_count]u64 = undefined; // one output section per token
        var read: [token_count]u64 = undefined; // and one input section per token
        for (0..token_count) |token| {
            const at: u64 = @as(u64, token) * token_bytes;
            const wrote = row.output[@intCast(at)..][0..@intCast(token_bytes)];
            const read_section = row.input[@intCast(at)..][0..@intCast(token_bytes)];
            written[token] = sample.checksum(wrote);
            read[token] = sample.checksum(read_section);
        }
        var first: u32 = 1;
        while (first < token_count) : (first += 1) {
            var second: u32 = 0;
            while (second < first) : (second += 1) {
                assert(written[first] != written[second]);
                assert(read[first] != read[second]);
            }
        }
        // Token 1 is not copied through: its output section differs from its own input section,
        // which is what a generator that wrote its input into its output would fail.
        assert(written[1] != read[1]);
    }
}

test "the positions of the cases are four sections, not four interleaved values" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    const first = try walk.next();
    assert(first != null);
    const second = try walk.next();
    assert(second != null);
    for ([_]sample.OpCase{ first.?, second.? }) |row| {
        for (positions, 0..) |want, at| {
            try std.testing.expectEqual(want, i32_at(row.aux, @as(u64, at) * 4));
        }
        try std.testing.expectEqual(@as(i32, 131_071), i32_at(row.aux, 3 * 4));
        try std.testing.expectEqual(@as(i32, 0), i32_at(row.aux, 12 * 4));
    }
    // Both cases carry the same 64 bytes of positions: the query and the key of one ubatch.
    try std.testing.expect(std.mem.eql(u8, first.?.aux, second.?.aux));
}

test "a case header shorter than its 16 bytes is refused" {
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..15], sample.op_id_mrope),
    );
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..1], sample.op_id_mrope),
    );
    // An empty file holds no case at all, and `init` answers that itself: a walk begun on it would
    // report a file it had already covered, because its first `next` sees no bytes left.
    try std.testing.expectError(error.TruncatedOpCase, sample.OpCases.init("", sample.op_id_mrope));
}

test "a case that names an op the framing does not define is refused" {
    var head: [16]u8 = undefined;
    @memcpy(&head, mrope_bin[0..16]); // op_id 0, 24 576 elements, 16 positions, 24 576 outputs
    std.mem.writeInt(u32, head[0..4], 1, .little);
    try std.testing.expectError(error.UnknownOp, first_op_case(&head, sample.op_id_mrope));
    std.mem.writeInt(u32, head[0..4], 0xFFFF_FFFF, .little);
    try std.testing.expectError(error.UnknownOp, first_op_case(&head, sample.op_id_mrope));
    @memcpy(&head, mrope_bin[0..16]);
    try std.testing.expectError(error.UnknownOp, first_op_case(&head, 1));
}

test "a case declaring a nonzero op id is read as the little-endian number it is" {
    // A whole minimal case of the second framing: 16 bytes of header, one f32 of the rotated
    // operand, one position and one f32 written, 28 bytes in all, declaring op id 1. A caller that
    // asks for id 1 walks it, because those four id bytes are the little-endian number 1. Read big
    // endian they name 16 777 216 and the id guard refuses the case its caller named.
    var whole: [28]u8 = undefined;
    @memcpy(whole[0..16], &op_header(1, 1, 1, 1));
    @memset(whole[16..], 0x5c); // the three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&whole, 1);
    const got = try walk.next();
    assert(got != null);
    try std.testing.expectEqual(@as(u32, 1), got.?.op_id);
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    try std.testing.expectError(error.UnknownOp, first_op_case(&whole, sample.op_id_mrope));
}

test "a case with an empty section is refused" {
    // One input per field of the empty guard, the other two left at the file's real values. A guard
    // missing one of its three terms would answer `TruncatedOpCase` for that buffer, or read the
    // case: the first header field is the op id, which the id guard already accepted.
    const count_offsets = [_]u64{ 4, 8, 12 }; // element_count, aux_count, output_count
    for (count_offsets) |at| {
        var head: [16]u8 = undefined;
        @memcpy(&head, mrope_bin[0..16]);
        assert(std.mem.readInt(u32, head[@intCast(at)..][0..4], .little) > 0);
        std.mem.writeInt(u32, head[@intCast(at)..][0..4], 0, .little);
        try std.testing.expectError(error.EmptyOpCase, first_op_case(&head, sample.op_id_mrope));
    }
}

test "a count over its named maximum is refused before it sizes anything" {
    var head: [16]u8 = undefined;
    @memcpy(&head, mrope_bin[0..16]);
    std.mem.writeInt(u32, head[4..8], sample.op_element_count_max + 1, .little);
    try std.testing.expectError(error.TooManyOpElements, first_op_case(&head, sample.op_id_mrope));
    // Far past it: a guard that measured the sections first would answer `TruncatedOpCase` for this
    // 16-byte buffer, so this input is the one that pins the limit guard above the length guard.
    std.mem.writeInt(u32, head[4..8], std.math.maxInt(u32), .little);
    try std.testing.expectError(error.TooManyOpElements, first_op_case(&head, sample.op_id_mrope));
    @memcpy(&head, mrope_bin[0..16]);
    std.mem.writeInt(u32, head[8..12], sample.op_aux_count_max + 1, .little);
    try std.testing.expectError(error.TooManyOpAuxValues, first_op_case(&head, sample.op_id_mrope));
    @memcpy(&head, mrope_bin[0..16]);
    std.mem.writeInt(u32, head[12..16], sample.op_output_count_max + 1, .little);
    try std.testing.expectError(
        error.TooManyOpOutputValues,
        first_op_case(&head, sample.op_id_mrope),
    );
    // On the other side of each bound: the file's first case declares 24 576 elements and 24 576
    // outputs, both under their limit, and 16 positions against a limit of 512, and it reads. A
    // guard written `>=` would refuse the golden file.
    try first_op_case(mrope_bin, sample.op_id_mrope);
}

test "the position limit prices 512 values and refuses the 513th" {
    // The buffer is a whole case at the limit: 16 bytes of header, one f32 of the rotated operand,
    // 512 positions at 4 bytes each and one f32 written, which is 2 072 bytes. That case reads, so
    // the limit is not lower than 512 and the guard is not written `>=`.
    var at_limit: [2_072]u8 = undefined;
    @memcpy(at_limit[0..16], &op_header(sample.op_id_mrope, 1, 512, 1));
    @memset(at_limit[16..], 0x5c); // the three sections; no guard reads their bytes
    var walk = try sample.OpCases.init(&at_limit, sample.op_id_mrope);
    const got = try walk.next();
    assert(got != null);
    try std.testing.expectEqual(@as(u32, 512), got.?.aux_count);
    try std.testing.expectEqual(@as(u64, 4), got.?.input.len);
    try std.testing.expectEqual(@as(u64, 2_048), got.?.aux.len); // 512 values priced before a slice
    try std.testing.expectEqual(@as(u64, 4), got.?.output.len);
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // the one case covers the buffer
    // The 513th position, in a 16-byte header whose two f32 sections cost 4 bytes each: those 513
    // values price 2 052 bytes this buffer does not hold, so a limit guard sitting below the total
    // length guard would answer `TruncatedOpCase` for it, and a limit of 513 would read the case.
    const one_past = op_header(sample.op_id_mrope, 1, 513, 1);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        first_op_case(&one_past, sample.op_id_mrope),
    );
}

test "a header that trips two guards answers the guard that comes first" {
    // One header with no positions *and* 99 585 elements, one past the 99 584 bound: it is an empty
    // case, not an over-large one, because the empty guard sits above the element limit.
    const empty_and_past_elements = op_header(sample.op_id_mrope, 99_585, 0, 1);
    try std.testing.expectError(
        error.EmptyOpCase,
        first_op_case(&empty_and_past_elements, sample.op_id_mrope),
    );
    // 99 585 elements *and* 513 positions, each past its own bound: of the three limits the element
    // one is read first, so it answers and the position limit never runs.
    const past_elements_and_aux = op_header(sample.op_id_mrope, 99_585, 513, 1);
    try std.testing.expectError(
        error.TooManyOpElements,
        first_op_case(&past_elements_and_aux, sample.op_id_mrope),
    );
    // 513 positions *and* 99 073 written values, one past the 99 072 bound: the position limit
    // comes first, so it answers and the output limit never runs.
    const past_aux_and_output = op_header(sample.op_id_mrope, 1, 513, 99_073);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        first_op_case(&past_aux_and_output, sample.op_id_mrope),
    );
}

test "a file cut inside a section is refused" {
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0 .. 16 + 4], sample.op_id_mrope),
    );
    // After case 0's input and four bytes of its positions.
    const aux_cut: u64 = 16 + cases[0].input_bytes + 4;
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..@intCast(aux_cut)], sample.op_id_mrope),
    );
    const out_cut: u64 = aux_cut + cases[0].aux_bytes + 4;
    try std.testing.expectError(
        error.TruncatedOpCase,
        first_op_case(mrope_bin[0..@intCast(out_cut)], sample.op_id_mrope),
    );
    var walk = try sample.OpCases.init(mrope_bin[0 .. mrope_bin.len - 1], sample.op_id_mrope);
    const one = try walk.next();
    assert(one != null);
    const first_case_bytes: u64 = sample.op_header_bytes + one.?.input_bytes + one.?.aux_bytes +
        one.?.output_bytes;
    try std.testing.expectEqual(@as(u64, cases[0].range.last_byte), first_case_bytes);
    try std.testing.expectError(error.TruncatedOpCase, walk.next());
}

test "a case after the last one is refused, not walked" {
    // Four cases where the file limit is three. The limit fires before the next header is read, so
    // the answer is the limit and not a short read.
    var doubled: [mrope_bin.len * 2]u8 = undefined;
    @memcpy(doubled[0..mrope_bin.len], mrope_bin);
    @memcpy(doubled[mrope_bin.len..], mrope_bin);
    assert(doubled.len == 426_304);
    try std.testing.expectError(error.OpCaseCountTooLarge, drain(&doubled, sample.op_id_mrope));
    try drain(mrope_bin, sample.op_id_mrope);
    try drain(mrope_bin, sample.op_id_mrope);
    // The file plus a copy of its first case, 213 152 + 196 688 bytes.
    // A guard of `walked == op_case_count_max - 1` refuses this input on its third case, which is
    // what the two lines below say, and one of `walked == op_case_count_max + 1` walks the four
    // cases above instead.
    var three: [mrope_bin.len + cases[0].range.last_byte]u8 = undefined;
    @memcpy(three[0..mrope_bin.len], mrope_bin);
    @memcpy(three[mrope_bin.len..], mrope_bin[0..cases[0].range.last_byte]);
    assert(three.len == 409_840); // 213 152 + 196 688: both cases of the file, then the first again
    var at_limit = try sample.OpCases.init(&three, sample.op_id_mrope);
    var handed: u32 = 0;
    while (try at_limit.next()) |_| handed += 1;
    try std.testing.expectEqual(@as(u32, sample.op_case_count_max), handed);
    try std.testing.expectEqual(@as(u32, sample.op_case_count_max), at_limit.walked);
    try std.testing.expectEqual(@as(u64, 0), at_limit.rest.len); // covered: no tail left to refuse
}

test "the mRoPE case sections are pinned by their checksums" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    var index: u32 = 0;
    while (try walk.next()) |row| : (index += 1) {
        try std.testing.expectEqual(cases[index].input_checksum, sample.checksum(row.input));
        try std.testing.expectEqual(cases[index].aux_checksum, sample.checksum(row.aux));
        try std.testing.expectEqual(cases[index].output_checksum, sample.checksum(row.output));
    }
    try std.testing.expectEqual(@as(u32, sample.op_case_count), index);
    try std.testing.expectEqual(file_checksum, sample.checksum(mrope_bin));
}

/// The widest one-token operand of the two walks: 256 x 24 values. Units: f32 elements.
const token_elements_max: u32 = head_elements * query_heads; // 6 144

// The nine parameters of the model's rope call, the values the README's mRoPE section records for
// `qwen4exp`. They are written out here rather than read from GGUF metadata, which is what the
// `model` area will hand them to the op from.
const model = ops.MropeParameters{
    .n_rot = 64,
    .sections = .{ 11, 11, 10, 0 },
    .freq_base = 10_000_000.0,
    .freq_scale = 1.0,
    .ext_factor = 0.0,
    .attn_factor = 1.0,
    .beta_fast = 32.0,
    .beta_slow = 1.0,
    .n_ctx_orig = 262_144,
};

/// The largest difference this op is allowed against its golden walk, in f32 ulps per element. It
/// is the measured worst of the two walks, not a round number: the query case reaches 128 ulps at
/// element 20 504 - head 8, channel 24, one element of the 24th pair of the chain that starts at
/// position 131 071 - and the key case 2 ulps at element 1 330. Every one of the 70 differences is
/// one element of one of the three pairs whose `@sin` answers 1 ulp away from the generator's
/// `sinf`, carried through the two products of `rotate_pairs` of `ggml-cpu/ops.cpp`.
const mrope_ulp_max: u32 = 128;

/// The three pairs of a head whose sine moves, as a bit mask over pair numbers: 3, 18 and 24. Every
/// differing element of either case is an element of one of them, and no element of any other pair
/// differs, which is what makes the 70 differences a property of three `@sin` calls rather than of
/// the rotation itself.
const moved_pairs: u32 = (@as(u32, 1) << 3) | (@as(u32, 1) << 18) | (@as(u32, 1) << 24);

const unwritten = compare.unwritten;
const ulp_difference = compare.ulp_difference; // the ulp harness of the whole golden area
const worst_ulp_difference = compare.worst_ulp_difference;

/// What one case of this file reports: the shared report over its whole output section, plus this
/// file's own mask of the rotated pairs whose element differs.
const CaseReport = struct { report: compare.Report, moved: u32 };

/// Test helper: the bit mask of the pair numbers whose element differs between the `made.len`
/// values of a case's output section and the f32 values `output` holds beside them. A differing
/// element outside the rotated span of its head is a bug in this op, not a difference of sines:
/// everything from element `n_rot` of a head to the end of that head is a copy of the input.
fn moved_pair_mask(made: []const f32, output: []const u8) u32 {
    assert(made.len * sample.f32_bytes_per_element == output.len); // one f32 per four bytes
    const half: u32 = model.n_rot / 2;
    var mask: u32 = 0;
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const bits = std.mem.readInt(u32, output[at..][0..4], .little);
        if (ulp_difference(value, @bitCast(bits)) == 0) continue;
        const channel: u32 = @intCast(index % head_elements);
        assert(channel < model.n_rot); // a copy, never a difference
        const pair: u32 = if (channel < half) channel else channel - half;
        mask |= @as(u32, 1) << @as(u5, @intCast(pair));
    }
    return mask;
}

/// Test helper: the position ids of one token, read out of the case's second operand. That operand
/// is `GGML_MROPE_SECTIONS` (4) ids per token in the order the generator wrote them - the first
/// dimension's four tokens, then the second's, then the third's, then the fourth's - so the id of a
/// dimension of a token sits at `dimension * token_count + token` (`tests/golden/gen/mrope.c`).
fn token_positions(aux: []const u8, token: u32) [4]i32 {
    assert(aux.len == token_count * 4 * @as(u32, @sizeOf(i32))); // four ids of four tokens
    var ids: [4]i32 = undefined;
    for (0..4) |dimension| {
        const at = (dimension * token_count + token) * @as(u32, @sizeOf(i32));
        ids[dimension] = std.mem.readInt(i32, aux[at..][0..4], .little);
    }
    return ids;
}

fn compare_case(case: sample.OpCase, heads: u32) !CaseReport {
    const elements = head_elements * heads * token_count;
    try std.testing.expectEqual(elements, case.element_count); // the README's widths
    try std.testing.expectEqual(@as(u32, token_count) * 4, case.aux_count); // four ids, four tokens
    try std.testing.expectEqual(case.element_count, case.output_count); // it writes its shape
    const per_token: u32 = case.element_count / token_count;
    try std.testing.expect(per_token <= token_elements_max);
    const token_bytes: u32 = per_token * @as(u32, @sizeOf(f32));
    try std.testing.expect(token_bytes * token_count == case.input.len);
    var x: [token_elements_max]f32 = undefined;
    var made: [token_elements_max]f32 = @splat(unwritten);
    var whole: [token_elements_max * token_count]f32 = @splat(unwritten);
    var token: u32 = 0;
    while (token < token_count) : (token += 1) {
        const from = token * token_bytes;
        compare.f32_values(case.input[from..][0..token_bytes], x[0..per_token]);
        const ids = token_positions(case.aux, token);
        ops.mrope(made[0..per_token], x[0..per_token], head_elements, ids, model);
        for (made[0..per_token], 0..) |value, index| {
            whole[token * per_token + index] = value;
        }
    }
    // The four tokens' sections concatenate to the case's output section: `token_bytes *
    // token_count == case.input.len` above and `element_count == output_count` price it, so one
    // scan over the gathered operand sees exactly the pairs the four per-token scans saw.
    const values = whole[0..@intCast(case.element_count)];
    return .{
        .report = worst_ulp_difference(values, case.output),
        .moved = moved_pair_mask(values, case.output),
    };
}

test "both walks of mrope.bin rotate to within three sines of ulp of what ggml wrote" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    const heads = [_]u32{ query_heads, key_heads };
    const differing = [_]u32{ 64, 6 };
    const worst_ulp = [_]u32{ 128, 2 };
    const worst_index = [_]u32{ 20_504, 1_330 };
    var walked: u32 = 0;
    var worst_of_both: u32 = 0;
    while (try walk.next()) |case| : (walked += 1) {
        const found = try compare_case(case, heads[walked]);
        try std.testing.expectEqual(differing[walked], found.report.differing_elements);
        try std.testing.expectEqual(worst_ulp[walked], found.report.worst_ulp);
        try std.testing.expectEqual(worst_index[walked], found.report.worst_index);
        if (found.report.worst_ulp > worst_of_both) worst_of_both = found.report.worst_ulp;
        try std.testing.expectEqual(moved_pairs, found.moved);
    }
    try std.testing.expectEqual(@as(u32, 2), walked); // two walks, the query and the key
    try std.testing.expectEqual(mrope_ulp_max, worst_of_both);
}

test "the positions of both walks are the four blocks of four ids the generator wrote" {
    var walk = try sample.OpCases.init(mrope_bin, sample.op_id_mrope);
    const ids = [_]i32{ 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 0, 0, 0 };
    while (try walk.next()) |case| {
        try std.testing.expectEqual(@as(u32, 16), case.aux_count);
        for (0..4) |token| {
            const got = token_positions(case.aux, @intCast(token));
            for (0..4) |dimension| {
                try std.testing.expectEqual(ids[dimension * 4 + token], got[dimension]);
            }
        }
    }
}

test "the ulp distance counts f32 steps, and the bound sits between 128 and 129 of them" {
    const one: f32 = 1.0; // bits 0x3f80_0000, the ulp of this binade is 2^-23
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001))));
    const up_128: f32 = @bitCast(@as(u32, 0x3F80_0080));
    const up_129: f32 = @bitCast(@as(u32, 0x3F80_0081));
    try std.testing.expectEqual(@as(u32, 128), ulp_difference(one, up_128));
    try std.testing.expectEqual(@as(u32, 129), ulp_difference(one, up_129));
    // The bound on both sides of itself, measured against the distance the op is judged by: 128
    // steps fit it and 129 do not, so moving `mrope_ulp_max` by one fails here.
    try std.testing.expect(ulp_difference(one, up_128) <= mrope_ulp_max);
    try std.testing.expect(!(ulp_difference(one, up_129) <= mrope_ulp_max));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 2_130_706_433), ulp_difference(-1.0, 1.0));
    const nan: f32 = unwritten; // what an unwritten output slot holds
    try std.testing.expect(!(ulp_difference(nan, one) <= mrope_ulp_max));
}
```

## Appendix B: `tests/golden/ple_rows_test.zig` (whole file, 474 lines)

```zig
//! The PLE n-gram row lookup of `tests/golden/ops/ple_rows.bin`, the only golden of that
//! directory whose values no ggml graph made. Strata gathers the PLE rows with `ggml_get_rows`
//! in `src/models/qwen4exp.cpp`, `build_inp_ple`, and computes their indices on the host, in
//! `llm_graph_input_ple::set_input` of the same file, "because ggml has no int64 and no xor".
//! `tests/golden/gen/ple_rows.c` ports that loop and records its inputs; this file re-derives
//! them in Zig from the metadata the file itself carries, hands them to the op of
//! `src/ops/ple_rows.zig`, and compares every row that op writes.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectStringEqual = std.testing.expectEqualStrings;
const sample = @import("sample.zig"); // the FNV-1a the other golden tests read their checksums with
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/
const ops = @import("ops"); // `build.zig` points this at `src/ops.zig`

const ops_readme: []const u8 = @embedFile("ops/README.md");

const ple_bytes: []const u8 = ops_table.bytes_of("ple_rows.bin");

/// The case kind this file is named for, the seventh the set declares and the only one of a framing
/// of its own. Units: none.
const ple_op_id: u32 = ops_table.op_id_of("ple_rows.bin");
const ple_header_bytes: u64 = 16;
const case_count: u32 = 4;
/// Heads of one token, `(ple_ngram_size - 1) * ple_heads_per_ngram` of `qwen4exp.cpp`,
/// `load_arch_hparams`. Units: heads.
const head_count: u32 = 16;
/// N-gram size, `qwen4exp.ple.ngram_size`. Units: tokens in one window.
const ngram_size: u32 = 3;
/// Heads that share one mixed value, `qwen4exp.ple.heads_per_ngram`. Units: heads per n-gram.
const heads_per_ngram: u32 = 8;
/// The EOS token id, `qwen4exp.ple.eos_token_id`. Units: token id.
const eos_token_id: u64 = 248_044;
const file_bytes: u64 = 2_440;

const ple_token_count_max: u32 = 4_096;
/// Most heads one case may declare, `LLAMA_MAX_PLE_HEADS` of `llama-hparams.h`. Units: heads.
const ple_head_count_max: u32 = 64;
/// Largest n-gram size one case may declare, `LLAMA_MAX_PLE_NGRAM` of `llama-hparams.h`. Units:
/// tokens in one window.
const ple_ngram_size_max: u32 = 8;

const multipliers = [3]u64{ 23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071 };
const head_offsets = [16]u64{
    0,           20_000_003,  40_000_026,  60_000_059,
    80_000_106,  100_000_165, 120_000_228, 140_000_297,
    160_000_374, 180_000_455, 200_000_548, 220_000_655,
    240_000_802, 260_000_955, 280_001_114, 300_001_275,
};
const head_vocab_sizes = [16]u64{
    20_000_003, 20_000_023, 20_000_033, 20_000_047,
    20_000_059, 20_000_063, 20_000_069, 20_000_077,
    20_000_081, 20_000_093, 20_000_107, 20_000_147,
    20_000_153, 20_000_159, 20_000_161, 20_000_171,
};

/// The token ids of the four cases, concatenated in case order: 1, 2, 12 and 3 of them. Units:
/// token ids. The top id is one below `tokenizer.ggml.tokens`, which counts 248 320.
const case_tokens = [18]i32{
    248_319,
    248_044,
    248_319,
    248_319,
    248_318,
    248_044,
    248_319,
    248_318,
    7,
    248_319,
    248_318,
    0,
    2,
    248_319,
    248_319,
    248_319,
    248_319,
    248_319,
};
/// Tokens of each case, in case order. Units: tokens.
const token_counts = [4]u32{ 1, 2, 12, 3 };
const case_token_max: u32 = 12;
/// FNV-1a of each case's metadata, token and row sections, read off the generated file. The
/// metadata section is the same 288 bytes in all four cases, which is what its one checksum says.
/// Units: bytes hashed.
const meta_checksum: u64 = 2_001_777_482_864_008_788;
const token_checksums = [4]u64{
    6_278_265_707_305_565_622,  5_398_271_517_117_368_569,
    17_120_595_318_182_926_746, 11_238_932_471_982_378_270,
};
const row_checksums = [4]u64{
    8_649_550_402_664_410_508, 12_349_367_902_091_203_800,
    8_106_285_273_187_888_282, 13_581_130_022_190_469_455,
};
/// Rows pinned by value: head 0 of every token of every case, in file order, and head 8 of the
/// three tokens of the repeated-id case. Units: row indices into the shared PLE table.
const head_zero_rows = [18]i32{
    11_864_469,
    9_663_979,
    11_864_469,
    11_864_469,
    5_885_801,
    18_915_814,
    11_864_469,
    5_885_801,
    19_617_904,
    15_366_482,
    5_885_801,
    13_116_004,
    19_204_470,
    5_970_900,
    3_035_822,
    11_864_469,
    3_035_822,
    3_035_822,
};

/// One case as its header prices it: the four counts, and the three sections as byte ranges.
const PleCase = struct {
    op_id: u32, // the case kind this file declares
    token_count: u32, // tokens of this case's sequence
    head_count: u32, // rows gathered per token
    ngram_size: u32, // window length, and the length of the multiplier array
    meta: []const u8, // eos id, multipliers, offsets, vocab sizes, as u64 little-endian
    tokens: []const u8, // token_count i32 values
    rows: []const u8, // token_count x head_count i32 values
};

const PleProgress = struct { case: PleCase, rest: []const u8 };

/// The case at the front of `bytes`, and the bytes after it. The four counts are read first, the
/// two zero guards and the three limits before any length is derived from a count, and the derived
/// length before any slice.
fn read_ple_case(bytes: []const u8) !PleProgress {
    if (bytes.len < ple_header_bytes) return error.TruncatedPleHeader; // bounds the header read
    const case: PleCase = .{
        .op_id = std.mem.readInt(u32, bytes[0..4], .little),
        .token_count = std.mem.readInt(u32, bytes[4..8], .little),
        .head_count = std.mem.readInt(u32, bytes[8..12], .little),
        .ngram_size = std.mem.readInt(u32, bytes[12..16], .little),
        .meta = &.{},
        .tokens = &.{},
        .rows = &.{},
    };
    if (case.op_id != ple_op_id) return error.UnknownPleOp;
    if (case.token_count == 0 or case.head_count == 0 or case.ngram_size == 0) {
        return error.EmptyPleCase;
    }
    if (case.token_count > ple_token_count_max) return error.TooManyPleTokens;
    if (case.head_count > ple_head_count_max) return error.TooManyPleHeads;
    if (case.ngram_size > ple_ngram_size_max) return error.TooManyPleNgrams;
    // Each count is at most its limit, so no product wraps: at the three bounds the case costs
    // 16 + 1_096 + 1_064_960 bytes.
    const meta_bytes: u64 = 8 * (1 + @as(u64, case.ngram_size) + 2 * @as(u64, case.head_count));
    const token_bytes: u64 = 4 * @as(u64, case.token_count);
    const row_bytes: u64 = token_bytes * @as(u64, case.head_count);
    const consumed: u64 = ple_header_bytes + meta_bytes + token_bytes + row_bytes;
    if (consumed > bytes.len) return error.TruncatedPleCase;
    const out: PleCase = .{
        .op_id = case.op_id,
        .token_count = case.token_count,
        .head_count = case.head_count,
        .ngram_size = case.ngram_size,
        .meta = bytes[ple_header_bytes..][0..meta_bytes],
        .tokens = bytes[ple_header_bytes + meta_bytes ..][0..token_bytes],
        .rows = bytes[ple_header_bytes + meta_bytes + token_bytes ..][0..row_bytes],
    };
    assert(consumed == ple_header_bytes + out.meta.len + out.tokens.len + out.rows.len);
    return .{ .case = out, .rest = bytes[@intCast(consumed)..] };
}

/// The `index`th u64 of `bytes`, little-endian. Units: whatever the section holds.
fn u64_at(bytes: []const u8, index: u32) u64 {
    return std.mem.readInt(u64, bytes[index * 8 ..][0..8], .little);
}

/// The `index`th i32 of `bytes`, little-endian. Units: whatever the section holds.
fn i32_at(bytes: []const u8, index: u32) i32 {
    return std.mem.readInt(i32, bytes[index * 4 ..][0..4], .little);
}

/// The rows of `tokens` as the op of `src/ops/ple_rows.zig` makes them, in the order the
/// reference writes its index array, `idx[i * n_heads + h_i]` of `qwen4exp.cpp`,
/// `llm_graph_input_ple::set_input`. The window rule (the token, then its predecessors newest-
/// first, a missing one or an EOS and everything before it reading as the EOS id), the one
/// mixed value per n-gram order shared by `heads_per_ngram` heads, the multiply before the xor
/// and the modulo before the offset add are the op's, and what this file supplies is the case:
/// the token at `index` is handed the `index` ids that stand before it, oldest first.
fn ple_rows(item: PleCase, tokens: []const i32, rows: []i32) !void {
    assert(rows.len == tokens.len * item.head_count); // one row per head of every token
    var factors: [ple_ngram_size_max]u64 = undefined;
    var offsets: [ple_head_count_max]u64 = undefined;
    var vocab: [ple_head_count_max]u64 = undefined;
    for (0..item.ngram_size) |n| factors[n] = u64_at(item.meta, @intCast(1 + n));
    for (0..item.head_count) |head| {
        const at: u32 = @intCast(1 + item.ngram_size + head);
        offsets[head] = u64_at(item.meta, at); // the offsets, then the vocab sizes of the heads
        vocab[head] = u64_at(item.meta, at + item.head_count);
    }
    const params = ops.PleParameters{
        .ngram_size = item.ngram_size,
        .heads_per_ngram = item.head_count / (item.ngram_size - 1), // the block the file prices
        .eos_token_id = u64_at(item.meta, 0),
        .multipliers = factors[0..item.ngram_size],
        .head_offsets = offsets[0..item.head_count],
        .head_vocab_sizes = vocab[0..item.head_count],
    };
    var made: [ple_head_count_max]u32 = undefined;
    var ids: [case_token_max]u32 = undefined;
    assert(tokens.len <= ids.len); // the file's longest case is what this array is sized for
    for (tokens, 0..) |id, index| ids[index] = @bitCast(id); // the id pattern the generator wrote
    for (0..tokens.len) |index| {
        const before: u32 = @intCast(index); // the ids of the sequence that stand behind this one
        try ops.ple_token_rows(
            made[0..item.head_count],
            ids[index],
            ids[0..before],
            params,
        );
        for (0..item.head_count) |head| {
            rows[before * item.head_count + head] = @intCast(made[head]); // the row, as i32
        }
    }
}

test "the file is four cases that tile it, each declaring this model's PLE shape" {
    var rest: []const u8 = ple_bytes;
    var walked: u32 = 0;
    var at: u64 = 0;
    var longest: u32 = 0;
    while (rest.len != 0) : (walked += 1) {
        assert(walked < case_count + 1); // the walk is bounded by the count the file holds
        const progress = try read_ple_case(rest);
        const item = progress.case;
        assert(item.op_id == ple_op_id); // every case names this framing's kind
        assert(item.token_count == token_counts[walked]); // and its own token count
        assert(item.head_count == head_count and item.ngram_size == ngram_size);
        assert(item.meta.len == 8 * (1 + ngram_size + 2 * head_count)); // 288 metadata bytes
        assert(item.rows.len == @as(u64, item.token_count) * head_count * 4);
        longest = @max(longest, item.token_count); // the widest sequence the walk found
        at += ple_header_bytes + item.meta.len + item.tokens.len + item.rows.len;
        rest = progress.rest;
    }
    try expectEqual(case_count, walked);
    try expectEqual(@as(u32, case_token_max), longest);
    try expectEqual(@as(u64, file_bytes), ple_bytes.len);
    try expectEqual(@as(u64, file_bytes), at); // the cases cover the file, no tail
    try expectEqual(@as(u32, 6), ple_op_id);
    try expectEqual(@as(u64, file_bytes), ops_table.entry_of("ple_rows.bin").file_bytes);
}

test "every metadata value the rows are made of is in the file, and the model is not read" {
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |index| {
        const progress = try read_ple_case(rest);
        const item = progress.case;
        rest = progress.rest;
        assert(u64_at(item.meta, 0) == eos_token_id); // the EOS id heads the metadata
        for (0..ngram_size) |n| {
            assert(u64_at(item.meta, @intCast(1 + n)) == multipliers[n]);
        }
        for (0..head_count) |head| {
            const at: u32 = @intCast(1 + ngram_size + head);
            assert(u64_at(item.meta, at) == head_offsets[head]); // the two per-head arrays follow
            assert(u64_at(item.meta, at + head_count) == head_vocab_sizes[head]);
        }
        assert(sample.checksum(item.meta) == meta_checksum);
        assert(sample.checksum(item.tokens) == token_checksums[index]);
        assert(sample.checksum(item.rows) == row_checksums[index]);
        for (0..item.token_count) |token| {
            assert(i32_at(item.tokens, @intCast(token)) ==
                case_tokens[token_at(@intCast(index)) + token]);
        }
    }
    try expect(std.mem.indexOf(u8, ops_readme, "test that re-derives the rows reads no model") !=
        null);
}

/// The index of the first token of case `index` in `case_tokens`. Units: tokens.
fn token_at(index: u32) u32 {
    var offset: u32 = 0;
    for (0..index) |earlier| offset += token_counts[earlier];
    return offset;
}

test "every row equals the row the Zig port of Strata's loop computes" {
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |index| {
        const progress = try read_ple_case(rest);
        const item = progress.case;
        rest = progress.rest;
        var tokens: [case_token_max]i32 = undefined;
        const count: u32 = token_counts[index];
        for (0..count) |token| tokens[token] = i32_at(item.tokens, @intCast(token));
        var rows: [case_token_max * head_count]i32 = undefined;
        try ple_rows(item, tokens[0..count], rows[0 .. count * head_count]);
        for (0..count * head_count) |row| {
            // The whole point of the golden: an M2 port measured bit-exact against these numbers.
            assert(rows[row] == i32_at(item.rows, @intCast(row)));
        }
        for (0..count) |token| {
            assert(i32_at(item.rows, @intCast(token * head_count)) ==
                head_zero_rows[token_at(@intCast(index)) + token]);
        }
    }
}

test "a token with no predecessor and the token right after an EOS hash the same window" {
    const first = try read_ple_case(ple_bytes);
    const long = (try read_ple_case((try read_ple_case(ple_bytes[372..])).rest)).case;
    // Case 0 is one token: both predecessors are missing, so its window is the token and two EOS
    // ids.
    for (0..head_count) |head| {
        assert(i32_at(first.case.rows, @intCast(head)) == i32_at(long.rows, @intCast(head)));
        assert(i32_at(first.case.rows, @intCast(head)) ==
            i32_at(long.rows, @intCast(3 * head_count + head))); // token 3, the one after the EOS
    }
    try expectNotEqualI32(i32_at(long.rows, @intCast(head_count)), i32_at(first.case.rows, 0));
    // An EOS two positions back is what a missing predecessor already is: tokens 1 and 4 of case 2
    // carry the same window, and the EOS at token 2 cuts nothing else at ngram_size 3.
    for (0..head_count) |head| {
        assert(i32_at(long.rows, @intCast(head_count + head)) ==
            i32_at(long.rows, @intCast(4 * head_count + head)));
    }
    // A token whose own id is the EOS hashes its own window, not the EOS-only one: case 1 is
    // exactly that token followed by the top id.
    const eos_case = (try read_ple_case(ple_bytes[372..])).case;
    assert(i32_at(eos_case.rows, 0) == 9_663_979);
    assert(i32_at(eos_case.rows, 0) != i32_at(first.case.rows, 0));
    assert(i32_at(eos_case.rows, head_count) == i32_at(first.case.rows, 0));
}

fn expectNotEqualI32(a: i32, b: i32) !void {
    try expect(a != b); // the two rows differ, whatever the bound
}

test "every row of every head lies inside that head's own range" {
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |_| {
        const progress = try read_ple_case(rest);
        const item = progress.case;
        rest = progress.rest;
        var widest: u64 = 0;
        for (0..item.token_count * head_count) |row| {
            const head: u32 = @intCast(row % head_count);
            const signed: i64 = i32_at(item.rows, @intCast(row));
            assert(signed >= 0); // a row index is never negative: the offset is added, not xored
            const value: u64 = @intCast(signed);
            assert(head_offsets[head] <= value); // the offset is added last, never subtracted
            assert(value < head_offsets[head] + head_vocab_sizes[head]); // the modulo is the head's
            widest = @max(widest, value - head_offsets[head]);
        }
        assert(widest < head_vocab_sizes[0]);
    }
}

test "the 2-gram heads and the 3-gram heads of one token hold different mixed values" {
    const last = (try read_ple_case(ple_bytes[1932..])).case; // one id, three times
    assert(i32_at(last.rows, 0) == 11_864_469);
    assert(i32_at(last.rows, heads_per_ngram) == 176_514_610);
    assert(i32_at(last.rows, head_count - 1) == 309_928_373);
    assert(i32_at(last.rows, head_count) == 3_035_822);
    assert(i32_at(last.rows, 2 * head_count - 1) != i32_at(last.rows, head_count - 1));
    try expectEqual(last.head_count, (last.ngram_size - 1) * heads_per_ngram);
}

test "a case with an empty section, an unknown kind or a count past a limit is refused" {
    // A header of each framing's own size is enough for these: every guard answers before a section
    // is priced, so a short buffer cannot be what refuses.
    var header: [ple_header_bytes]u8 = undefined;
    write_header(&header, 0, 4, 16, 3);
    try expectError(error.UnknownPleOp, read_ple_case(&header));
    write_header(&header, 6, 0, 16, 3);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 0, 3);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 16, 0);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    // The zero guards run before the limit guards: this header is both empty and over the token
    // limit, and answers with the empty case's error.
    write_header(&header, 6, ple_token_count_max + 1, 0, 3);
    try expectError(error.EmptyPleCase, read_ple_case(&header));
    // Each limit on both sides of its bound, a 16-byte buffer throughout: at the bound the answer
    // is the short read, spelled with the limit itself so it moves with the limit; one past the
    // bound it is the count, spelled as a literal, so a bound moved by one stops refusing the
    // header that sits one past the bound this file was written for.
    write_header(&header, 6, ple_token_count_max, 16, 3);
    try expectError(error.TruncatedPleCase, read_ple_case(&header));
    write_header(&header, 6, 4_097, 16, 3);
    try expectError(error.TooManyPleTokens, read_ple_case(&header));
    write_header(&header, 6, 4, ple_head_count_max, 3);
    try expectError(error.TruncatedPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 65, 3);
    try expectError(error.TooManyPleHeads, read_ple_case(&header));
    write_header(&header, 6, 4, 16, ple_ngram_size_max);
    try expectError(error.TruncatedPleCase, read_ple_case(&header));
    write_header(&header, 6, 4, 16, 9);
    try expectError(error.TooManyPleNgrams, read_ple_case(&header));
    write_header(&header, 6, 4_097, 65, 3);
    try expectError(error.TooManyPleTokens, read_ple_case(&header));
    write_header(&header, 6, 4, 65, 9);
    try expectError(error.TooManyPleHeads, read_ple_case(&header));
    const first_len: u32 = 372; // bytes of the real first case
    for ([_]u32{ 16 + 8, 16 + 288 + 4 - 1, first_len - 1 }) |cut| {
        try expectError(error.TruncatedPleCase, read_ple_case(ple_bytes[0..cut]));
    }
    try expectError(error.TruncatedPleHeader, read_ple_case(ple_bytes[0 .. ple_header_bytes - 1]));
    try expectError(error.TruncatedPleCase, read_ple_case(ple_bytes[1932 .. file_bytes - 1]));
    var rest: []const u8 = ple_bytes;
    for (0..case_count) |index| {
        const progress = try read_ple_case(rest);
        assert(progress.case.token_count == token_counts[index]);
        rest = progress.rest;
    }
    try expectEqual(@as(u64, 0), rest.len); // the four cases cover the file
    try expectError(error.TruncatedPleHeader, read_ple_case(rest));
}

fn write_header(into: []u8, op_id: u32, tokens: u32, heads: u32, grams: u32) void {
    std.mem.writeInt(u32, into[0..4], op_id, .little);
    std.mem.writeInt(u32, into[4..8], tokens, .little);
    std.mem.writeInt(u32, into[8..12], heads, .little);
    std.mem.writeInt(u32, into[12..16], grams, .little);
}

test "neither framing can read the other's cases" {
    // The second framing reads a file of its own kinds; this file declares the seventh kind, so its
    // header is refused before any section is measured.
    var walk = try sample.OpCases.init(ple_bytes, sample.op_id_hc_mix);
    try expectError(error.UnknownOp, walk.next());
    try expectError(error.UnknownOp, sample.read_op_case(ple_bytes, sample.op_id_mrope));
    try expectError(error.UnknownPleOp, read_ple_case(ops_table.bytes_of("mrope.bin")));
    try expectError(error.UnknownPleOp, read_ple_case(ops_table.bytes_of("hc_mix.bin")));
}

test "the generated README states this file's framing, counts and rows" {
    // The needles are quoted from the regenerated README, one per number-bearing sentence.
    const heading = "## PLE n-gram row lookup (the third framing)";
    try expect(std.mem.indexOf(u8, ops_readme, heading) != null);
    try expectStringEqual(
        "The 10 .bin files this run writes cost 2839684 bytes in all.",
        ops_table.total_sentence,
    );
    try expect(std.mem.indexOf(u8, ops_readme, ops_table.total_sentence) != null);
    const needles = [_][]const u8{
        "`op_id` | `u32` | the case kind, `6`; the second framing's kinds are `0` to `5`",
        "n-gram size 3\n(`qwen4exp.ple.ngram_size`, qwen4exp.cpp:85), heads per n-gram 8",
        "(`qwen4exp.ple.heads_per_ngram`, :86), heads 16 as (ngram_size - 1) x",
        "heads_per_ngram at :95, and the EOS token id 248044",
        "(`qwen4exp.ple.eos_token_id`, :88). All three arrays are uint64 arrays in the shard,",
        "src/llama-hparams.h:322-323 only after that check, while `ple_layer_multipliers` stays",
        "multipliers: 23703573157769 20109073645365 8052911324071",
        "head 0: 0, 20000003, 20000003",
        "head 15: 300001275, 20000171, 320001446",
        "`tokenizer.ggml.tokens` of the shard counts 248320 ids, so the highest id this",
        "file records, `248319`, is one below that size.",
        "| 0 | 1 | 248319 | 16 | 11864469 | 176514610 |",
        "| 1 | 2 | 248044 248319 | 32 | 9663979 | 170054832 |",
        "| 2 | 12 | 248319 248318 248044 248319 248318 7 248319 248318 0 2 248319 248319 | 192 |",
        "| 192 | 11864469 | 176514610 |",
        "| 3 | 3 | 248319 248319 248319 | 48 | 11864469 | 176514610 |",
        "One case costs 16 + 8 x (1 + ngram_size + 2 x head_count) + 4 x token_count x",
        "every row index of `ple_rows.bin`, which Strata computes on the host because",
    };
    for (needles) |needle| {
        try expect(std.mem.indexOf(u8, ops_readme, needle) != null);
    }
    const at_heading = std.mem.indexOf(u8, ops_readme, heading).?;
    const at_table = std.mem.indexOf(u8, ops_readme, "| case | tokens | token ids | rows |").?;
    const at_total = std.mem.indexOf(u8, ops_readme, ops_table.total_sentence).?;
    assert(at_heading < at_table and at_table < at_total); // the section sits where it reads
}
```

## Appendix C: `tests/golden/matvec_test.zig` (whole file, 256 lines)

```zig
//! The matvec goldens: the five cases of `tests/golden/ops/matvec.bin`, one per quantized
//! format, each one's operand pair handed to `src/ops/matvec.zig` and its rows compared with the
//! two halves of that case's output section - bit for bit against the exact half, and within the
//! bound the README records per format against ggml's own half, because ggml quantizes the input
//! vector to the format's `vec_dot_type` before it multiplies.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const TensorType = quant.TensorType;
const sample = @import("sample.zig"); // the case reader, and the limits the buffers are sized by
const compare = @import("compare.zig"); // the case tables and the shared comparison helpers

const files = compare.files; // this golden is the second file of the table, with five cases
const matvec_cases = compare.matvec_cases;
const f32_at = compare.f32_at; // the helpers another test file also calls
const f32_values = compare.f32_values;
const count_differences = compare.count_differences;
const unwritten = compare.unwritten;

const Tensor = @import("ops").Tensor; // the tensor pair `matvec` is handed, from `src/ops.zig`
const matvec = @import("ops").matvec; // the third op of the area: `src/ops/matvec.zig`
// The five matvec cases of `matvec.bin` hold ggml's `row_count` values first and C's
// `exact_dots` after them, and `src/ops/matvec.zig` runs that second arithmetic, so its output is
// pinned bit against the second half.
const MatvecBound = struct {
    kind: TensorType,
    relative_max: f64, // the README's figure, printed `%.6g` by `tests/golden/gen/matvec.c`
    rounding: f64, // half the width of the place that `%.6g` rounds to, in relative units
};
const matvec_bounds = [_]MatvecBound{
    .{ .kind = .q4_k, .relative_max = 0.0426469, .rounding = 5.0e-8 },
    .{ .kind = .q6_k, .relative_max = 0.0938878, .rounding = 5.0e-8 },
    .{ .kind = .iq3_s, .relative_max = 0.0325599, .rounding = 5.0e-8 },
    .{ .kind = .iq4_xs, .relative_max = 0.027051, .rounding = 5.0e-8 },
    .{ .kind = .bf16, .relative_max = 0.00478936, .rounding = 5.0e-9 },
};

comptime {
    // One bound per matvec case, in the order `matvec_cases` holds them.
    assert(matvec_bounds.len == matvec_cases.len);
    assert(matvec_bounds.len == sample.case_count_max);
    for (matvec_bounds, matvec_cases) |bound, case| {
        assert(bound.kind == case.kind); // the bound belongs to the format, not to a row
        assert(bound.relative_max > 0.0); // a bound of zero would pin an op that equals ggml
        assert(bound.rounding > 0.0 and bound.rounding < bound.relative_max / 100.0);
    }
}

/// Test helper: the operand `a` of a matvec case as the `model_files` pair `matvec` is handed:
/// the case's block bytes, and the shape its header declares.
fn matvec_operand_a(
    case: sample.Case,
    bytes: []const u8,
) Tensor {
    assert(bytes.len == case.tensor_bytes); // Precondition: the case's whole operand `a`
    return .{
        .info = .{
            .name = "matvec operand a",
            .dimensions = .{ case.vector_elements, case.row_count, 1, 1 },
            .dimension_count = 2,
            .tensor_type = case.tensor_type,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// Test helper: the four byte sections of the case that starts at `position` in the file. The
/// offsets come from the header the reader has already checked, which is what keeps these slices
/// inside the embedded bytes.
const MatvecSections = struct {
    a: []const u8,
    b: []const u8,
    ggml: []const u8, // ggml's `row_count` values
    exact: []const u8, // `exact_dots`' `row_count` values
};
fn matvec_sections(file: []const u8, position: u64, case: sample.Case) MatvecSections {
    assert(case.output_values == 2 * case.row_count); // Precondition: two halves of `row_count`
    const a_start: u64 = position + sample.case_header_bytes;
    const b_start: u64 = a_start + case.tensor_bytes;
    const output_start: u64 = b_start + case.vector_bytes;
    const half: u64 = case.row_count * sample.f32_bytes_per_element;
    return .{
        .a = file[a_start..][0..case.tensor_bytes],
        .b = file[b_start..][0..case.vector_bytes],
        .ggml = file[output_start..][0..half],
        .exact = file[output_start + half ..][0..half],
    };
}

/// Test helper: the largest relative difference between `got` and `exact` over the values whose
/// exact value is not zero - the quantity `largest_relative_difference` of `ops_common.h` measures.
fn largest_relative_difference(got: []const f32, exact: []const f32) struct { f64, u32 } {
    assert(got.len == exact.len and got.len > 0); // Precondition: one value per row
    var largest: f64 = 0.0;
    var compared: u32 = 0;
    for (got, exact) |ggml_value, exact_value| {
        const want: f64 = @floatCast(exact_value);
        if (want == 0.0) continue; // a zero exact value has no relative difference to state
        const difference: f64 = @abs((@as(f64, ggml_value) - want) / want);
        if (difference > largest) largest = difference;
        compared += 1;
    }
    return .{ largest, compared };
}

test "the matvec op reproduces the exact half of every matvec case bit for bit" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        try matvec(rows, operand, 0, vector, &scratch);
        try std.testing.expectEqual(@as(u32, 0), count_differences(rows, at.exact));
        for (rows) |value| try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        for (scratch[0..one.vector_elements]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) != 0xFFFF_FFFF);
        }
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}

test "the matvec op matches ggml's own rows within the bound its README records" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_row_count_max]f32 = undefined;
    var ggml: [sample.case_row_count_max]f32 = undefined;
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        f32_values(at.b, x[0..one.vector_elements]);
        const operand = matvec_operand_a(one, at.a);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        try matvec(rows, operand, 0, vector, &scratch);
        f32_values(at.ggml, ggml[0..one.row_count]);
        const measured = largest_relative_difference(ggml[0..one.row_count], rows);
        const difference: f64 = measured[0];
        const bound = matvec_bounds[walked];
        assert(bound.kind == one.tensor_type); // the walk is in the table's order
        if (difference > bound.relative_max + bound.rounding) {
            std.debug.print("matvec {s}: ggml differs by {d}, the bound is {d}\n", .{
                @tagName(one.tensor_type), difference, bound.relative_max,
            });
            return error.GgmlBoundExceeded;
        }
        // This is what keeps the recorded bound from being slack this op sits far inside: the
        // measured distance agrees with it.
        try std.testing.expectApproxEqAbs(bound.relative_max, difference, bound.rounding);
        try std.testing.expectEqual(one.row_count, measured[1]);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
}

test "matvec refuses a short vector, a short scratch and a row past a golden case" {
    const file = files[1];
    var x: [sample.case_vector_elements_max]f32 = undefined;
    var scratch: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var made: [sample.case_row_count_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        const operand = matvec_operand_a(one, at.a);
        f32_values(at.b, x[0..one.vector_elements]);
        const vector: []const f32 = x[0..one.vector_elements];
        const rows: []f32 = made[0..one.row_count];
        @memset(&made, unwritten);
        // One element short of a row, and a whole row of scratch: the vector's length answers.
        try std.testing.expectError(
            error.VectorLengthMismatch,
            matvec(rows, operand, 0, x[0 .. one.vector_elements - 1], &scratch),
        );
        // A whole vector, a scratch one element short of a row, and a `first_row` past the case:
        // the scratch answers, which is what tells the two refusals apart.
        try std.testing.expectError(
            error.ScratchTooSmall,
            matvec(
                rows,
                operand,
                99,
                vector,
                scratch[0 .. one.vector_elements - 1],
            ),
        );
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(rows, operand, 99, vector, &scratch),
        );
        for (made[0..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        @memset(&made, unwritten);
        const last: []f32 = made[0..1];
        try matvec(last, operand, one.row_count - 1, vector, &scratch);
        const at_last: u64 = (one.row_count - 1) * sample.f32_bytes_per_element;
        try std.testing.expectEqual(f32_at(at.exact, at_last), last[0]);
        try std.testing.expectError(
            error.RowOutOfRange,
            matvec(last, operand, one.row_count, vector, &scratch),
        );
        for (made[1..one.row_count]) |value| {
            try std.testing.expect(@as(u32, @bitCast(value)) == 0xFFFF_FFFF);
        }
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
    }
}

// The two halves of a case's output section, told apart here because the generator wrote both: the
// first is ggml's `row_count` rows of `ggml_mul_mat`, the second is C's `exact_dots` over the same
// operands. They are equal nowhere in this file, which is why the op test above pins ggml's half to
// a per-format bound and the exact half bit for bit.
test "the two output halves of every matvec case differ byte for byte" {
    const file = files[1]; // `matvec.bin`, the second of the three case-framing files
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        const at = matvec_sections(file.bytes, position, one);
        var differs: u32 = 0;
        var row: u32 = 0;
        while (row < one.row_count) : (row += 1) {
            const offset: u64 = row * sample.f32_bytes_per_element;
            if (f32_at(at.ggml, offset) != f32_at(at.exact, offset)) differs += 1;
        }
        try std.testing.expectEqual(one.row_count, differs);
        try std.testing.expect(sample.checksum(at.ggml) != sample.checksum(at.exact));
        position += sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, matvec_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
```

## Appendix D: `tests/golden/dequantize_test.zig` (whole file, 218 lines)

```zig
//! The dequantized values of the golden samples in `tests/golden/quant/`, compared with what ggml
//! wrote for the same bytes. Every sample is walked, its block bytes run through
//! `quant.dequantize`, and each value set against the sample's own f32 by bit pattern rather than
//! by numeric equality, because the synthetic samples carry NaNs and a negative zero, which a
//! numeric comparison either refuses or waves through. What the framing of these files means is
//! `framing_test.zig`'s to check; this file reads the bytes that framing describes.

const std = @import("std");
const assert = std.debug.assert;
const quant = @import("quant"); // `build.zig` points this at the area root that re-exports it
const sample = @import("sample.zig"); // the sample header reader, shared with the framing tests

const samples_f32 = @embedFile("quant/f32.bin");
const samples_f16 = @embedFile("quant/f16.bin");
const samples_bf16 = @embedFile("quant/bf16.bin");
const samples_q8_0 = @embedFile("quant/q8_0.bin");
const samples_q2_0 = @embedFile("quant/q2_0.bin");
const samples_q4_k = @embedFile("quant/q4_k.bin");
const samples_q5_k = @embedFile("quant/q5_k.bin");
const samples_q6_k = @embedFile("quant/q6_k.bin");
const samples_iq4_nl = @embedFile("quant/iq4_nl.bin");
const samples_iq4_xs = @embedFile("quant/iq4_xs.bin");
const samples_iq3_xxs = @embedFile("quant/iq3_xxs.bin");
const samples_iq3_s = @embedFile("quant/iq3_s.bin");
const samples_iq2_s = @embedFile("quant/iq2_s.bin");

// The five IQ lookup tables, as ggml's own arrays hold them: raw little-endian elements, no header.
const golden_kmask_iq2xs = @embedFile("quant/tables/kmask_iq2xs.bin");
const golden_ksigns_iq2xs = @embedFile("quant/tables/ksigns_iq2xs.bin");
const golden_iq3xxs_grid = @embedFile("quant/tables/iq3xxs_grid.bin");
const golden_iq3s_grid = @embedFile("quant/tables/iq3s_grid.bin");
const golden_iq2s_grid = @embedFile("quant/tables/iq2s_grid.bin");

/// The largest golden file, `f32.bin`. Units: bytes. Sizes the buffer a corrupt-input test copies
/// a whole file into.
const largest_file_bytes: u64 = 65_568;

comptime {
    // The thirteen files, at their lengths on disk: a sample section is 16 header bytes plus the
    // blocks plus 4 bytes per element, so a length here pins how many samples a file holds.
    assert(samples_f32.len == 65_568);
    assert(samples_f16.len == 49_242);
    assert(samples_bf16.len == 49_242);
    assert(samples_q8_0.len == 41_504); // 16 + 4352 + 16384, then 16 + 4352 + 16384
    assert(samples_q2_0.len == 35_104); // 16 + 1152 + 16384, then 16 + 1152 + 16384
    assert(samples_q4_k.len == 37_408); // 16 + 2304 + 16384, then 16 + 2304 + 16384
    assert(samples_q5_k.len == 38_432); // 16 + 2816 + 16384, then 16 + 2816 + 16384
    assert(samples_q6_k.len == 39_520); // 16 + 3360 + 16384, then 16 + 3360 + 16384
    assert(samples_iq4_nl.len == 37_408); // 16 + 2304 + 16384, then 16 + 2304 + 16384
    assert(samples_iq4_xs.len == 37_152); // 16 + 2176 + 16384, then 16 + 2176 + 16384
    assert(samples_iq3_xxs.len == 35_936); // 16 + 1568 + 16384, then 16 + 1568 + 16384
    assert(samples_iq3_s.len == 36_320); // 16 + 1760 + 16384, then 16 + 1760 + 16384
    assert(samples_iq2_s.len == 35_424); // 16 + 1312 + 16384, then 16 + 1312 + 16384
    // The element limit is also the out buffer's size, in bytes.
    assert(sample.element_count_max * sample.f32_bytes_per_element == 16_384);
}

/// What one walk over a golden file covered. Units: samples, and elements compared.
const Walk = struct { samples: u32, elements: u64 };

/// One golden file: its bytes, the format its name names, and the sample and element counts
/// measured off that file. Units: samples, and elements.
const Golden = struct {
    bytes: []const u8,
    kind: quant.TensorType,
    samples: u32,
    elements: u64,
};

/// Every value of one sample against the bits ggml wrote for it, by pattern rather than by value,
/// so a NaN payload and a negative zero count as the differences they are. It prints each one
/// unless `quiet` is true, which is what a test that expects only that some value disagrees passes.
fn compare_sample(out: []const f32, values: []const u8, sample_index: u32, quiet: bool) u32 {
    var mismatches: u32 = 0;
    for (out, 0..) |element, index| {
        const base = index * sample.f32_bytes_per_element;
        const expected: u32 = std.mem.readInt(u32, values[base..][0..4], .little);
        const made: u32 = @bitCast(element);
        if (expected != made) {
            mismatches += 1;
            if (quiet) continue; // the caller expects a disagreement, it does not read it
            std.debug.print(
                "sample {d} element {d}: expected {x:0>8}, dequantized {x:0>8}\n",
                .{ sample_index, index, expected, made },
            );
        }
    }
    return mismatches;
}

/// Every sample of `all`, dequantized and compared: the walk ends only when nothing is left,
/// so a cut tail or trailing junk fails here. `quiet` reaches `compare_sample`: pass true unless
/// the test's expectation is that every value of the file agrees.
fn check_file(all: []const u8, kind: quant.TensorType, quiet: bool) !Walk {
    var walk = try sample.Samples.init(all, kind); // the framing guards, an empty file included
    var out: [sample.element_count_max]f32 = undefined;
    var totals: Walk = .{ .samples = 0, .elements = 0 };
    var mismatches: u32 = 0;
    while (try walk.next()) |one| {
        const row: []f32 = out[0..one.element_count];
        try quant.dequantize(one.tensor_type, one.block_bytes, row);
        mismatches += compare_sample(row, one.value_bytes, totals.samples, quiet);
        totals.samples += 1;
        totals.elements += one.element_count;
    }
    if (mismatches != 0) return error.ValueMismatch; // one mismatch is enough, all are printed
    return totals;
}

const golden = [_]Golden{
    .{ .bytes = samples_f32, .kind = .f32, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_f16, .kind = .f16, .samples = 3, .elements = 8_199 },
    .{ .bytes = samples_bf16, .kind = .bf16, .samples = 3, .elements = 8_199 },
    .{ .bytes = samples_q8_0, .kind = .q8_0, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q2_0, .kind = .q2_0, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q4_k, .kind = .q4_k, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q5_k, .kind = .q5_k, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_q6_k, .kind = .q6_k, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq4_nl, .kind = .iq4_nl, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq4_xs, .kind = .iq4_xs, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq3_xxs, .kind = .iq3_xxs, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq3_s, .kind = .iq3_s, .samples = 2, .elements = 8_192 },
    .{ .bytes = samples_iq2_s, .kind = .iq2_s, .samples = 2, .elements = 8_192 },
};

comptime {
    assert(golden.len == 13);
    for (golden) |file| {
        assert(file.bytes.len <= largest_file_bytes); // the corrupt-input buffer holds any of them
        assert(file.bytes.len > file.elements * sample.f32_bytes_per_element);
    }
}

test "all samples of the thirteen walked formats dequantize to the values ggml wrote, bit for bit" {
    for (golden) |file| {
        const walked: Walk = try check_file(file.bytes, file.kind, false);
        try std.testing.expectEqual(file.samples, walked.samples);
        try std.testing.expectEqual(file.elements, walked.elements);
    }
}

test "a flipped value byte is a mismatch, and the walk names the format it belongs to" {
    for (golden) |file| {
        var buffer: [largest_file_bytes]u8 = undefined;
        @memcpy(buffer[0..file.bytes.len], file.bytes);
        const whole: []const u8 = buffer[0..file.bytes.len];
        // The last byte of every file is the top byte of the last value of its last sample: for
        // `f16.bin` that is the 0x47 of ggml's 65504.0.
        buffer[whole.len - 1] ^= 0x01;
        try std.testing.expectError(error.ValueMismatch, check_file(whole, file.kind, true));
    }
}

test "a flipped block byte is a mismatch too, so the blocks really are what is read" {
    for (golden) |file| {
        var buffer: [largest_file_bytes]u8 = undefined;
        @memcpy(buffer[0..file.bytes.len], file.bytes);
        buffer[sample.header_bytes] ^= 0xFF;
        const whole: []const u8 = buffer[0..file.bytes.len];
        try std.testing.expectError(error.ValueMismatch, check_file(whole, file.kind, true));
    }
}

test "a sample over the element limit is refused, not read into a row of its size" {
    // `f32.bin` in a buffer of its own size, its first header declaring `element_count_max + 1` =
    // 4_097 elements and the 4_097 * 4 = 16_388 bytes that count prices: the limit is the only
    // thing between this header and the row of 4_097 elements that `out` cannot hold.
    var buffer: [largest_file_bytes]u8 = undefined;
    @memcpy(&buffer, samples_f32);
    const declared: u32 = sample.element_count_max + 1;
    std.mem.writeInt(u32, buffer[4..8], declared, .little);
    std.mem.writeInt(u64, buffer[8..16], declared * sample.f32_bytes_per_element, .little);
    try std.testing.expectError(error.TooManyElements, check_file(&buffer, .f32, true));
}

test "every entry of every IQ lookup table is the entry ggml's own array holds" {
    comptime {
        assert(golden_kmask_iq2xs.len == 8);
        assert(golden_ksigns_iq2xs.len == 128);
        assert(golden_iq3xxs_grid.len == 1024);
        assert(golden_iq3s_grid.len == 2048);
        assert(golden_iq2s_grid.len == 8192);
        assert(golden_iq2s_grid.len > golden_iq3s_grid.len); // the widest grid is the u64 one
    }
    const no_kmask = quant.first_difference(u8, &quant.kmask_iq2xs, golden_kmask_iq2xs);
    const no_ksigns = quant.first_difference(u8, &quant.ksigns_iq2xs, golden_ksigns_iq2xs);
    const no_3xxs = quant.first_difference(u32, &quant.iq3xxs_grid, golden_iq3xxs_grid);
    const no_3s = quant.first_difference(u32, &quant.iq3s_grid, golden_iq3s_grid);
    const no_2s = quant.first_difference(u64, &quant.iq2s_grid, golden_iq2s_grid);
    try std.testing.expectEqual(@as(?u32, null), no_kmask);
    try std.testing.expectEqual(@as(?u32, null), no_ksigns);
    try std.testing.expectEqual(@as(?u32, null), no_3xxs);
    try std.testing.expectEqual(@as(?u32, null), no_3s);
    try std.testing.expectEqual(@as(?u32, null), no_2s);
}

test "one changed table entry is reported at its own index, at both ends of the widest grid" {
    var low_entry: [quant.iq2s_grid.len]u64 = quant.iq2s_grid;
    var high_entry: [quant.iq2s_grid.len]u64 = quant.iq2s_grid;
    var middle_entry: [quant.iq3xxs_grid.len]u32 = quant.iq3xxs_grid;
    var sign_entry: [quant.ksigns_iq2xs.len]u8 = quant.ksigns_iq2xs;
    low_entry[0] ^= 1;
    high_entry[quant.iq2s_grid.len - 1] ^= 1;
    middle_entry[quant.iq3xxs_grid.len / 2] ^= 0x100;
    sign_entry[1] ^= 0x80;
    comptime {
        assert(quant.iq2s_grid.len - 1 == 1023); // the last entry of the widest grid
        assert(quant.iq3xxs_grid.len / 2 == 128); // and the middle of the 3-bit one
    }
    const low = quant.first_difference(u64, &low_entry, golden_iq2s_grid);
    const high = quant.first_difference(u64, &high_entry, golden_iq2s_grid);
    const middle = quant.first_difference(u32, &middle_entry, golden_iq3xxs_grid);
    const signs = quant.first_difference(u8, &sign_entry, golden_ksigns_iq2xs);
    try std.testing.expectEqual(@as(?u32, 0), low);
    try std.testing.expectEqual(@as(?u32, 1023), high);
    try std.testing.expectEqual(@as(?u32, 128), middle);
    try std.testing.expectEqual(@as(?u32, 1), signs);
}
```

