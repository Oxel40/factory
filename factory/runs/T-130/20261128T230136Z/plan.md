PLAN
## T-130: Comments in the golden test harness, part 3: dense attention: fewer, and cite functions, not lines

## 1. Goal

Bring `tests/golden/dense_attn_test.zig` to TigerStyle commenting: no comment cites a reference line
number, every ported block cites its reference file and function once, and the file's comment-only
lines fall by at least half. Appendix A is the whole swept file; the code in it is byte-identical to
the base once comments are stripped.

## 2. Assumptions

- The task lists one file, so the sweep is that file alone. No other golden test, no `src/` file, and
  no `.bin` or `tests/golden/ops/README.md` changes.
- `path:N` inside a string literal is test data and stays: the three hits at the base
  (`"ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849"`,
  `"third_party/strata-llama/src/llama-context.cpp:3732-3738"`, and the four bare `:2660`-style
  needles of the README test) are the needles that pin the generated README, and the acceptance
  blanks string literals before counting.
- Comment-only means `^[[:space:]]*//`, the acceptance's own grep. A trailing comment on a code line
  is stripped the same way, so its removal does not count toward the fall; the fall is reached by
  deleting whole comment lines.
- Kept comments are cut to shorter whole sentences or deleted; a kept base sentence keeps its words.
  No comment is reworded to dress up a claim (§9).
- `fitness/symbols.sh` lists one bad name at the base, `src/cli/inspect.zig:134 dual_hidden_size`,
  which is not in the listed file, so there is no symbol in scope to fix. The names this sweep *adds*
  are new claims and each was grepped in Strata first (§4).

## 3. Files

| File | Change | Comment-only lines base → after |
| --- | --- | --- |
| `tests/golden/dense_attn_test.zig` | comments only; Appendix A is the whole file (924 lines) | 211 → 102 |

109 comment-only lines go, a 51.7 % fall; the acceptance bar is at most 105. The file's total line
count goes 1033 → 924.

## 4. Design

**No declaration changes.** The file's 16 `fn` declarations, 15 `test "..."` names, every constant,
every literal and every statement are untouched: `sed -E 's#[[:space:]]*//.*##' <file> | grep .` on
Appendix A is byte-identical to the same pipeline on the base (§7 item 1). Nothing in Appendix A is
new: every name it holds is in the base file, and the only names added anywhere are the four reference
function names in comment text below.

**The seven in-comment citations, and what replaces them.** Each replacement name was grepped in
`/home/erik/Documents/gits/Strata` this session; the paste beside it is what the grep printed.

| Base line | Base citation | Replacement (in the fence) | Verified by |
| --- | --- | --- | --- |
| 9 | `qwen4exp.cpp:849-852` | deleted; the header names `llm_graph_context::build_attn_mha`, `ggml_sigmoid`, `ggml_mul` | `2591:ggml_tensor * llm_graph_context::build_attn_mha(` in `third_party/llama.cpp/src/llama-graph.cpp` |
| 83 | `qwen4exp.cpp:838` | `/// The \`kq_scale\` of qwen4exp.cpp, \`llama_model_qwen4exp::graph::build_layer_attn\`.` | `775:ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(` in `third_party/strata-llama/src/models/qwen4exp.cpp`, whose body holds `const float kq_scale = ...` |
| 96 | `qwen4exp.cpp:849-852` | deleted with the sentence around it | as line 83 |
| 288 | `ggml/src/ggml-cpu/ops.cpp:5647, :5655` | `/// Ported from ggml-cpu/ops.cpp, \`ggml_compute_forward_soft_max_f32\`` | `5584:static void ggml_compute_forward_soft_max_f32(` in `third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` |
| 330 | `ops.cpp:5682-5683` | `// the f64 sum folded back to f32` on the `@floatCast(1.0 / sum)` line | that function holds `sum = 1.0/sum;` and `ggml_vec_scale_f32(ne00, dp, sum);`, and `ggml/src/ggml-cpu/vec.h:15:typedef double ggml_float;` |
| 357 | `qwen4exp.cpp:849-852` | `/// Ported from qwen4exp.cpp, \`build_layer_attn\`.` in `rederive_case`'s doc | as line 83 |
| 641 | `qwen4exp.cpp:849-852` | deleted; the sentence names the formula `1/(1 + expf(-gate))` | `ggml_sigmoid` and `ggml_mul(ctx0, cur, gate_sigmoid)` sit in that function |

`ggml_compute_forward_soft_max_f32` is the function the `rederive_head` doc describes because its body
holds the three steps that doc lists: `const float slope = (max_bias > 0.0f) ? ... : 1.0f;` (the
generator passes `max_bias` 0, so `slope` is 1.0), `ggml_vec_scale_f32(ne00, wp, scale)` (the
`kq_scale`), `wp[i] += slope*mp_f32[i];` (the mask added), and `ggml_float sum = ...` over
`ggml_vec_soft_max_f32` (the `double` sum of the exponentials).

**What is deleted and why.** The base comments fall in four classes, and each class is handled the
same way:

1. *Restating the line under it.* The `// the readers of this file take a u32 case index` line above
   every `@intCast(case_index, ...)`, the `// 6 144` and `// 3 584 values` glosses of a computed
   constant, the `// the first case's input section` above `input_at(...)`, the `// the input section,
   not the aux section next to it` above an `input_part` call. All deleted, whole line or the trailing
   comment.
2. *Restating a doc comment inside the body.* The 11-line walkthrough of the file's own byte layout
   inside `the byte map puts Q, the gate, K and V at the offsets the README records`, and the
   `// one head's worth, the value at 6 and the value at 12 differ` pair of `// 1.0f then 2.0f`.
3. *A doc comment longer than the function.* The nine `/// Test helper: the index`th f32 ...` one- and
   two-liners over the readers (`at`, `input_at`, `aux_at`, `output_at`, `input_part`, `aux_section`,
   `output_section`, `case_n_kv`, `bits_apart`) say the parameter names in prose; each is deleted, and
   the four that need a fact keep it as one line (the two units of the offsets, and `/// Test helper:
   the KV head mirrored across the group boundary, a wrong mapping to re-derive with.`).
4. *A multi-sentence rationale that the assert already carries.* Kept, but shortened to the two lines
   that state the claim and the edit that would break it: the pinned constants, the tie rule, the
   mask/padding claims. None of the kept sentences is longer than the code it explains by more than
   three lines.

Nothing is deleted that a reviewer needs to see why a fixture is what it is: the ulp-bound pins, the
`unwritten` sentinel, the two-ulp tie fixture, the mask `-inf` fixture, and the exchanged-head fixture
keep their rationale, in fewer lines.

**Invariants the swept file must keep.** Every comment block ends its last line with a period; no line
exceeds 100 columns; no comment contains `path:N`; the README needle table keeps all 23 literals
untouched and in base order.

## 5. Template

`tests/golden/gdn_step_test.zig` and `tests/golden/ops_test.zig` were swept the same way in T-129 and
hold the style this file copies: a `//!` header naming the generator and the reference function, one
`///` doc per helper with units and, for ported code, `Ported from <file>, <function>.`. The exact
form to copy is `tests/golden/ops_test.zig`'s `ggml_compute_forward_*` doc citations; the file's own
base already has the pattern at `/// Test helper: ... Ported from ...` in `rederive_head`'s base doc —
the sweep keeps that shape and drops the line numbers.

## 6. Steps

1. `git rev-parse --short HEAD` → `643ec50`, the task base. Copy Appendix A over
   `tests/golden/dense_attn_test.zig`. Nothing else is touched.
2. Code identity: `diff <(sed -E 's#[[:space:]]*//.*##' <base-file> | grep .) <(sed -E
   's#[[:space:]]*//.*##' tests/golden/dense_attn_test.zig | grep .)` prints nothing. Measured in
   scratch: it printed nothing.
3. Citation grep, the acceptance's own: `sed -E 's#"([^"\\]|\\.)*"#""#g'
   tests/golden/dense_attn_test.zig | grep '//' | grep -cE
   '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'` → `0`. Measured: `0`.
4. Comment count: `grep -c '^[[:space:]]*//' tests/golden/dense_attn_test.zig` → `102` against the
   base's `211`. Measured: `102`.
5. `zig fmt --check tests/golden/dense_attn_test.zig` exits 0, and `awk 'length > 100'` over the file
   prints nothing. Measured: both clean.
6. `zig build test` with a `$TMPDIR` cache dir: exit 0, 15 `test "..."` declarations still in the
   file. Measured in scratch: exit 0.
7. `fitness/run.sh . "$TMPDIR/fit"` → `pass: true`, `line_citations` 117 → 110, `comment_ratio` 0.330
   → 0.326. Measured in scratch.
8. The report gives the per-file before/after comment counts of §3: 211 → 102.

## 7. Tests

No test is added, renamed, deleted or reworded: this task changes no code. What the implementer checks
instead, each a measurement, and what it would catch:

1. *Code identity.* `diff <(sed -E 's#[[:space:]]*//.*##' <base> | grep .) <(sed -E
   's#[[:space:]]*//.*##' <after> | grep .)` → empty. Catches any edit inside a statement. Measured
   empty.
2. *Test and declaration counts.* `grep -c '^test "' tests/golden/dense_attn_test.zig` → `15`, and
   `grep -c '^fn ' tests/golden/dense_attn_test.zig` → `16`, both the base's counts. Catches a deleted
   declaration taken for a comment. Measured 15 and 16.
3. *Citations.* The acceptance grep of §6 step 3 → `0`. The raw grep without blanking literals still
   prints exactly the three needle lines of §2, whose text is a string literal: `"ggml_sigmoid(gate)`
   at src/models/qwen4exp.cpp:849",` `"third_party/strata-llama/src/llama-context.cpp:3732-3738",` and
   the four `"ggml_mul_mat(k, q)` at :2660"`-style bare-`:N` needles. Those stay verbatim: they pin
   `tests/golden/ops/README.md`, and editing one breaks `the README records the graph, the head map,
   the mask and the serve profile`.
4. *The needle table is intact.* `grep -c '^        "' tests/golden/dense_attn_test.zig` counts the
   23 table literals; the base and the swept file give the same number.
5. *The kept doc citations resolve.* `grep -rn 'ggml_compute_forward_soft_max_f32'
   /home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` and
   `grep -rn 'build_layer_attn' /home/erik/Documents/gits/Strata/third_party/strata-llama/src/models/qwen4exp.cpp`
   both print a line, so `citations_bad` (gate `<= 0`) and `symbols_bad` (gate `no_increase`) stay
   clean. Measured: the greps in §4's table.
6. *Every comment block resolves.* A block of two or more comment lines ends with a period; the swept
   file has no block ending mid-sentence. Measured clean.

## 8. Fitness

All numbers are from `fitness/run.sh` run twice in this session on one scratch copy at `643ec50`: once
pristine, once with Appendix A applied. Both printed `pass: true`.

| Gate (manifest id) | op | description | base | after Appendix A |
| --- | --- | --- | --- | --- |
| `tests-never-shrink` | `no_decrease` | The number of test declarations never decreases. | 538 | 538 |
| `line-length` | `<= 100` | No line longer than 100 columns. | 100 | 100 |
| `comment-ratio` | `<= 0.335` | Share of non-blank Zig lines in `src/` and `tests/` carrying a comment. | 0.330 | 0.326 |
| `line-citations-never-grow` | `no_increase` | Ported code names its source by file and function, never by line number. | 117 | 110 |
| `citations-never-grow` | `<= 0` | Zero unresolvable citations. | 0 | 0 |
| `symbols-never-grow` | `no_increase` | No new cited name that exists nowhere. | 1 | 1 |
| `no-history-comments` | `<= 0` | Comments say what the code does, not how it came to be. | 0 | 0 |
| `golden-regen` | `== 1` | The committed goldens are what their generator writes. | 1 | 1 |
| `tests` | gate | `zig build test succeeds.` (`test_ok`) | 1 | 1 |

`loc` 27415 → 27306 and `size` follows the deleted comment lines; `assert_density` (2.0923566878980893),
`functions` (406), `density_functions` (314), `fn_lines_max` (65), `asserts` (684) and `tests` (538)
are unchanged because the code is unchanged. `fuzz_edges` read 843 in the base run and 841 in the
appendix run; that count moves between runs of one tree and is `track`, so it is not predicted below.
`mutation_ok` was `null` in both runs.

The risks: a stray deletion inside a statement fails `build`/`tests` and §7 items 1–2; a deleted
README needle literal breaks the README test and `golden-regen`; a `test "..."` name lost to a comment
cut drops `tests` below 538. Each is guarded by §7 items 1–4. `comment_ratio` could *rise* if kept
comments were re-wrapped instead of cut, so §9 forbids it. `line_citations` can only fall, since no
`path:N` is written anywhere in the fence's comments.

```fitness-prediction
{"files": 65, "functions": 406, "tests": 538, "loc": 27306, "fn_lines_max": 65, "line_length_max": 100, "asserts": 684, "assert_density": 2.0923566878980893, "density_functions": 314, "recursive_fns": 0, "usize_count": 0, "todo_count": 0, "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "alloc_untested_files": 0, "fuzz_tests": 6, "unreferenced_files": 0, "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "dependencies": 0, "inspect_real_ok": 1, "fuzz_ok": 1, "fuzz_edges": 841, "golden_regen_ok": 1, "citations_bad": 0, "symbols_bad": 1, "line_citations": 110, "comment_ratio": 0.326, "pub_undocumented": 20}
```

## 9. Out of scope

- Any file outside §3's one row. In particular `src/`, `bench/`, `build.zig`, `tests/golden/compare.zig`,
  `tests/golden/ops_table.zig`, `tests/golden/framing_test.zig`, every other `tests/golden/*_test.zig`,
  `tests/golden/gen/`, `tests/golden/ops/README.md`, and every `.bin`: leave them alone, citations and
  all. `src/cli/inspect.zig:134`'s `dual_hidden_size` is the sweep of another task.
- Any change to code: statements, expressions, identifiers, string literals, `test "..."` names,
  imports, `@embedFile` paths, fixtures, constants, array sizes. §7 item 1 fails if one moves.
- Editing, reordering or deleting a `path:N` inside a string literal (the needle table named in §2 and
  §7 item 3), or regenerating a README or a golden.
- No new comment. Appendix A is the whole file: if a line is not in it, do not write it. Do not
  re-wrap a kept sentence to fit the column limit, do not add a line-number citation back, and do not
  add a comment naming a task, a round, the planner, the evaluator, the acceptance, or a mutant —
  `no-history-comments` is a hard zero.
- No run of the golden generators, and no mutation pass over the tree beyond what the implementer's
  prompt shows for the named file. Appending to `tests/equivalent_mutants.jsonl` is allowed.

## Appendix A: `tests/golden/dense_attn_test.zig` (whole file, 924 lines)

```zig
//! The gated dense attention of `tests/golden/ops/dense_attn.bin`, the fifth case kind of the
//! second op framing: one query token of one dense layer of the qwen4exp model -- `Q`, an output
//! gate of the same shape, `K` and `V` over 7 recorded key rows, the four counts, the mask row of
//! that query token, and what the op writes: the gated attention core. The bytes come from
//! `tests/golden/gen/dense_attn.c`, which builds the plain ggml graph that
//! `llm_graph_context::build_attn_mha` builds when flash attention is off, and gates the result
//! with `ggml_sigmoid` and `ggml_mul`, on one thread at the SSE2 baseline.
//!
//! Three things are checked here and nowhere else: the head mapping (query head `h` reads KV head
//! `h / 12`), the gate applied element by element to the core, and the whole op re-derived in f32.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const sample = @import("sample.zig");
const compare = @import("compare.zig");
const attention = @import("ops").attention; // `build.zig` points this at `src/ops.zig`
const ulp_difference = compare.ulp_difference;
const worst_ulp_difference = compare.worst_ulp_difference;
const ops_table = @import("ops_table.zig");

const attn_bin: []const u8 = ops_table.bytes_of("dense_attn.bin");
const ops_readme: []const u8 = @embedFile("ops/README.md");

/// The case kind this file is named for, the fifth of the second framing. Units: none. It is
const attn_op_id: u32 = sample.op_id_dense_attn;
/// Query heads the file records, `qwen4exp.attention.head_count`. Units: heads.
const head_count: u32 = 24;
/// KV heads the file records, `qwen4exp.attention.head_count_kv`. Units: heads.
const kv_head_count: u32 = 2;
/// Elements of one head, both `qwen4exp.attention.key_length` and `value_length`. Units: elements.
const head_elements: u32 = 256;
/// Query heads per KV head, the group size the graph's broadcast gives. Units: heads.
const ratio: u32 = head_count / kv_head_count;
/// Key rows the file records, the longest case's context. Units: rows.
const rows: u32 = 7;
/// Count scalars of the aux section: head count, KV head count, `n_kv`, `query_pos`. Units: values.
const scalar_count: u32 = 4;
const aux_values: u32 = scalar_count + rows;
const q_values: u32 = head_count * head_elements;
const gate_values: u32 = head_count * head_elements;
const kv_values: u32 = kv_head_count * rows * head_elements;
const element_count: u32 = q_values + gate_values + 2 * kv_values;
const output_values: u32 = head_count * head_elements;
const case_count: u32 = 3;
const case_bytes: u64 = 16 + (element_count + aux_values + output_values) * 4;
/// Input element offset of `Q`. Units: elements.
const q_at: u32 = 0;
const gate_at: u32 = q_values;
const k_at: u32 = q_values + gate_values;
const v_at: u32 = k_at + kv_values;
/// Aux offset of `n_kv`, the rows a case reads. Units: values.
const n_kv_at: u32 = 2;
const query_pos_at: u32 = 3;
/// Aux offset of the first mask value. Units: values.
const mask_at: u32 = scalar_count;
/// The `kq_scale` of qwen4exp.cpp, `llama_model_qwen4exp::graph::build_layer_attn`. Units: none.
/// Exact in f32: 256 is a power of two and its square root is 16.
const kq_scale: f32 = 0.0625;
/// Widest f32 difference the re-derived case may have from the recorded one. Units: ulps. The
/// recompute test pins it to the largest of the per-case worsts it measures, named below.
const dense_attn_ulp_max: u32 = 3_985;
/// Widest f32 difference the gate step alone may add. Units: ulps. The core is re-derived first
/// and the gate applied on top, and the gate test pins this to what it measures over case 1.
const dense_attn_gate_ulp_max: u32 = 3_760;
/// Worst distance from the recorded bytes of case 1 when every query head is re-derived from the
/// *other* KV head. Units: ulps; the head test keeps the two equal, and the comptime block holds
/// this outside `dense_attn_ulp_max`, where a right answer sits.
const mirrored_worst_ulp: u32 = 2_179_754_183;
const mirrored_worst_index: u32 = 4_416;
/// Worst distance from the recorded bytes of case 1 when every value is gated by the sigmoid of
/// the gate of the next element of the same head. Units: ulps; the gate test keeps the two equal.
const shifted_gate_worst_ulp: u32 = 97_125_661;
const shifted_gate_worst_index: u32 = 1_921;
/// Each case's own worst difference, and the output element where it was measured. Units: ulps.
const case_worst_ulp = [_]u32{ 3, 3_760, 3_985 };
const case_worst_index = [_]u32{ 240, 4_814, 3_179 };
/// Output values each case reproduces bit for bit, in file order. Units: values.
const case_exact_values = [_]u32{ 5_910, 3_653, 4_115 };
/// Output values of case 0 that move when a reader hands the op all seven recorded rows instead
/// of the one row the case declares, plus that answer's worst distance and where it sits. Units:
/// values, ulps and elements.
const padded_differing_values: u32 = 5_127;
const padded_worst_ulp: u32 = 628_424_783;
const padded_worst_index: u32 = 6_010;
/// The worst difference the generator's own plain-f32 reference reports against ggml, as the
/// generated README records it, which the README test below makes the document keep naming.
const readme_worst_ulp: u32 = 3984;

const Case = struct {
    range: compare.CaseRange,
    n_kv: u32,
    query_pos: u32,
    hidden_rows: u32,
};

/// The three cases in file order: one key at position 0, seven keys at position 6, and seven
const cases = [_]Case{
    .{
        .range = .{ .first_byte = 0, .last_byte = 102_460 },
        .n_kv = 1,
        .query_pos = 0,
        .hidden_rows = 0,
    },
    .{
        .range = .{ .first_byte = 102_460, .last_byte = 204_920 },
        .n_kv = 7,
        .query_pos = 6,
        .hidden_rows = 0,
    },
    .{
        .range = .{ .first_byte = 204_920, .last_byte = 307_380 },
        .n_kv = 7,
        .query_pos = 3,
        .hidden_rows = 3,
    },
};

comptime {
    // The fixture, not the reader: a file that is not the one this table describes would make every
    // range and offset below agree with the wrong bytes.
    assert(attn_bin.len == 307_380);
    assert(attn_op_id == 4); // the fifth kind, the number its own header field holds
    assert(std.mem.readInt(u32, attn_bin[0..4], .little) == 4);
    assert(cases.len == case_count);
    assert(cases.len == sample.op_case_count_max); // the widest walk the framing allows
    // One walk over the ranges: no empty case, no gap, no overlap, no tail, none past the end.
    assert(compare.cover_of(&cases, attn_bin.len) == .ok);
    assert(case_bytes * cases.len == attn_bin.len);
    assert(ratio == 12);
    assert(head_count == ratio * kv_head_count); // the broadcast is exact, with no remainder head
    assert(q_values == 6_144);
    assert(gate_at == 6_144);
    assert(k_at == 12_288);
    assert(v_at == 15_872);
    assert(kv_values == 3_584);
    assert(element_count == v_at + kv_values);
    assert(aux_values > scalar_count); // the mask row starts after the four counts
    assert(mask_at + rows == aux_values); // and runs to the end of the aux section
    assert(output_values == q_values); // one output vector per query head, and no more
    assert(case_bytes == 102_460);
    assert(element_count + 1 < sample.op_element_count_max); // one wider is still a legal header
    assert(aux_values + 1 < sample.op_aux_count_max);
    assert(output_values + 1 < sample.op_output_count_max);
    // The refusals below name each limit as a literal one above it, so a limit that moved is a
    // compile error here and not a header that quietly agrees with the moved guard.
    assert(99_585 == sample.op_element_count_max + 1);
    assert(513 == sample.op_aux_count_max + 1);
    assert(99_073 == sample.op_output_count_max + 1);
    assert(aux_values == 11); // four counts and one mask value per recorded row
    assert(output_values == 6_144); // the gated core, one vector per query head
    assert(mirrored_worst_ulp > dense_attn_ulp_max); // a wrong mapping stays outside the bound
    assert(shifted_gate_worst_ulp > dense_attn_gate_ulp_max); // and a shifted gate stays outside it
    assert(padded_worst_ulp > dense_attn_ulp_max); // and reading the padding stays outside it
    assert(readme_worst_ulp > 0); // the number the generated document names is a measurement
}

fn at(section: []const u8, index: u32) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    return @bitCast(std.mem.readInt(u32, section[index * 4 ..][0..4], .little));
}

fn input_at(case_index: u32, index: u32) f32 {
    assert(index < element_count); // the input section, not the aux section next to it
    return at(attn_bin[cases[case_index].range.first_byte + 16 ..], index);
}

fn aux_at(case_index: u32, index: u32) f32 {
    assert(index < aux_values); // the aux section, not the output section next to it
    return at(attn_bin[cases[case_index].range.first_byte + 16 + element_count * 4 ..], index);
}

fn output_at(case_index: u32, index: u32) f32 {
    assert(index < output_values); // the output section, the last of the case
    const first = cases[case_index].range.first_byte + 16 + (element_count + aux_values) * 4;
    return at(attn_bin[first..], index);
}

fn input_part(case_index: u32, start: u32, count: u32) []const u8 {
    assert(start + count <= element_count); // inside the input section, not past its end
    const first = cases[case_index].range.first_byte + 16 + start * 4;
    return attn_bin[first .. first + count * 4];
}

fn aux_section(case_index: u32) []const u8 {
    const first = cases[case_index].range.first_byte + 16 + element_count * 4;
    assert(first + aux_values * 4 <= attn_bin.len); // the section lies inside the file
    return attn_bin[first .. first + aux_values * 4];
}

fn output_section(case_index: u32) []const u8 {
    const first = cases[case_index].range.first_byte + 16 + (element_count + aux_values) * 4;
    assert(first + output_values * 4 <= attn_bin.len); // the section lies inside the file
    return attn_bin[first .. first + output_values * 4];
}

fn case_n_kv(case_index: u32) u32 {
    const declared: f32 = aux_at(case_index, n_kv_at);
    assert(declared >= 1 and declared <= @as(f32, @floatFromInt(rows))); // a case reads whole rows
    const n: u32 = @intFromFloat(declared);
    assert(@as(f32, @floatFromInt(n)) == declared); // the count is held exactly
    return n;
}

/// Test helper: how many of the compared values were bit-identical: the caller's count less the
/// differences the shared report carries. The assert fires for a report of another section.
fn exact_values(report: compare.Report, made: []const f32) u32 {
    assert(report.differing_elements <= made.len); // the count came out of this very section
    return @intCast(made.len - report.differing_elements);
}

/// Test helper: the attention core of one query head of one case, before the gate, and the
/// softmax weights that produced it, re-derived in plain f32 from the operands the file holds.
/// `kv_of` says which recorded KV head the query head reads, the mapping under test. Ported from
/// ggml-cpu/ops.cpp, `ggml_compute_forward_soft_max_f32`: the dot scaled by `kq_scale`, the mask
/// added with `slope` 1.0, the row maximum, the exponentials of the differences, a `double` sum
/// of them, and the reciprocal folded into the weights. `weights` past `n_kv` is left at zero.
fn rederive_head(
    case_index: u32,
    head: u32,
    kv_of: u32,
    core: []f32,
    weights: []f32,
) void {
    assert(core.len == head_elements);
    assert(weights.len == rows);
    assert(head < head_count);
    assert(kv_of < kv_head_count);
    const n_kv = case_n_kv(case_index);
    const q_start = q_at + head * head_elements;
    const k_start = k_at + kv_of * rows * head_elements;
    const v_start = v_at + kv_of * rows * head_elements;
    var score: [rows]f32 = undefined;
    for (0..n_kv) |r| {
        const row: u32 = @intCast(r);
        var total: f32 = 0;
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            total += input_at(case_index, q_start + element) *
                input_at(case_index, k_start + row * head_elements + element);
        }
        score[row] = total * kq_scale + aux_at(case_index, mask_at + row);
    }
    for (n_kv..rows) |row| score[row] = std.math.inf(f32); // a score no row the case reads has
    var largest: f32 = -std.math.inf(f32);
    for (0..n_kv) |row| largest = @max(largest, score[row]);
    assert(std.math.isFinite(largest)); // a row with a visible key has a finite maximum
    var sum: f64 = 0;
    for (0..rows) |row| weights[row] = 0;
    for (0..n_kv) |row| {
        weights[row] = @exp(score[row] - largest);
        sum += @as(f64, weights[row]);
    }
    assert(sum > 0.0); // the row whose score is the maximum contributes 1.0, so the sum is never 0
    const reciprocal: f32 = @floatCast(1.0 / sum); // the f64 sum folded back to f32
    for (0..n_kv) |row| weights[row] *= reciprocal;
    for (0..head_elements) |e| {
        const element: u32 = @intCast(e);
        var total: f32 = 0;
        for (0..n_kv) |r| {
            const row: u32 = @intCast(r);
            total += weights[row] * input_at(case_index, v_start + row * head_elements + element);
        }
        core[element] = total;
    }
}

/// Test helper: the KV head of a query head, the mapping the graph is claimed to build.
fn kv_of_head(head: u32) u32 {
    assert(head < head_count);
    return head / ratio;
}

/// Test helper: the KV head mirrored across the group boundary, a wrong mapping to re-derive with.
fn mirrored_head(head: u32) u32 {
    assert(head < head_count);
    return kv_head_count - 1 - kv_of_head(head);
}

/// Test helper: the whole op of one case, gated, re-derived in f32, `made` in the file's own
/// element order, head `h` at `h * 256`. Ported from qwen4exp.cpp, `build_layer_attn`.
fn rederive_case(case_index: u32, kv_of: fn (u32) u32, made: []f32) void {
    assert(made.len == output_values);
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for (0..head_count) |h| {
        const head: u32 = @intCast(h);
        rederive_head(case_index, head, kv_of(head), &core, &weights);
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            const index = head * head_elements + element;
            const gate = input_at(case_index, gate_at + index);
            made[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
        }
    }
}

test "the dense attention file is three cases of the second framing's fifth kind" {
    var walk = try sample.OpCases.init(attn_bin, attn_op_id);
    var seen: u32 = 0;
    while (try walk.next()) |got| : (seen += 1) {
        try expectEqual(attn_op_id, got.op_id);
        try expectEqual(element_count, got.element_count);
        try expectEqual(aux_values, got.aux_count);
        try expectEqual(output_values, got.output_count);
        try expectEqual(@as(u64, element_count) * 4, got.input_bytes);
        try expectEqual(@as(u64, aux_values) * 4, got.aux_bytes);
        try expectEqual(@as(u64, output_values) * 4, got.output_bytes);
        const sections = got.input_bytes + got.aux_bytes + got.output_bytes;
        try expectEqual(case_bytes - 16, sections);
        try expectEqualSlices(u8, input_part(seen, 0, element_count), got.input);
        try expectEqualSlices(u8, aux_section(seen), got.aux);
        const declared: f32 = @bitCast(
            std.mem.readInt(u32, got.aux[n_kv_at * 4 ..][0..4], .little),
        );
        try expectEqual(@as(f32, @floatFromInt(cases[seen].n_kv)), declared);
        try expectEqualSlices(u8, output_section(seen), got.output);
    }
    try expectEqual(case_count, seen);
    try expectEqual(@as(u64, 0), walk.rest.len); // the three cases cover the file exactly
}

/// Test helper: one case header of this framing, with the four counts the caller hands.
fn case_header(op_id: u32, elements: u32, aux: u32, outputs: u32) [16]u8 {
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], op_id, .little);
    std.mem.writeInt(u32, head[4..8], elements, .little);
    std.mem.writeInt(u32, head[8..12], aux, .little);
    std.mem.writeInt(u32, head[12..16], outputs, .little);
    return head;
}

test "a header that is not this kind, that is empty, or that is past a limit is refused" {
    // The id comes first: a sixth kind of case is corrupt before any count of it is measured.
    const foreign = case_header(attn_op_id + 1, element_count, aux_values, output_values);
    try expectError(error.UnknownOp, sample.read_op_case(&foreign, attn_op_id));
    var other = try sample.OpCases.init(attn_bin, attn_op_id + 1);
    try expectError(error.UnknownOp, other.next());
    // The empty-section guard runs before the counts are priced: this header is empty *and* long.
    const empty = case_header(attn_op_id, 0, 513, output_values);
    try expectError(error.EmptyOpCase, sample.read_op_case(&empty, attn_op_id));
    const no_aux = case_header(attn_op_id, element_count, 0, output_values);
    try expectError(error.EmptyOpCase, sample.read_op_case(&no_aux, attn_op_id));
    const no_output = case_header(attn_op_id, element_count, aux_values, 0);
    try expectError(error.EmptyOpCase, sample.read_op_case(&no_output, attn_op_id));
    // One above each limit, with the other two counts the file's own: the bound itself moved.
    const too_wide = case_header(attn_op_id, 99_585, aux_values, output_values);
    try expectError(error.TooManyOpElements, sample.read_op_case(&too_wide, attn_op_id));
    const too_many_aux = case_header(attn_op_id, element_count, 513, output_values);
    try expectError(error.TooManyOpAuxValues, sample.read_op_case(&too_many_aux, attn_op_id));
    const too_many_out = case_header(attn_op_id, element_count, aux_values, 99_073);
    try expectError(error.TooManyOpOutputValues, sample.read_op_case(&too_many_out, attn_op_id));
    // A header wider than the file's own in every count is inside every limit: the buffer stops it.
    const legal = case_header(attn_op_id, element_count + 1, aux_values + 1, output_values + 1);
    try expectError(error.TruncatedOpCase, sample.read_op_case(&legal, attn_op_id));
    // A file cut inside its last case is a short read, not a short case: two whole cases, refused
    var cut = try sample.OpCases.init(attn_bin[0 .. attn_bin.len - 1], attn_op_id);
    for (0..2) |_| _ = try cut.next();
    try expectError(error.TruncatedOpCase, cut.next());
    try expectEqual(@as(u32, 2), cut.walked);
    // A fourth whole case is refused by the walk's own count limit, before its header is read.
    var four: [case_bytes * 4]u8 = undefined;
    @memcpy(four[0..attn_bin.len], attn_bin);
    @memcpy(four[attn_bin.len..][0..case_bytes], attn_bin[0..case_bytes]);
    var walk = try sample.OpCases.init(&four, attn_op_id);
    for (0..case_count) |_| _ = try walk.next();
    try expectError(error.OpCaseCountTooLarge, walk.next());
    try expectEqual(sample.op_case_count_max, walk.walked);
    var junk: [attn_bin.len + 1]u8 = undefined;
    @memcpy(junk[0..attn_bin.len], attn_bin);
    junk[attn_bin.len] = 0;
    var tail = try sample.OpCases.init(&junk, attn_op_id);
    for (0..case_count) |_| _ = try tail.next();
    try expectError(error.OpCaseCountTooLarge, tail.next());
    var foreign_walk = try sample.OpCases.init(&junk, attn_op_id + 1);
    try expectError(error.UnknownOp, foreign_walk.next());
}

test "the byte map puts Q, the gate, K and V at the offsets the README records" {
    try expectEqual(@as(u32, 0), q_at);
    try expectEqual(@as(u32, 6144), gate_at);
    try expectEqual(@as(u32, 12288), k_at);
    try expectEqual(@as(u32, 15872), v_at);
    try expectEqual(@as(u32, 19456), element_count);
    try expectEqual(@as(u32, 11), aux_values);
    try expectEqual(@as(u32, 6144), output_values);
    // Each operand ends where the next begins, so no offset below is off by a head or a row.
    try expectEqual(
        input_part(1, q_at, q_values).ptr + q_values * 4,
        input_part(1, gate_at, gate_values).ptr,
    );
    try expectEqual(
        input_part(1, gate_at, gate_values).ptr + gate_values * 4,
        input_part(1, k_at, kv_values).ptr,
    );
    try expectEqual(
        input_part(1, k_at, kv_values).ptr + kv_values * 4,
        input_part(1, v_at, kv_values).ptr,
    );
    try expectEqual(
        input_part(1, v_at, kv_values).ptr + kv_values * 4,
        input_part(1, 0, element_count).ptr + element_count * 4,
    );
    // The file holds a KV head's rows contiguously, kv-head-major as the README records.
    try expectEqual(
        input_part(1, k_at + 1 * rows * head_elements, head_elements).ptr,
        input_part(1, k_at, head_elements).ptr + rows * head_elements * 4,
    );
    try expectEqual(@as(u64, 1024), input_part(1, k_at, head_elements).len);
    try expectEqual(
        aux_section(1).ptr + aux_values * 4,
        output_section(1).ptr,
    );
}

test "each case declares the heads, the rows and the position it is run at" {
    for (cases, 0..) |record, i| {
        const index: u32 = @intCast(i);
        try expectEqual(@as(f32, @floatFromInt(head_count)), aux_at(index, 0));
        try expectEqual(@as(f32, @floatFromInt(kv_head_count)), aux_at(index, 1));
        try expectEqual(@as(f32, @floatFromInt(record.n_kv)), aux_at(index, n_kv_at));
        try expectEqual(@as(f32, @floatFromInt(record.query_pos)), aux_at(index, query_pos_at));
        try expectEqual(record.n_kv, case_n_kv(index));
        // The mask is one value per recorded row, whatever the case reads, and a visible row's
        var hidden: u32 = 0;
        for (0..rows) |row| {
            const mask = aux_at(index, @intCast(mask_at + row));
            if (mask == 0) continue;
            try expect(std.math.isInf(mask) and mask < 0);
            hidden += 1;
        }
        try expectEqual(record.hidden_rows, hidden);
        // Every recorded operand is finite, and so is everything the op wrote.
        for (0..kv_values) |element| {
            try expect(std.math.isFinite(input_at(index, @intCast(k_at + element))));
            try expect(std.math.isFinite(input_at(index, @intCast(v_at + element))));
        }
        for (0..output_values) |element| {
            try expect(std.math.isFinite(output_at(index, @intCast(element))));
        }
    }
}

test "the padding rows of the one-key case are zeros and the case names its own n_kv" {
    // Case 0 records seven rows and reads one, declaring that count itself: rows 1..6 are zeros,
    try expectEqual(@as(u32, 1), cases[0].n_kv);
    try expectEqual(@as(f32, 1), aux_at(0, n_kv_at));
    for (0..kv_head_count) |kv| {
        for (1..rows) |row| {
            const k_row = k_at + (kv * rows + row) * head_elements;
            const v_row = v_at + (kv * rows + row) * head_elements;
            for (0..head_elements) |element| {
                try expectEqual(@as(f32, 0), input_at(0, @intCast(k_row + element)));
                try expectEqual(@as(f32, 0), input_at(0, @intCast(v_row + element)));
            }
        }
        try expect(input_at(0, @intCast(k_at + kv * rows * head_elements)) != 0);
        try expect(input_at(0, @intCast(v_at + kv * rows * head_elements)) != 0);
    }
    // The seven-row cases draw every recorded row, so the zeros belong to the one-key case alone.
    for (1..case_count) |i| {
        const index: u32 = @intCast(i);
        for (0..kv_head_count) |k| {
            const kv: u32 = @intCast(k);
            for (1..rows) |r| {
                const row: u32 = @intCast(r);
                try expect(input_at(index, k_at + (kv * rows + row) * head_elements) != 0);
            }
        }
    }
    try expectEqual(@as(u32, 7), case_n_kv(1));
    try expectEqual(@as(u32, 7), case_n_kv(2));
}

test "a mask of minus infinity removes its rows from the weights" {
    // Case 2 hides rows 4..6 of its seven: those weights are zero, the visible ones sum to 1.
    try expectEqual(@as(u32, 3), cases[2].hidden_rows);
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for ([_]u32{ 0, 7, 11, 12, 23 }) |head| {
        rederive_head(2, head, kv_of_head(head), &core, &weights);
        var sum: f32 = 0;
        for (0..4) |row| {
            try expect(weights[row] > 0); // a row under no mask keeps its weight
            sum += weights[row];
        }
        for (4..rows) |row| try expectEqual(@as(f32, 0), weights[row]);
        try expect(@abs(sum - 1) < 1e-6); // the reciprocal is of this row's sum, not another's
    }
    // The hidden rows hold drawn values, so a weight of zero is the mask's doing and not an empty
    for (0..kv_head_count) |kv| for (4..rows) |row| {
        var drawn = false;
        const v_base: u32 = @intCast(v_at + (kv * rows + row) * head_elements);
        const k_base: u32 = @intCast(k_at + (kv * rows + row) * head_elements);
        for (0..head_elements) |element| {
            if (input_at(2, @intCast(v_base + element)) != 0) drawn = true;
            if (input_at(2, @intCast(k_base + element)) != 0) drawn = true;
        }
        try expect(drawn);
    };
    // The one-key case has one visible row, and so one weight of exactly 1.0: its softmax is exact.
    rederive_head(0, 0, kv_of_head(0), &core, &weights);
    try expectEqual(@as(f32, 1), weights[0]);
    for (1..rows) |row| try expectEqual(@as(f32, 0), weights[row]);
}

test "query head h reads kv head h/12, for every element of that head's output" {
    // The declared group (`h / 12`) reproduces case 1's output; the mirrored group does not.
    var made: [output_values]f32 = undefined;
    var wrong: [output_values]f32 = undefined;
    rederive_case(1, kv_of_head, &made);
    const declared = worst_ulp_difference(&made, output_section(1));
    try expect(declared.worst_ulp <= dense_attn_ulp_max);
    rederive_case(1, mirrored_head, &wrong);
    const mirrored = worst_ulp_difference(&wrong, output_section(1));
    try expect(mirrored.differing_elements > 6000); // the heads that read the other KV head move
    try expectEqual(mirrored_worst_ulp, mirrored.worst_ulp); // pinned to this run's measurement
    try expectEqual(mirrored_worst_index, mirrored.worst_index); // and where that worst sits
    // The group boundary sits between heads 11 and 12, and each group is the whole 12 heads.
    try expectEqual(@as(u32, 0), kv_of_head(0));
    try expectEqual(@as(u32, 0), kv_of_head(11));
    try expectEqual(@as(u32, 1), kv_of_head(12));
    try expectEqual(@as(u32, 1), kv_of_head(23));
    // Head by head: all 256 values of a head come from that head's own KV head, not half and half.
    var head_core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    for (0..head_count) |h| {
        const head: u32 = @intCast(h);
        rederive_head(1, head, kv_of_head(head), &head_core, &weights);
        var inside: u32 = 0;
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            const index = head * head_elements + element;
            const gate = input_at(1, gate_at + index);
            const value = head_core[element] * (1.0 / (1.0 + @exp(-gate)));
            if (ulp_difference(value, output_at(1, index)) <= dense_attn_ulp_max) inside += 1;
        }
        try expectEqual(head_elements, inside);
    }
}

test "the gate is applied elementwise as sigmoid of the gate value" {
    // The gate the graph applies: the core times `1/(1 + expf(-gate))`, one gate value per output
    // value. The core is re-derived first and the gate applied on top, so this measures the gate.
    var core: [head_elements]f32 = undefined;
    var weights: [rows]f32 = undefined;
    var gated: [output_values]f32 = undefined;
    var shifted: [output_values]f32 = undefined;
    var nonzero_core: u32 = 0;
    for (0..head_count) |h| {
        const head: u32 = @intCast(h);
        rederive_head(1, head, kv_of_head(head), &core, &weights);
        for (0..head_elements) |e| {
            const element: u32 = @intCast(e);
            const index = head * head_elements + element;
            if (core[element] != 0) nonzero_core += 1;
            const gate = input_at(1, gate_at + index);
            gated[index] = core[element] * (1.0 / (1.0 + @exp(-gate)));
            const neighbour = head * head_elements + (element + 1) % head_elements;
            const next = input_at(1, @intCast(gate_at + neighbour));
            shifted[index] = core[element] * (1.0 / (1.0 + @exp(-next)));
        }
    }
    const applied = worst_ulp_difference(&gated, output_section(1));
    try expectEqual(dense_attn_gate_ulp_max, applied.worst_ulp); // pinned to this run's measurement
    try expectEqual(case_worst_index[1], applied.worst_index); // the element the case test names
    const off = worst_ulp_difference(&shifted, output_section(1));
    try expectEqual(shifted_gate_worst_ulp, off.worst_ulp); // pinned to this run's measurement
    try expectEqual(shifted_gate_worst_index, off.worst_index); // and where that worst sits
    try expect(off.differing_elements > 6000);
    // The gate of this case is far from constant, and no core value is zero, so the quotient of the
    // recorded output and the re-derived core is a sigmoid for every value of the section.
    var gate_low: f32 = input_at(1, gate_at);
    var gate_high: f32 = input_at(1, gate_at);
    for (0..gate_values) |index| {
        gate_low = @min(gate_low, input_at(1, @intCast(gate_at + index)));
        gate_high = @max(gate_high, input_at(1, @intCast(gate_at + index)));
    }
    try expect(gate_high - gate_low > 1);
    try expectEqual(output_values, nonzero_core);
}

test "the whole case is recomputed within the recorded ulp difference" {
    var made: [output_values]f32 = undefined;
    var measured: [case_count]u32 = .{ 0, 0, 0 };
    for (0..case_count) |i| {
        const index: u32 = @intCast(i);
        rederive_case(index, kv_of_head, &made);
        const report = worst_ulp_difference(&made, output_section(index));
        measured[index] = report.worst_ulp;
        const exact = exact_values(report, &made);
        std.debug.print(
            "dense attention case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
            .{ index, exact, output_values, report.worst_ulp, report.worst_index },
        );
        try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
        try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
        try expectEqual(case_exact_values[index], exact_values(report, &made)); // how many match
        try expect(report.worst_ulp <= dense_attn_ulp_max);
        try expect(report.differing_elements < output_values); // not every value drifts
    }
    // The bound is the worst of the three cases, and each case's own worst is a named constant: a
    // case that drifted further moves its own number even when the maximum stands still.
    var largest: u32 = 0;
    for (measured) |worst| largest = @max(largest, worst);
    try expectEqual(dense_attn_ulp_max, largest);
    try expect(dense_attn_ulp_max >= 1); // a measured drift, not a bit-for-bit claim
}

test "the report names the first element of a tie for the worst distance" {
    // The report helper's tie rule: every ulp bound here names the first element reaching it.
    const recorded = [_]u8{ 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x40 }; // 1.0f then 2.0f
    const made = [_]f32{ @bitCast(@as(u32, 0x3F7F_FFFF)), @bitCast(@as(u32, 0x4000_0001)) };
    const report = worst_ulp_difference(&made, &recorded);
    try expectEqual(@as(u32, 1), report.worst_ulp); // each value is one ulp off: a genuine tie
    try expectEqual(@as(u32, 0), exact_values(report, &made));
    try expectEqual(@as(u32, 2), report.differing_elements);
    try expectEqual(@as(u32, 0), report.worst_index); // the first of the two, not the second
}

test "the file's three cases disagree with each other" {
    for (0..case_count) |a| {
        for (a + 1..case_count) |b| {
            const parts = [_]struct { start: u32, count: u32 }{
                .{ .start = q_at, .count = q_values },
                .{ .start = gate_at, .count = gate_values },
                .{ .start = k_at, .count = kv_values },
                .{ .start = v_at, .count = kv_values },
            };
            for (parts) |part| {
                try expect(!std.mem.eql(
                    u8,
                    input_part(@intCast(a), part.start, part.count),
                    input_part(@intCast(b), part.start, part.count),
                )); // each operand of one case is drawn on a stream of its own
            }
            try expect(!std.mem.eql(u8, output_section(@intCast(a)), output_section(@intCast(b))));
        }
    }
}

/// Test helper: what no gated core of these cases can be: every recorded output value is a small
/// finite number, so a slot of `out` still carrying this pattern (a quiet NaN) was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the operands of the `case_index`th case, in the shape `src/ops/attention.zig` is
/// handed, and the `n_kv` of the case's own aux section that sizes them. `q` and `gate` are the
/// whole sections; `k` and `v` hold only the rows the case declares, in the order the op reads
/// them, KV head `kv` at `kv * n_kv + row` -- not the file's all-`rows` order. Units: rows.
fn case_operands(case_index: u32, q: []f32, gate: []f32, k: []f32, v: []f32, mask: []f32) u32 {
    assert(q.len == q_values and gate.len == gate_values); // the two full sections of the case
    assert(k.len == kv_values and v.len == kv_values); // a buffer for every recorded row
    assert(mask.len == rows); // one mask value per recorded row, as the file holds them
    const n_kv = case_n_kv(case_index);
    assert(kv_head_count * n_kv * head_elements <= k.len); // the rows the op reads fit the buffer
    for (0..q_values) |column| q[column] = input_at(case_index, @intCast(q_at + column));
    for (0..gate_values) |column| gate[column] = input_at(case_index, @intCast(gate_at + column));
    for (0..kv_head_count) |kv| {
        for (0..n_kv) |row| {
            const from = (kv * rows + row) * head_elements; // the file's row of this KV head
            const to = (kv * n_kv + row) * head_elements; // and the op's row of that KV head
            for (0..head_elements) |element| {
                k[to + element] = input_at(case_index, @intCast(k_at + from + element));
                v[to + element] = input_at(case_index, @intCast(v_at + from + element));
            }
        }
    }
    for (0..n_kv) |row| mask[row] = aux_at(case_index, @intCast(mask_at + row));
    return n_kv;
}

/// Test helper: how many output values of `a` and `b` are not the same bits. Units: values.
fn bits_apart(a: []const f32, b: []const f32) u32 {
    assert(a.len == b.len); // two buffers of one shape, of the case's whole output
    assert(a.len % head_elements == 0); // whole head vectors, as every output section here is
    var apart: u32 = 0;
    for (a, b) |one, other| {
        if (@as(u32, @bitCast(one)) != @as(u32, @bitCast(other))) apart += 1;
    }
    return apart;
}

test "the area's attention answers each case at the worst that case measures" {
    // The op of `src/ops/attention.zig` on the recorded operands of all three cases: its ulp report
    // against the recorded section names the same worst as the re-derivation, at the same element.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined;
    var out: [output_values]f32 = undefined;
    var made: [output_values]f32 = undefined;
    for (0..case_count) |i| {
        const index: u32 = @intCast(i);
        @memset(&out, unwritten);
        const n_kv = case_operands(index, &q, &gate, &k, &v, &mask);
        const held = kv_head_count * n_kv * head_elements;
        try attention(
            out[0..],
            q[0..],
            gate[0..],
            k[0..held],
            v[0..held],
            mask[0..n_kv],
            scores[0..rows],
            kq_scale,
            head_elements,
        );
        for (out) |value| try expect(std.math.isFinite(value)); // every output slot was written
        rederive_case(index, kv_of_head, &made);
        try expectEqual(@as(u32, 0), bits_apart(&out, &made)); // and the op agrees, bit for bit
        const report = worst_ulp_difference(&out, output_section(index));
        const exact = exact_values(report, &out);
        std.debug.print(
            "dense attention op case {d}: {d} of {d} values exact, worst {d} ulps at element {d}\n",
            .{ index, exact, output_values, report.worst_ulp, report.worst_index },
        );
        try expectEqual(case_worst_ulp[index], report.worst_ulp); // this case's own measured worst
        try expectEqual(case_worst_index[index], report.worst_index); // and where it was measured
        try expectEqual(case_exact_values[index], exact_values(report, &out)); // how many match
        try expect(report.worst_ulp <= dense_attn_ulp_max); // inside the bound the file names
    }
}

test "the op reads its group's KV head and nothing behind a mask of minus infinity" {
    // Case 1 with its two KV heads of operands exchanged, so the op's own `h / 12` lands on the
    // other group: the mirrored mapping this file already measured, at its pinned numbers.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined;
    var out: [output_values]f32 = undefined;
    var full: [output_values]f32 = undefined;
    var dropped: [output_values]f32 = undefined;
    var kept: [kv_values]f32 = undefined; // one KV head's worth, to exchange the two with
    const n_kv = case_operands(1, &q, &gate, &k, &v, &mask);
    const held = kv_head_count * n_kv * head_elements;
    try expectEqual(kv_values, held); // so the exchange below moves whole KV heads
    @memcpy(&kept, &k);
    for (0..head_elements) |column| {
        const element: u32 = @intCast(column);
        for (0..n_kv) |r| {
            const row: u32 = @intCast(r);
            const zero: u32 = (0 * n_kv + row) * head_elements + element; // KV head 0's cell
            const one: u32 = (1 * n_kv + row) * head_elements + element; // and KV head 1's
            k[one] = kept[zero];
            k[zero] = kept[one];
        }
    }
    @memcpy(&kept, &v);
    for (0..head_elements) |column| {
        const element: u32 = @intCast(column);
        for (0..n_kv) |r| {
            const row: u32 = @intCast(r);
            const zero: u32 = (0 * n_kv + row) * head_elements + element;
            const one: u32 = (1 * n_kv + row) * head_elements + element;
            v[one] = kept[zero];
            v[zero] = kept[one];
        }
    }
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    const swapped = worst_ulp_difference(&out, output_section(1));
    try expectEqual(mirrored_worst_ulp, swapped.worst_ulp); // the mirror this file measures
    try expectEqual(mirrored_worst_index, swapped.worst_index); // and where that worst sits
    try expect(swapped.differing_elements > 6_000); // over half the 6 144, so both groups move
    try expect(swapped.worst_ulp > dense_attn_ulp_max); // and it is outside the bound

    // Case 2 hides rows 4..6 of its seven. That case with those rows left out of its operands --
    // four K rows, four V rows, four mask values -- answers the same bits as the seven-row call:
    // a hidden row carries no weight, so it moves neither the row maximum nor the sum.
    var k_short: [kv_values]f32 = undefined; // four rows of each of the two KV heads
    var v_short: [kv_values]f32 = undefined;
    var mask_short: [rows]f32 = undefined;
    const n_kv2 = case_operands(2, &q, &gate, &k, &v, &mask);
    try expectEqual(@as(u32, 7), n_kv2);
    var visible: u32 = 0; // the rows of case 2 that no mask hides
    for (0..n_kv2) |row| {
        if (mask[row] != 0) continue;
        for (0..kv_head_count) |kv| {
            const from = (kv * n_kv2 + row) * head_elements; // the row the case reads
            const to = (kv * 4 + visible) * head_elements; // and where the short operand holds it
            for (0..head_elements) |element| {
                k_short[to + element] = k[from + element];
                v_short[to + element] = v[from + element];
            }
        }
        mask_short[visible] = mask[row];
        visible += 1;
    }
    try expectEqual(@as(u32, 4), visible); // the file hides three of this case's seven
    for (0..kv_head_count) |kv| for (4..n_kv2) |row| {
        try expect(v[(kv * n_kv2 + row) * head_elements] != 0); // drawn values, not empty rows
    };
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv2],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    @memcpy(&full, &out); // the seven-row answer, the case as recorded
    try attention(
        dropped[0..],
        q[0..],
        gate[0..],
        k_short[0 .. kv_head_count * visible * head_elements],
        v_short[0 .. kv_head_count * visible * head_elements],
        mask_short[0..visible],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    try expectEqual(@as(u32, 0), bits_apart(&full, &dropped)); // the hidden rows moved no bit
    const hidden = worst_ulp_difference(&dropped, output_section(2));
    try expectEqual(case_worst_ulp[2], hidden.worst_ulp); // still this case's own measured worst
    try expectEqual(case_worst_index[2], hidden.worst_index); // at the element it sits at
}

test "the op reads the rows a case declares and not the padding the file records" {
    // Case 0 declares one key row and the file records seven, rows 1..6 of both KV heads all zeros.
    // Read as seven keys with that case's own mask row, the padding rows enter the maximum and sum.
    var q: [q_values]f32 = undefined;
    var gate: [gate_values]f32 = undefined;
    var k: [kv_values]f32 = undefined;
    var v: [kv_values]f32 = undefined;
    var mask: [rows]f32 = undefined;
    var scores: [rows]f32 = undefined;
    var out: [output_values]f32 = undefined;
    const n_kv = case_operands(0, &q, &gate, &k, &v, &mask);
    try expectEqual(@as(u32, 1), n_kv); // the count the case declares for itself
    const held = kv_head_count * n_kv * head_elements;
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..held],
        v[0..held],
        mask[0..n_kv],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    const declared = worst_ulp_difference(&out, output_section(0));
    try expectEqual(case_worst_ulp[0], declared.worst_ulp); // the declared count reproduces case 0
    try expectEqual(case_exact_values[0], exact_values(declared, &out)); // the count it measured
    for (0..rows) |row| mask[row] = 0; // the case's mask row has no hidden key to hold it back
    // A reader that takes the file's width for the case's count: the file's kv-head-major order is
    // already the order the op reads, so the recorded zeros copy straight into the operand buffers.
    for (0..kv_values) |element| {
        k[element] = input_at(0, @intCast(k_at + element));
        v[element] = input_at(0, @intCast(v_at + element));
    }
    try attention(
        out[0..],
        q[0..],
        gate[0..],
        k[0..kv_values],
        v[0..kv_values],
        mask[0..rows],
        scores[0..rows],
        kq_scale,
        head_elements,
    );
    const padded = worst_ulp_difference(&out, output_section(0));
    try expectEqual(padded_differing_values, padded.differing_elements); // this measurement
    try expectEqual(padded_worst_ulp, padded.worst_ulp); // and to how far off it is
    try expectEqual(padded_worst_index, padded.worst_index); // and to where that worst sits
}

test "the README records the graph, the head map, the mask and the serve profile" {
    const needles = [_][]const u8{
        "## Dense attention (the second framing's fifth case kind)",
        "| dense_attn.bin |", // the per-case table row, the record of `n_kv` and `query_pos`
        "uint32_t op_id = 4",
        "`ggml_mul_mat(k, q)` at :2660",
        "ggml_prec_set_acc(kq, GGML_PREC_F32)` at :2665",
        "ggml_soft_max_ext(kq, kq_mask, kq_scale, hparams.f_max_alibi_bias)` at :2694",
        "`ggml_mul_mat(v, kq)` at",
        "ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849",
        "`ggml_mul(cur, gate_sigmoid)` at :852",
        "`ggml_flash_attn_ext` at :2632",
        "query head `h`",
        "reads KV head `h / 12`",
        "kv 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1",
        "`K` at 12288 and `V` at 15872",
        "the output gate at 6144",
        "then the `7` mask values at 4",
        "0.0, 0.0, 0.0, 0.0, -inf, -inf, -inf",
        "hides 3 of them",
        "rows 1..6 of",
        "`kq_scale` is `0.0625`",
        "`--kv int8` on the recorded command line",
        "LLAMA_FLASH_ATTN_TYPE_AUTO",
        "third_party/strata-llama/src/llama-context.cpp:3732-3738",
    };
    for (needles) |needle| try expect(std.mem.indexOf(u8, ops_readme, needle) != null);
    // The ulp bound the generated document names, spelled from the constant above so that a
    // regenerated file whose arithmetic moved fails here.
    var bound: [48]u8 = undefined;
    const measured = try std.fmt.bufPrint(&bound, "three cases is `{d}`", .{readme_worst_ulp});
    try expect(std.mem.indexOf(u8, ops_readme, measured) != null);
    try expect(std.mem.indexOf(u8, ops_readme, "three cases is `5000`") == null);
}
```
