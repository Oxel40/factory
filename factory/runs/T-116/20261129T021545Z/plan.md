PLAN
## T-116: Comments in the remaining golden op tests, part 1: fewer, and cite functions, not lines

## 1. Goal

Cut the comment lines in the four named golden op test files by more than half in total, replace
every remaining `path:N` citation in a comment with a reference **file and function** name checked
against the Strata checkout, and delete the comments that only narrate code -- changing not one
byte of code. The four files are delivered as whole-file appendices so the implementer copies
bytes instead of writing prose.

## 2. Assumptions

- The acceptance greps are the ones the task prints: they blank string literals before counting.
  The citations that survive blanking inside string literals (the README needle tables, the
  `ops/README.md` sentence copies) are **data** and stay byte for byte; only the citations in
  comments are removed. `hc_mix_test.zig` holds 2 such comment citations at base
  (`(sample.zig:355)`, `(src/models/qwen4exp.cpp:331)`); `router_test.zig`'s 1 raw hit is inside a
  string literal and is left alone.
- A kept base comment keeps its words. Sentences are deleted whole, never compressed into shorter
  sentences: every false or half-true line this factory shipped in a sweep came from compressing a
  true base sentence. The only kept text that is newly written is a reference citation.
- Every backticked name written into a comment was grepped in this session in
  `/home/erik/Documents/gits/Strata`; a name not found there is not cited. Measured: `row_norm`,
  which `tests/golden/gen/rms_norm.c` cites for the RMSNorm inner loop, does **not** exist in the
  checkout, so it is not copied -- `ggml_compute_forward_rms_norm_f32` is there and is used.
- A comment whose only purpose is to restate an adjacent `assert`/`expectEqual` of the same value
  is deleted rather than shortened.
- `pub_undocumented` covers `src/` only, so deleting a `///` above a private test constant is not a
  gate problem; it is judged by whether the constant's name already says it.
- The other golden test files, `tests/golden/compare.zig`, `sample.zig`, `ops_test.zig`,
  `ops_table.zig`, `tests/golden/gen/*` and `tests/golden/ops/README.md` are out of this task
  (BACKLOG part 2 covers the rest).

## 3. Files

Whole-file appendices only; no other file changes. Base line counts and comment-only line counts
are `grep -c '^[[:space:]]*//'` of the base file; the "after" column is the count inside the
fence of that appendix, and is `not run` until each fence is written and measured.

| file | base lines | base comment-only | after (fence) | appendix |
|---|---|---|---|---|
| `tests/golden/router_test.zig` | 867 | 141 | not run | Appendix A |
| `tests/golden/hc_mix_test.zig` | 830 | 182 | not run | Appendix B |
| `tests/golden/swiglu_test.zig` | 96 | 31 | not run | Appendix C |
| `tests/golden/rms_norm_test.zig` | 96 | 29 | not run | Appendix D |

Sum at base: 1889 lines, 383 comment-only lines. The task needs the after-sum below 191; the target
of these appendices is at most 175 (a fall of at least 208, 54%).

No file gains a line of code. With comments stripped (the task's own `sed`) each appendix must
reproduce the base file exactly (§6 step 2).

## 4. Design

There is no new code: no new function, type, constant or assertion. Every declaration, literal and
`assert` of the four files is carried unchanged, so §4 lists the comment classes the sweep rules on
and the citations it writes.

**Citations (the only text written).** Ported code names its reference file and function once, in
the doc comment that already carries the port, never a line number. Names grepped in Strata this
session, with the file that holds the definition:

| name | where it is defined | used by |
|---|---|---|
| `build_hc_mix`, `build_hc_combine` | `third_party/strata-llama/src/models/qwen4exp.cpp` | `hc_mix_test.zig` |
| `build_moe_ffn` | `third_party/strata-llama/src/llama-graph.cpp` | `router_test.zig` |
| `ggml_swiglu_split` | `third_party/llama.cpp/ggml/src/ggml.c`, declared in `ggml.h` | `swiglu_test.zig` |
| `ggml_compute_forward_glu` | `third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` | `swiglu_test.zig` |
| `ggml_v_expf` | `third_party/llama.cpp/ggml/src/ggml-cpu/vec.h` | `swiglu_test.zig`, `hc_mix_test.zig`, `router_test.zig` |
| `ggml_compute_forward_rms_norm_f32` | `third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp` | `rms_norm_test.zig` |
| `ggml_rms_norm`, `ggml_mul`, `ggml_add`, `ggml_scale`, `ggml_silu`, `ggml_soft_max`, `ggml_argsort_top_k`, `ggml_get_rows`, `ggml_sum_rows`, `ggml_clamp`, `ggml_div` | `third_party/llama.cpp/ggml/src/ggml.c` | all four |
| `ggml_compute_forward_mul` | `third_party/llama.cpp/ggml/src/ggml-cpu/binary-ops.cpp` | `rms_norm_test.zig` |

The two comment citations that must go:
- `hc_mix_test.zig:407` `...(sample.zig:355).` -- the sentence is about *this* repository's
  `sample.zig`, not the reference. A line number inside this repository goes stale exactly the same
  way, so the citation is deleted and the sentence kept: the guard it describes is pinned by the
  `UnknownOp` asserts in that test.
- `hc_mix_test.zig:748` `...(src/models/qwen4exp.cpp:331).` -- replaced by the function citation
  `build_hc_combine` of `qwen4exp.cpp`, the function whose own comment gives the reason: "2*sigmoid
  centres the scatter weights on 1, so a zero injection is a plain residual add". That quote is
  read out of the checkout this session (the `awk 'NR>=320 && NR<=345'` paste beside the appendix
  prose), not from memory.

**Classes of comment deleted (whole blocks or whole sentences, never reworded):**
1. Narration of the next line: a comment that repeats the declaration or the assert below it in
   other words (`/// Values of one case's aux section. Units: values.` over `aux_elements`),
   a reader helper's `/// Test helper: the `index`th f32 of the `case_index`th case's input
   section.` over a one-line body that says exactly that, and the `// --- ... ---` divider rules.
2. Restated guards: a comment that restates the check two lines below it (the `// one value per
   four bytes` over `expectEqual(@as(u32, 4), ...)`).
3. Cross-file narration of what another test file does, when the file's header already says it.
4. Unverifiable measurement prose: numbers no assert in the file pins, when the pinned value is
   already in the test (the 5-line block of gate percentiles over
   `expectEqual(@as(u32, 20_459), strict)` in `hc_mix_test.zig`). Where a measurement is pinned by
   an assert it stays.
5. History: a sentence that points at a plan instead of the code ("four variants of it measured in
   the plan" in `rms_norm_test.zig:49-51`); the claim that matters -- that the golden does not move
   with epsilon -- is kept only if the sentence still says why without the plan reference, else the
   block is deleted.

**What must stay true.** Two comments in these files are claims about what an optimized build does,
and both are kept only in the wording they already have (`hc_mix_test.zig:179-182`, the
`volatile`-load note; `swiglu_test.zig:23-28`, the ulp-bound note). Deleting part of them leaves a
dangling sentence, so they are shortened only by deleting a whole trailing sentence.

## 5. Template

No new code, so nothing to copy structurally. The precedent for the *shape* of the result is the
swept golden files of the previous comment task, `tests/golden/dense_attn_test.zig` (its file
header, its one-line constant docs, its `/// Test helper:` docs and its `// \`build.zig\` points
this at \`src/ops.zig\`` import note): this sweep brings the four files to that density and keeps
those import notes as they are.

## 6. Steps

1. Copy the four files from the task base (`git rev-parse --short HEAD` at the base of this run:
   see the orchestrator line in `factory/runs/T-116/20261129T021545Z/orchestrator.md`, `a1a5094`)
   into the scratch tree; `cd "$scratch" && timeout 700 zig build test` -- record that the tree is
   green before any edit. Baseline measured in this session: green, `fitness/run.sh` all gates
   passing (§8).
2. Write each appendix as the whole swept file, and check code identity per file:
   `sed 's://[^"]*::g; s/[[:space:]]*$//' tests/golden/FILE.zig | grep -vE '^[[:space:]]*//'`
   applied to the fenced file and to the base file, `diff` the two -- empty for all four.
3. `grep -c '^[[:space:]]*//'` each fenced file; the four counts are the §3 after-column, and their
   sum is below 191 (the task's half) and at or below 175 (this plan's target).
4. `grep -nE '[A-Za-z0-9_./-]+\.(zig|cpp|c|h|py|md):[0-9]+' tests/golden/router_test.zig
   tests/golden/hc_mix_test.zig tests/golden/swiglu_test.zig tests/golden/rms_norm_test.zig`:
   every hit that is not inside a string literal is a defect in an appendix. The hits inside string
   literals are the README needle tables and are unchanged from base.
5. `awk 'length > 100' plan.md` (no hit) and `zig fmt --check` on the four fenced files in the
   scratch tree; `timeout 700 zig build test` there, green.
6. `timeout 800 fitness/run.sh "$scratch" "$TMPDIR/fitness"` on the scratch tree that holds all four
   swept files; paste `line_citations`, `comment_ratio`, `comment_lines`, `symbols`, `citations`,
   and the `## Gates` block into §8 and paste the `.metrics` line into the
   `fitness-prediction` block.
7. `bash fitness/symbols.sh "$scratch" /home/erik/Documents/gits/Strata` and
   `bash fitness/citations.sh "$scratch" /home/erik/Documents/gits/Strata`: the swept files must
   add no bad symbol and no bad citation. Measured at base this session: `symbols 879 bad 1` (the
   one bad symbol is `src/cli/inspect.zig:134 dual_hidden_size`, outside the four files) and
   `citations 418 bad 0 unresolved 0`.
8. Read every kept comment block's last line for a sentence cut by a neighbouring deletion, and
   every kept `Units:` clause for the declarations still under it.
9. Implementer: apply the four appendices, run steps 2-5 against the working tree, then
   `timeout 700 zig build test` and `timeout 800 fitness/run.sh . "$TMPDIR/f"`, and report.

## 7. Tests

No test is added, renamed, deleted or edited, so no test name is written by this plan: the sweep
touches comment lines only, and step 2's diff proves the `test "..."` and `assert` lines are the
base's bytes. Checks the implementer runs:

1. Code identity per file (§6 step 2) -- the negative space of the whole task: any edit to a line
   that is not a comment fails here, including a `zig fmt` re-wrap of a long line.
2. Comment count per file (§6 step 3) and the aggregate fall below 191.
3. Citation grep (§6 step 4): zero comment citations in all four files after the sweep; the string
   literals that hold `src/llama-graph.cpp:2043-2144` and the other README needles are unchanged,
   because those numbers are pinned by the needle-table tests in these files.
4. `zig build test` green: the 538 test steps of the tree still pass, and the pins inside these
   four files are what prove the kept measurement comments (`router_ulp_max`, the `measured_ulp`
   tables, `strict == 20_459`, the `checksum_of_case` sums).
5. `fitness/run.sh`: `line_citations` and `comment_ratio` do not increase; no gate fails.
6. `zig fmt --check` clean on the four files.

## 8. Fitness risks

Rows are `fitness/manifest.json` (op, gate) beside the numbers my scratch run of the base tree
printed (`$TMPDIR/scratch/fit-base.md`, the run that also gave the metric keys below).

| gate / metric | manifest op | base measured in scratch | risk and how the appendices avoid it |
|---|---|---|---|
| `build_ok`, `test_ok`, `fmt_ok` | == 1 | 1, 1, 1 | a deleted comment inside a multi-line call, or a comment cut mid-sentence, breaks the build or `zig fmt`; §6 steps 2 and 5 |
| `line_citations` | no_increase, `<= 260` track | 110 | the sweep writes no numbered citation and removes the 2 in `hc_mix_test.zig`; expect 108 |
| `citations_bad` | `<= 0` | 0 | no new reference citation; `citations 418 bad 0 unresolved 0` at base |
| `symbols_bad` | no_increase | 1 | the one bad symbol is `src/cli/inspect.zig:134 dual_hidden_size`, outside these files; every backticked name in §4's table was grepped in the checkout, so no new one appears. `symbols 879 bad 1` at base |
| `comment_ratio` | `<= 0.33` | 0.326 | ~200 comment lines deleted, none added; expect ~0.307 |
| `line_length_max` | no_increase | 100 | no kept line is lengthened; a truncated comment line is a prefix of a base line |
| `fn_lines_max` | no_increase | 65 | no function body changes |
| `assert_density` | `>= 2` | 2.092 | asserts are carried byte for byte |
| `tests` | track | 538 | no test block added, removed or renamed |
| `vacuous_asserts`, `history_refs`, `layer_violations`, `unreferenced_files`, `unregistered_files`, `todo_count` | `<= 0` | 0 | unchanged; deleting the "measured in the plan" sentence only lowers `history_refs` |
| `mutation_score` / `equivalent_mutants` | `>= 0.9` | passes | comment-only diff; the evaluator's pass re-runs the same tests |

```fitness-prediction
{"build_ok": 1, "test_ok": 1, "fmt_ok": 1, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.0923566878980893, "tests": 538, "line_citations": 108, "comment_ratio": 0.307, "symbols_bad": 1, "citations_bad": 0, "history_refs": 0, "vacuous_asserts": 0}
```

Provisional: the values are the base tree's run plus the two citations and the comment lines the
appendices delete. Re-measured on the fenced scratch tree in §6 step 6 before this plan is final.

## 9. Out of scope

- No change to any file but the four named ones and this plan. In particular do not touch
  `tests/golden/compare.zig`, `tests/golden/sample.zig`, `tests/golden/ops_test.zig`,
  `tests/golden/ops_table.zig`, `tests/golden/gen/**`, `tests/golden/ops/README.md`, the other
  `tests/golden/*_test.zig`, or anything under `src/`.
- No code edit of any kind: no renamed constant, no changed literal, no moved `assert`, no added
  test, no re-wrapped line, no reflowed comment to fit the column limit. Do not "fix" a long line.
- Do not touch a string literal, a needle table, or the `expected` text of a README test: those
  `path:N` numbers are data pinned by tests.
- Do not cite a reference line number anywhere, including in a name you invent, and do not cite a
  name §4's table does not list.
- Do not run a whole-tree mutation pass; the evaluator's mutation check on the real diff is not the
  implementer's step.
- Do not sweep the remaining golden test files (BACKLOG part 2) or `src/` comments.

## Appendix A: `tests/golden/router_test.zig` (whole file, 800 lines)

```zig
//! The MoE router golden of `tests/golden/ops/router.bin`, read through the second op framing of
//! `tests/golden/sample.zig`. The file holds two cases of one gating: the expert logits of a token
//! drawn from the model's own router weight tensor, and a crafted ladder tied at the top-10
//! boundary. Each case records the 512 f32 logits, the 10 i32 expert ids `ggml_argsort_top_k`
//! puts first, and the 10 f32 weights `ggml_div` gave them.
const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig");
const compare = @import("compare.zig");
const ops = @import("ops");
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const router_bin = ops_table.bytes_of("router.bin");

/// The case kind of `tests/golden/ops/router.bin`, read from the table of `ops_table.zig`;
/// `sample.zig` compares it with the header word it reads. Units: none.
const op_id_router: u32 = ops_table.op_id_of("router.bin");

/// Experts the router scores, and how many of them the gating keeps. Units: experts.
const expert_count: u32 = 512;
const experts_used: u64 = 10;
const case_bytes: u64 = 2_144;
/// Bytes of one `i32` of the expert id section. Units: bytes.
const id_bytes: u64 = 4;

/// The logit the crafted case ties: experts 9 and 10 both hold `7.75f`. Units: an f32 bit pattern,
/// so the equality of the two logits is checked as bytes and not as a decimal.
const tied_logit: u32 = 0x40F80000;
const tied_first: i32 = 9;
const tied_second: i32 = 10;
const ladder_top: f32 = 10; // expert 0
const ladder_step: f32 = 0.25; // experts 0 through 8 step down by this
const ladder_low: f32 = 7.5; // expert 11
const ladder_tail_step: f32 = 0.01; // experts 11 and above step down by this
const ladder_tied: f32 = 7.75; // experts 9 and 10 hold exactly this
const ladder_last_above: u64 = 8; // the last expert above the tied pair

/// One case of the file, as bytes and as values.
const Case = struct {
    input_from: u64,
    input_to: u64,
    aux_from: u64,
    aux_to: u64,
    output_from: u64,
    output_to: u64,
    input_sum: u64,
    aux_sum: u64,
    output_sum: u64,
    ids: [experts_used]i32,
    weights: [experts_used]f32,
};

const cases = [_]Case{
    .{
        .input_from = 16,
        .input_to = 2064,
        .aux_from = 2064,
        .aux_to = 2104,
        .output_from = 2104,
        .output_to = 2144,
        .input_sum = 0x76468C58F7AC6270,
        .aux_sum = 0x286456819F975C95,
        .output_sum = 0x0CC7B8298EBAE55F,
        .ids = .{ 322, 35, 176, 374, 140, 130, 500, 71, 280, 417 },
        .weights = .{
            0.16416111588478088, 0.14294739067554474, 0.12478740513324738, 0.11609368771314621,
            0.09227695316076279, 0.07879491150379181, 0.07467948645353317, 0.06981588900089264,
            0.06874515116214752, 0.06769797950983047,
        },
    },
    .{
        .input_from = 2160,
        .input_to = 4208,
        .aux_from = 4208,
        .aux_to = 4248,
        .output_from = 4248,
        .output_to = 4288,
        .input_sum = 0x896267345D9BCCCB,
        .aux_sum = 0x43633E3FF0F885B4,
        .output_sum = 0x0ED5267B8B10E2CE,
        .ids = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 },
        .weights = .{
            0.24098007380962372,  0.18767547607421875,  0.14616179466247559,  0.11383092403411865,
            0.0886516198515892,   0.06904194504022598,  0.053769923746585846, 0.04187605902552605,
            0.032613106071949005, 0.025399113073945045,
        },
    },
};

const file_sum: u64 = 0x5ACD7D372FAF29F6;

/// The sums the README of the same run prints after each case, "Their weights sum to". Units: none.
const readme_weight_sums = [_]f64{ 0.99999997, 1.00000004 };

fn logit_at(input: []const u8, at: u64) f32 {
    assert(at < expert_count);
    const from = at * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, input[from..][0..4], .little));
}

fn id_at(aux: []const u8, at: u64) i32 {
    assert(at < experts_used);
    return std.mem.readInt(i32, aux[at * id_bytes ..][0..4], .little);
}

fn weight_at(output: []const u8, at: u64) f32 {
    assert(at < experts_used);
    const from = at * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, output[from..][0..4], .little));
}

/// The weight the gating's division gives the expert in `slot`, recomputed from the two input
/// sections: the softmax over the ten kept ids of `logits`, divided by the sum of those ten. Units:
/// none. The exponential is shifted by the highest kept logit, which leaves every quotient the
/// same and keeps the sum away from an overflow.
fn kept_weight(logits: []const u8, aux: []const u8, slot: u64) f32 {
    assert(slot < experts_used);
    var highest: f32 = logit_at(logits, @intCast(@max(id_at(aux, 0), 0)));
    for (0..experts_used) |at| {
        const value = logit_at(logits, @intCast(id_at(aux, at)));
        highest = @max(highest, value);
    }
    const shift: f64 = @as(f64, highest);
    var total: f64 = 0;
    for (0..experts_used) |at| {
        const value: f64 = @as(f64, logit_at(logits, @intCast(id_at(aux, at))));
        total += std.math.exp(value - shift);
    }
    assert(total > 0);
    const own: f64 = @as(f64, logit_at(logits, @intCast(id_at(aux, slot))));
    return @floatCast(std.math.exp(own - shift) / total);
}

fn recorded_weight_sum(output: []const u8) f64 {
    assert(output.len == experts_used * sample.f32_bytes_per_element); // one f32 per kept expert
    var total: f64 = 0;
    for (0..experts_used) |at| {
        total += @as(f64, weight_at(output, at));
    }
    return total;
}

comptime {
    assert(router_bin.len == 4_288);
    assert(cases.len == 2);
    assert(router_bin.len == cases.len * case_bytes);
    for (cases, 0..) |record, index| {
        const header = router_bin[index * case_bytes ..][0..sample.op_header_bytes];
        assert(std.mem.readInt(u32, header[0..4], .little) == op_id_router);
        assert(std.mem.readInt(u32, header[4..8], .little) == expert_count);
        assert(std.mem.readInt(u32, header[8..12], .little) == experts_used);
        assert(std.mem.readInt(u32, header[12..16], .little) == experts_used);
        const logits_bytes: u64 = @as(u64, expert_count) * sample.f32_bytes_per_element;
        const weights_bytes: u64 = experts_used * sample.f32_bytes_per_element;
        assert(record.input_to - record.input_from == logits_bytes);
        assert(record.aux_to - record.aux_from == experts_used * id_bytes);
        assert(record.output_to - record.output_from == weights_bytes);
        assert(record.aux_from == record.input_to);
        assert(record.output_from == record.aux_to);
    }
    assert(cases[1].input_from - sample.op_header_bytes == cases[0].output_to);
    assert(logit_at(router_bin[cases[1].input_from..cases[1].input_to], 9) == ladder_tied);
}

test "the file walks as two cases and each section is where the byte map says" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    var covered: u64 = 0;
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const at = @as(u64, @intFromPtr(got.input.ptr) - @intFromPtr(router_bin.ptr));
        assert(at == record.input_from); // the operand section is the file's own logits
        assert(@intFromPtr(got.aux.ptr) - @intFromPtr(router_bin.ptr) == record.aux_from);
        assert(@intFromPtr(got.output.ptr) - @intFromPtr(router_bin.ptr) == record.output_from);
        assert(got.input.len == record.input_to - record.input_from);
        assert(got.aux.len == record.aux_to - record.aux_from);
        assert(got.output.len == record.output_to - record.output_from);
        covered += sample.op_header_bytes + got.input.len + got.aux.len + got.output.len;
    }
    assert(covered == router_bin.len); // the two cases cover the file, padding and all
    assert(try walk.next() == null);
    assert(walk.rest.len == 0);
}

test "the two cases hold different logits and the same expert count, each finite" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    const first = try walk.next() orelse return error.TestUnexpectedResult;
    const second = try walk.next() orelse return error.TestUnexpectedResult;
    assert(!std.mem.eql(u8, first.input, second.input)); // model logits, then the crafted ladder
    assert(!std.mem.eql(u8, first.aux, second.aux)); // and two different sets of ids
    assert(first.input.len == @as(u64, expert_count) * sample.f32_bytes_per_element);
    for ([_]([]const u8){ first.input, second.input }) |input| {
        for (0..expert_count) |at| {
            assert(std.math.isFinite(logit_at(input, at))); // no NaN, no infinity: all_finite
        }
    }
    try std.testing.expectEqual(@as(u32, expert_count), first.element_count);
    try std.testing.expectEqual(@as(u32, expert_count), second.element_count);
    try std.testing.expectEqual(@as(u32, 10), first.aux_count);
    try std.testing.expectEqual(@as(u32, 10), second.aux_count);
    try std.testing.expectEqual(@as(u32, 10), first.output_count);
    try std.testing.expectEqual(@as(u32, 10), second.output_count);
}

fn ids_of(aux: []const u8) [experts_used]i32 {
    assert(aux.len == experts_used * id_bytes); // the section the header priced
    var ids: [experts_used]i32 = undefined;
    for (0..experts_used) |at| ids[@intCast(at)] = id_at(aux, at);
    return ids;
}

/// Whether `id` is one of `ids`. Units: none. Ten ids, so the scan is shorter than a table of 512.
fn is_kept(ids: [experts_used]i32, id: i32) bool {
    for (ids) |one| if (one == id) return true;
    return false;
}

fn header_bytes(id: u32, elements: u32, aux: u32, output: u32) [16]u8 {
    var bytes: [16]u8 = undefined;
    assert(bytes.len == sample.op_header_bytes);
    assert(id == sample.op_id_mrope or id == op_id_router); // one of the framing's two ids
    std.mem.writeInt(u32, bytes[0..4], id, .little);
    std.mem.writeInt(u32, bytes[4..8], elements, .little);
    std.mem.writeInt(u32, bytes[8..12], aux, .little);
    std.mem.writeInt(u32, bytes[12..16], output, .little);
    return bytes;
}

test "every kept id is an expert, kept once, and the id bytes are the table's ids" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const ids = ids_of(got.aux);
        for (ids) |id| {
            try std.testing.expect(id >= 0); // an expert number, never a negative index
            try std.testing.expect(id < @as(i32, @intCast(expert_count)));
        }
        for (0..experts_used) |first| {
            for (first + 1..experts_used) |second| assert(ids[first] != ids[second]); // kept once
        }
        for (0..experts_used) |at| {
            try std.testing.expectEqual(record.ids[@intCast(at)], id_at(got.aux, at));
        }
    }
}

test "the weight bytes are the table's weights, in the order the gating puts them" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        for (0..experts_used) |at| {
            const value = weight_at(got.output, at);
            try std.testing.expectEqual(record.weights[@intCast(at)], value);
            assert(value > 0); // a softmax probability over a positive sum
            assert(value <= 1);
            if (at + 1 < experts_used) {
                assert(value >= weight_at(got.output, at + 1)); // divided once, so the order stands
            }
        }
    }
}

test "the crafted case's logits are the ladder its README describes" {
    const input = router_bin[cases[1].input_from..cases[1].input_to];
    for (0..ladder_last_above + 1) |expert| {
        const step: f32 = @floatFromInt(expert);
        const want = ladder_top - step * ladder_step;
        try std.testing.expectApproxEqAbs(want, logit_at(input, expert), 1e-6);
    }
    assert(logit_bits(input, tied_first) == logit_bits(input, tied_second));
    assert(logit_bits(input, tied_first) == tied_logit);
    // The tie sits just past the top of the ladder: the pair at `ladder_last_above + 1` and
    // `+ 2` holds one bit pattern, and the next expert down the tail does not.
    assert(logit_bits(input, ladder_last_above + 1) == logit_bits(input, ladder_last_above + 2));
    assert(logit_bits(input, ladder_last_above + 2) != logit_bits(input, ladder_last_above + 3));
    for (ladder_tail_first..expert_count) |expert| {
        const back: f32 = @floatFromInt(expert - ladder_tail_first);
        const want = ladder_low - back * ladder_tail_step;
        try std.testing.expectApproxEqAbs(want, logit_at(input, expert), 1e-6);
    }
    assert(logit_bits(input, 274) != logit_bits(input, 276));
    assert(logit_at(input, 274) > logit_at(input, 276));
}

const ladder_tail_first: u64 = 11;

test "the crafted case's tie: one of the pair is kept, the other is dropped" {
    const input = router_bin[cases[1].input_from..cases[1].input_to];
    const ids = ids_of(router_bin[cases[1].aux_from..cases[1].aux_to]);
    assert(logit_bits(input, tied_first) == tied_logit);
    assert(logit_bits(input, tied_second) == tied_logit);
    var kept_pair: u32 = 0;
    for (ids) |id| kept_pair += @intFromBool(id == tied_first or id == tied_second);
    assert(kept_pair == 1); // the boundary falls inside the pair, and one of them is kept
    assert(ids[9] == tied_first); // this run's `std::sort` kept expert 9, as the README records
    assert(!is_kept(ids, tied_second));
    for (0..ladder_last_above + 1) |at| {
        try std.testing.expectEqual(@as(i32, @intCast(at)), ids[at]); // the ladder's own order
    }
}

test "the model case's ids are not the ladder's and its logits are not either" {
    const model_input = router_bin[cases[0].input_from..cases[0].input_to];
    const crafted_input = router_bin[cases[1].input_from..cases[1].input_to];
    const model_ids = ids_of(router_bin[cases[0].aux_from..cases[0].aux_to]);
    assert(logit_bits(model_input, 0) != logit_bits(crafted_input, 0));
    assert(model_ids[0] != 0); // the model's top expert is not expert 0
    var ascending: u32 = 0;
    for (0..experts_used - 1) |at| ascending += @intFromBool(model_ids[at] < model_ids[at + 1]);
    assert(ascending < experts_used - 1); // the crafted ids rise by expert; these do not
    assert(model_ids[0] > model_ids[1]); // and its top two are out of expert order
    assert(logit_bits(model_input, 322) != logit_bits(model_input, 35)); // its top two differ
    assert(logit_bits(model_input, 500) != logit_bits(model_input, 417)); // and so do its last two
}

test "each case's weights follow from that case's own logits and ids" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    for (cases) |record| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        for (0..experts_used) |at| {
            const made = kept_weight(got.input, got.aux, at);
            try std.testing.expectApproxEqAbs(weight_at(got.output, at), made, 1e-6);
            assert(std.math.isFinite(made)); // the shift kept the exponential off an overflow
            assert(record.ids[@intCast(at)] == id_at(got.aux, at)); // the table's id, in its slot
        }
    }
}

test "keeping the other tied expert of the crafted case would give the same last weight" {
    const crafted_start: u64 = cases[1].input_from - sample.op_header_bytes;
    const got = try sample.read_op_case(router_bin[crafted_start..], op_id_router);
    var swapped: [experts_used * id_bytes]u8 = undefined;
    for (0..experts_used) |at| {
        const id: i32 = if (at == experts_used - 1) tied_second else @intCast(at);
        std.mem.writeInt(i32, swapped[at * id_bytes ..][0..4], id, .little);
    }
    assert(id_at(&swapped, 9) == tied_second);
    assert(id_at(got.case.aux, 9) == tied_first); // the file kept one, this input the other
    const kept_as_written = weight_at(got.case.output, 9);
    const swapped_weight = kept_weight(got.case.input, &swapped, 9);
    try std.testing.expectApproxEqAbs(kept_as_written, swapped_weight, 1e-6);
}

test "the sum of each case's weights is the sum its README prints" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    for (readme_weight_sums) |printed| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const total = recorded_weight_sum(got.output);
        try std.testing.expectApproxEqAbs(total, printed, 1e-7);
        assert(total > 0.999); // divided by their own sum, so the ten weights make one
        assert(total < 1.001);
    }
}

test "the kept experts are the ten highest logits of their own case" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    for (cases) |_| {
        const got = try walk.next() orelse return error.TestUnexpectedResult;
        const ids = ids_of(got.aux);
        const tenth = logit_at(got.input, @intCast(ids[experts_used - 1]));
        var above_the_tenth: u32 = 0;
        for (0..expert_count) |expert| {
            const id: i32 = @intCast(expert);
            if (is_kept(ids, id)) continue;
            above_the_tenth += @intFromBool(logit_at(got.input, expert) > tenth);
        }
        assert(above_the_tenth == 0); // nothing outside the ten outranks the tenth
        for (0..experts_used - 1) |at| {
            const before = logit_at(got.input, @intCast(ids[at]));
            const after = logit_at(got.input, @intCast(ids[at + 1]));
            assert(before >= after); // arrival order is logit order
        }
    }
}

test "a cut router file is refused before any section is sliced" {
    // A header that is not whole, a whole header with no section, and a case cut at each of the
    // three section boundaries: each cut answers before any section is sliced.
    for ([_]u64{ 8, 16, 200, 2064, 2104 }) |end| {
        try std.testing.expectError(
            error.TruncatedOpCase,
            sample.read_op_case(router_bin[0..end], op_id_router),
        );
    }
    // A whole case without its last weight: the header prices 40 bytes of output, the buffer
    // holds 39, and the walk refuses instead of slicing past the end.
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.read_op_case(router_bin[0..2_143], op_id_router),
    ); // the first case without its last weight
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.read_op_case(router_bin[2_144..3_000], op_id_router),
    ); // the second case, cut inside its logits
    const whole = try sample.read_op_case(router_bin, op_id_router);
    assert(whole.case.input.len == @as(u64, expert_count) * sample.f32_bytes_per_element);
    assert(whole.rest.len == case_bytes); // the walk stops at the second case's header
    // No bytes at all: the walk's own entry point refuses, so no walk hands out zero cases.
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.OpCases.init("", op_id_router),
    );
}

test "a header that is not a router case is refused before its counts are measured" {
    const as_mrope = header_bytes(sample.op_id_mrope, expert_count, 10, 10);
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&as_mrope, op_id_router),
    );
    // The file itself, asked for by the rope id, its header only: had a count guard come first, the
    // 16-byte buffer would answer `TruncatedOpCase`, so `UnknownOp` pins the id guard above them.
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(router_bin[0..sample.op_header_bytes], sample.op_id_mrope),
    );
    // The same refusal through the walk, whose own entry point only refuses an empty buffer.
    var as_rope_file = try sample.OpCases.init(router_bin, sample.op_id_mrope);
    try std.testing.expectError(error.UnknownOp, as_rope_file.next());
    const as_router = header_bytes(op_id_router, expert_count, 10, 10);
    // The same id field read with the other byte order: the router's `1` is the little-endian bytes
    // `01 00 00 00`, and a header holding `0x01000000` is those four bytes reversed. A reader that
    // read the id field big-endian would take this header for a router case, so it is refused too.
    var id_reversed: [16]u8 = as_router;
    std.mem.writeInt(u32, id_reversed[0..4], 0x0100_0000, .little);
    assert(as_router[0] == 1); // the file's id byte, at the near end of the field
    assert(id_reversed[3] == 1); // and at the far end here, which reads as `0x01000000`
    try std.testing.expectError(
        error.UnknownOp,
        sample.read_op_case(&id_reversed, op_id_router),
    );
    var room: [2 * case_bytes]u8 = undefined;
    room[0..16].* = as_router;
    room[16..32].* = as_router;
    const got = try sample.read_op_case(&room, op_id_router);
    assert(got.case.element_count == expert_count);
    assert(got.case.aux_count == 10);
    assert(got.case.output_count == 10);
    assert(got.rest.len == case_bytes); // the second header is a whole second case away
}

test "a router case with an empty section is refused" {
    // One input per term of the empty guard, the other two counts left at the file's real values
    // (512 logits, 10 ids, 10 weights), so an empty section is the only thing to refuse.
    const count_offsets = [_]u64{ 4, 8, 12 }; // element_count, aux_count, output_count
    for (count_offsets) |at| {
        var head: [16]u8 = undefined;
        @memcpy(&head, router_bin[0..sample.op_header_bytes]);
        assert(std.mem.readInt(u32, head[at..][0..4], .little) > 0);
        std.mem.writeInt(u32, head[at..][0..4], 0, .little);
        try std.testing.expectError(
            error.EmptyOpCase,
            sample.read_op_case(&head, op_id_router),
        );
    }
}

test "a router header trips the guard that comes first when it trips two" {
    // Empty and over-large at once: the empty case is the one that is refused.
    const empty = header_bytes(op_id_router, 0, 200, 200);
    try std.testing.expectError(
        error.EmptyOpCase,
        sample.read_op_case(&empty, op_id_router),
    );
    // Over the element limit and over the aux limit at once: elements are priced first.
    const both_elements = header_bytes(op_id_router, 99_585, 200, 200);
    try std.testing.expectError(
        error.TooManyOpElements,
        sample.read_op_case(&both_elements, op_id_router),
    );
    // Over the aux limit and over the output limit at once: aux comes before output.
    const both_aux = header_bytes(op_id_router, 512, 513, 99_073);
    try std.testing.expectError(
        error.TooManyOpAuxValues,
        sample.read_op_case(&both_aux, op_id_router),
    );
    const over_output = header_bytes(op_id_router, 512, 10, 99_073);
    try std.testing.expectError(
        error.TooManyOpOutputValues,
        sample.read_op_case(&over_output, op_id_router),
    );
    const elements_at_max = sample.op_element_count_max;
    const aux_at_max = sample.op_aux_count_max;
    const at_the_limits = header_bytes(op_id_router, elements_at_max, aux_at_max, 10);
    try std.testing.expectError(
        error.TruncatedOpCase,
        sample.read_op_case(&at_the_limits, op_id_router),
    );
    var room: [400_440]u8 = undefined;
    room[0..16].* = at_the_limits;
    const wide = try sample.read_op_case(&room, op_id_router);
    assert(wide.case.input.len == @as(u64, elements_at_max) * sample.f32_bytes_per_element);
    assert(wide.case.aux.len == @as(u64, aux_at_max) * id_bytes);
    assert(wide.rest.len == 400_440 - 16 - 398_336 - 2_048 - 40);
}

test "the file and each case's three sections carry the checksums they were measured from" {
    try std.testing.expectEqual(file_sum, sample.checksum(router_bin));
    for (cases) |record| {
        const input = router_bin[record.input_from..record.input_to];
        const aux = router_bin[record.aux_from..record.aux_to];
        const output = router_bin[record.output_from..record.output_to];
        try std.testing.expectEqual(record.input_sum, sample.checksum(input));
        try std.testing.expectEqual(record.aux_sum, sample.checksum(aux));
        try std.testing.expectEqual(record.output_sum, sample.checksum(output));
    }
    assert(cases[0].aux_sum != cases[1].aux_sum); // the two cases keep different experts
}

fn logit_bits(input: []const u8, at: u64) u32 {
    assert(at < expert_count);
    const from = at * sample.f32_bytes_per_element;
    return std.mem.readInt(u32, input[from..][0..4], .little);
}

/// The README the same run of `tests/golden/gen/run.sh` wrote beside the file.
const router_readme = @embedFile("ops/README.md");

test "the README records the router's parameters and the calls that produced them" {
    for ([_][]const u8{
        "## MoE router gating",
        "`router.bin`",
        "`512`, `qwen4exp.expert_count`",
        "`10`, `qwen4exp.expert_used_count`",
        "ggml_soft_max",
        "ggml_argsort_top_k",
        "ggml_get_rows",
        "ggml_sum_rows",
        "ggml_clamp",
        "ggml_div",
        "src/llama-graph.cpp:2043-2144",
        "6.10351562e-05",
        "expert_weights_scale is held by no metadata key",
        "expert_group_count: `0`",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, router_readme, needle) != null);
    }
    var rows: u32 = 0;
    var rest: []const u8 = router_readme;
    while (std.mem.indexOf(u8, rest, "| router.bin | MoE router |")) |hit| {
        rows += 1;
        rest = rest[hit + 1 ..];
    }
    assert(rows == cases.len); // one table row per case of the file
}

test "the README's slot lines and tie paragraph name the experts the bytes hold" {
    for (cases) |record| {
        const aux = router_bin[record.aux_from..record.aux_to];
        for (0..experts_used) |at| {
            var printed: [48]u8 = undefined;
            const line = try std.fmt.bufPrint(&printed, "slot {d}: expert `{d}`,", .{
                at, id_at(aux, at),
            });
            assert(std.mem.indexOf(u8, router_readme, line) != null);
        }
    }
    // The paragraph about the tie says which of the pair this run kept; the id bytes say the same.
    assert(std.mem.indexOf(u8, router_readme, "experts `9` and `10` both hold the logit") != null);
    assert(std.mem.indexOf(u8, router_readme, "kept expert `9`") != null);
    assert(std.mem.indexOf(u8, router_readme, "dropped expert `10`") != null);
    assert(id_at(router_bin[cases[1].aux_from..cases[1].aux_to], 9) == tied_first);
}

test "a router file with a case after the last one is refused" {
    var twice: [2 * router_bin.len]u8 = undefined;
    @memcpy(twice[0..router_bin.len], router_bin);
    @memcpy(twice[router_bin.len..], router_bin);
    var walk = try sample.OpCases.init(&twice, op_id_router);
    // The framing's own case limit is `op_case_count_max`, and it fires before the next header is
    // read, so the junk after the last allowed case answers the limit and not a short read.
    for (0..sample.op_case_count_max) |_| _ = try walk.next();
    try std.testing.expectError(error.OpCaseCountTooLarge, walk.next());
    // Two whole cases and one header more: the walk hands out the two and refuses the header.
    var extra: [2 * case_bytes + 16]u8 = undefined;
    @memcpy(extra[0..router_bin.len], router_bin);
    @memcpy(extra[router_bin.len..], router_bin[0..sample.op_header_bytes]);
    var short_walk = try sample.OpCases.init(&extra, op_id_router);
    _ = try short_walk.next();
    _ = try short_walk.next();
    try std.testing.expectError(error.TruncatedOpCase, short_walk.next());
    assert(short_walk.rest.len == sample.op_header_bytes);
}

/// The largest difference this op is allowed against its golden cases, in f32 ulps per weight.
const router_ulp_max: u32 = 2;

/// The slots of a case whose weight the two exponentials disagree about, as a bit mask over slot
/// numbers: the model case disagrees at slots 1, 3, 4, 7 and 9, the crafted case at slots 0, 1, 3,
/// 4, 7 and 9. Every one of them is a weight `@exp` and `ggml_v_expf` put a step apart before the
/// division; no slot of either case is further than `router_ulp_max`.
const model_moved_slots: u16 = (1 << 1) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 9);
const crafted_moved_slots: u16 = model_moved_slots | (1 << 0);

const unwritten = compare.unwritten;
const ulp_difference = compare.ulp_difference; // the ulp distance of the whole golden area
const worst_ulp_difference = compare.worst_ulp_difference; // and its worst-of-a-section report

/// What one comparison of an op's weights against a golden output section reports.
const Report = struct {
    differing_weights: u32,
    worst_ulp: u32,
    worst_slot: u32,
    moved_slots: u16,
    total_made: f64,
};

/// Test helper: what one weight adds to a report: its share of the sum, the count and mask of the
/// weights that differ, and the worst distance so far.
fn add_weight(report: *Report, slot: u32, apart: u32, made: f32) void {
    assert(apart <= router_ulp_max); // a weight outside the bound is refused, not absorbed
    report.total_made += @as(f64, made);
    if (apart == 0) return;
    report.differing_weights += 1;
    report.moved_slots |= @as(u16, 1) << @as(u4, @intCast(slot));
    if (apart > report.worst_ulp) {
        report.worst_ulp = apart;
        report.worst_slot = slot;
    }
}

/// Test helper: the worst ulp difference between the `made.len` weights `made` holds and the f32
/// values `output` holds, slot by slot, and this file's own two additions to it: the sum of the
/// weights and the mask of the slots whose weight differs.
fn compare_weights(made: []const f32, output: []const u8) Report {
    assert(made.len * sample.f32_bytes_per_element == output.len); // the section the header priced
    const shared = worst_ulp_difference(made, output);
    var report: Report = .{
        .differing_weights = 0,
        .worst_ulp = 0,
        .worst_slot = 0,
        .moved_slots = 0,
        .total_made = 0.0,
    };
    for (made, 0..) |value, index| {
        const at = index * sample.f32_bytes_per_element;
        const golden_bits = std.mem.readInt(u32, output[at..][0..4], .little);
        add_weight(&report, @intCast(index), ulp_difference(value, @bitCast(golden_bits)), value);
    }
    assert(shared.worst_ulp == report.worst_ulp); // the two scans agree on the worst distance
    assert(shared.differing_elements == report.differing_weights); // on how many weights moved
    assert(shared.worst_index == report.worst_slot); // and on the slot that reached it first
    return report;
}

/// Test helper: the `experts_used` expert ids of a case's second section, as the `u32` the op
/// writes them in.
fn golden_ids(aux: []const u8) [experts_used]u32 {
    assert(aux.len == experts_used * 4); // one i32 per kept expert, as the header prices it
    var ids: [experts_used]u32 = undefined;
    for (0..experts_used) |slot| {
        const signed = std.mem.readInt(i32, aux[@intCast(slot * 4)..][0..4], .little);
        assert(signed >= 0); // an expert number, never a negative index
        ids[slot] = @intCast(signed);
    }
    return ids;
}

fn logit_at_slot(input: []const u8, slot: u32) f32 {
    assert(slot < expert_count); // an expert of this case
    const at = slot * sample.f32_bytes_per_element;
    return @bitCast(std.mem.readInt(u32, input[at..][0..4], .little));
}

/// Test helper: the gating of one case, its logits read out of the file and its two outputs
/// compared with the two sections ggml wrote.
fn gate_case(case: sample.OpCase) !Report {
    try std.testing.expectEqual(expert_count, case.element_count); // the README's expert count
    try std.testing.expectEqual(experts_used, case.aux_count); // and the experts it keeps
    try std.testing.expectEqual(experts_used, case.output_count); // one weight per kept expert
    // A top-k op writes a different count from the one it reads: 10 weights out of 512 logits. That
    // inequality is what the second framing of `sample.zig` leaves to this file to pin.
    try std.testing.expect(case.output_count < case.element_count);
    try std.testing.expectEqual(@as(u64, expert_count) * 4, case.input.len);
    try std.testing.expectEqual(@as(u64, experts_used) * 4, case.aux.len);
    try std.testing.expectEqual(@as(u64, experts_used) * 4, case.output.len);

    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = @splat(unwritten);
    var ids: [experts_used]u32 = @splat(0xFFFF_FFFF); // an id no expert of this case can hold
    var weights: [experts_used]f32 = @splat(unwritten); // a weight the op forgot to write stays
    compare.f32_values(case.input, logits[0..]);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);

    const want = golden_ids(case.aux);
    for (ids, 0..) |id, slot| try std.testing.expectEqual(want[slot], id); // the ids, exactly
    // The ids are distinct experts of this case, which is what makes the two comparisons above
    // about ten different experts and not ten readings of one.
    for (0..experts_used) |first| {
        for (first + 1..experts_used) |second| try std.testing.expect(ids[first] != ids[second]);
        try std.testing.expect(ids[first] < expert_count);
    }
    // The op kept the experts of the largest logits and dropped the rest: every kept expert
    // outranks every dropped one, read off the operand section and not off the ids.
    const tenth = logit_at_slot(case.input, ids[experts_used - 1]);
    for (0..expert_count) |expert| {
        var kept: bool = false;
        for (ids) |id| kept = kept or id == @as(u32, @intCast(expert));
        if (!kept) try std.testing.expect(logit_at_slot(case.input, @intCast(expert)) <= tenth);
    }
    // Every weight was written: an unwritten slot keeps `unwritten`, a NaN, whose bit pattern no
    // weight of either case holds.
    for (weights) |weight| try std.testing.expect(std.math.isFinite(weight));
    return compare_weights(weights[0..], case.output);
}

test "both cases of router.bin gate to the ids ggml chose and within 2 ulps of its weights" {
    const moved = [_]u16{ model_moved_slots, crafted_moved_slots };
    const differing = [_]u32{ 5, 6 };
    const worst_ulp = [_]u32{ 1, 2 };
    const worst_slot = [_]u32{ 1, 1 };
    // The sum of the weights the op wrote, in the order the gating puts them: 1, because the gating
    // divides the kept weights by their own sum, and the two printed values are the measured sums.
    const sums = [_]f64{ 1.000000015, 0.999999961 };
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    var walked: u32 = 0;
    var worst_of_both: u32 = 0;
    while (try walk.next()) |case| : (walked += 1) {
        const report = try gate_case(case);
        try std.testing.expectEqual(moved[walked], report.moved_slots);
        try std.testing.expectEqual(differing[walked], report.differing_weights);
        try std.testing.expectEqual(worst_ulp[walked], report.worst_ulp);
        try std.testing.expectEqual(worst_slot[walked], report.worst_slot);
        try std.testing.expectApproxEqAbs(sums[walked], report.total_made, 1e-9);
        if (report.worst_ulp > worst_of_both) worst_of_both = report.worst_ulp;
    }
    try std.testing.expectEqual(@as(u32, sample.op_case_count), walked); // both cases of the file
    try std.testing.expectEqual(@as(u64, 0), walk.rest.len); // and the walk ended at its end
    try std.testing.expectEqual(router_ulp_max, worst_of_both);
}

test "the crafted case's tie is decided by the op the way the file records it" {
    var walk = try sample.OpCases.init(router_bin, op_id_router);
    _ = try walk.next(); // the model case, whose 512 probabilities all differ from each other
    const crafted = try walk.next() orelse return error.TestUnexpectedResult;
    var logits: [expert_count]f32 = undefined;
    var scratch: [expert_count]f32 = undefined;
    var ids: [experts_used]u32 = undefined;
    var weights: [experts_used]f32 = undefined;
    compare.f32_values(crafted.input, logits[0..]);
    ops.route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    // Experts 9 and 10 hold the same logit (`router_test.zig` pins those bytes), so the op's own
    // probabilities for them are equal, and the tenth slot went to the lower index of the pair.
    const ninth = logits[9];
    try std.testing.expectEqual(ninth, logits[10]);
    try std.testing.expectEqual(@as(u32, 9), ids[experts_used - 1]);
    var kept_tied: u32 = 0;
    for (ids) |id| kept_tied += @intFromBool(id == 9 or id == 10);
    try std.testing.expectEqual(@as(u32, 1), kept_tied); // one of the pair kept, the other dropped
    try std.testing.expectEqual(@as(u32, 9), golden_ids(crafted.aux)[experts_used - 1]);
}

test "the op's ids are the same ten experts whichever order its slots are asked in" {
    // The two cases agree on nothing but their counts, so a case's ten ids are a fact about that
    // case's logits: asking for more slots than ten keeps going down the same list, and asking for
    // fewer takes its front.
    var logits: [expert_count]f32 = undefined;
    compare.f32_values(router_bin[16..2064], logits[0..]); // the model case's operand section
    var scratch: [expert_count]f32 = undefined;
    var ten_ids: [experts_used]u32 = undefined;
    var ten_weights: [experts_used]f32 = undefined;
    ops.route(ten_ids[0..], ten_weights[0..], logits[0..], scratch[0..]);
    var scratch_more: [expert_count]f32 = undefined;
    var more_ids: [14]u32 = undefined;
    var more_weights: [14]f32 = undefined;
    ops.route(more_ids[0..14], more_weights[0..14], logits[0..], scratch_more[0..]);
    for (0..experts_used) |slot| try std.testing.expectEqual(ten_ids[slot], more_ids[slot]);
    for (experts_used..14) |slot| {
        try std.testing.expect(more_ids[slot] < expert_count);
        try std.testing.expect(more_weights[slot] <= more_weights[slot - 1]);
    }
    var scratch_one: [expert_count]f32 = undefined;
    var one_id: [1]u32 = undefined;
    var one_weight: [1]f32 = undefined;
    ops.route(one_id[0..1], one_weight[0..1], logits[0..], scratch_one[0..]);
    try std.testing.expectEqual(ten_ids[0], one_id[0]);
    try std.testing.expectEqual(@as(f32, 1.0), one_weight[0]); // one expert divided by itself
}

test "the ulp distance counts f32 steps, and the bound sits between 2 and 3 of them" {
    const one: f32 = 1.0; // bits 0x3f80_0000, the ulp of this binade is 2^-23
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, @bitCast(@as(u32, 0x3F80_0001))));
    const up_2: f32 = @bitCast(@as(u32, 0x3F80_0002));
    const up_3: f32 = @bitCast(@as(u32, 0x3F80_0003));
    try std.testing.expectEqual(@as(u32, 2), ulp_difference(one, up_2));
    try std.testing.expectEqual(@as(u32, 3), ulp_difference(one, up_3));
    // The bound on both sides of itself, measured with the distance the weights are judged by: 2
    // steps fit `router_ulp_max` and 3 do not, so the constant moved by one fails here.
    try std.testing.expect(ulp_difference(one, up_2) <= router_ulp_max);
    try std.testing.expect(!(ulp_difference(one, up_3) <= router_ulp_max));
    const weight: f32 = 0.164161116; // the model case's first weight, bits 0x3E28_5107
    const weight_2: f32 = @bitCast(@as(u32, @bitCast(weight)) + 2);
    try std.testing.expectEqual(@as(u32, 2), ulp_difference(weight_2, weight));
    try std.testing.expect(ulp_difference(weight_2, weight) <= router_ulp_max);
    // The two orders of 1.0 sit 1 apart across zero, and an unwritten slot (a NaN) is billions of
    // steps away, so a weight the op never wrote is never inside the bound.
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(0.0, -0.0));
    const nan: f32 = unwritten; // what an unwritten output slot holds
    try std.testing.expect(!(ulp_difference(nan, one) <= router_ulp_max));
}
```

## Appendix B: `tests/golden/hc_mix_test.zig` (whole file, 733 lines)

```zig
//! The hyper-connection mix and combine of `tests/golden/ops/hc_mix.bin`, the sixth case kind of
//! the second op framing. Two cases of one token: case 0 is `build_hc_mix` of `blk.0.hc_attn_*`
//! with its `inject` projection and `build_hc_combine` on top, and case 1 is the model's final
//! mixer, `output_hc_*`, which has no inject. Each case records the four streams, the gamma row the
//! grouped norm scales by, and the results of the two projections, and what the elementwise steps
//! between them wrote: the normed streams, the `silu` of the scaled down-projection, the mixed
//! stream and, for case 0, the combined streams. The bytes come from `tests/golden/gen/hc_mix.c`,
//! which builds the non-fused ggml graph of `llama_model_qwen4exp::graph` and computes it on one
//! thread.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const sample = @import("sample.zig");
const compare = @import("compare.zig"); // the ulp harness the golden op test files share
const ops = @import("ops");
const ulp_difference = compare.ulp_difference; // the three the shared harness holds
const worst_ulp_difference = compare.worst_ulp_difference;
const ops_table = @import("ops_table.zig"); // one row per golden op file of tests/golden/ops/

const hc_mix_bin: []const u8 = @embedFile("ops/hc_mix.bin"); // `++` below needs the array type
const ops_readme: []const u8 = @embedFile("ops/README.md");

const hc_op_id: u32 = sample.op_id_hc_mix;
/// Hyper-connection streams of each case, `qwen4exp.hyper_connection.count`. Units: streams.
const streams: u32 = 4;
/// Width of one stream, `embedding_length`. Units: elements.
const width: u32 = 2560;
/// Elements of all four streams, `hc_dim` of `build_hc_mix`. Units: elements.
const dim: u32 = streams * width; // 10 240
/// Rank of the two projections, `qwen4exp.hyper_connection.low_rank`. Units: elements.
const rank: u32 = 320;
const aux_elements: u32 = 5;
const case_count: u32 = 2;

/// Input element offsets: the streams, then the gamma row, then case 0's block output and the
/// residual streams the combine adds to. Units: elements.
const gamma_at: u32 = dim; // 10 240
const block_at: u32 = 2 * dim; // 20 480
const residual_at: u32 = 2 * dim + width; // 23 040
/// Elements of each case's input section; case 1 stops after the gamma row. Units: elements.
const mix_input_elements: u32 = residual_at + dim; // 33 280
const head_input_elements: u32 = 2 * dim; // 20 480

const lo_at: u32 = dim; // 10 240
const gate_at: u32 = dim + rank; // 10 560
const silu_at: u32 = gate_at + dim; // 20 800
const mixed_at: u32 = silu_at + rank; // 21 120
const inject_at: u32 = mixed_at + width; // 23 680
const combine_at: u32 = inject_at + streams; // 23 684
const head_output_elements: u32 = mixed_at + width; // 23 680
const mix_output_elements: u32 = combine_at + dim; // 33 924

const mix_case_bytes: u64 = 16 + (mix_input_elements + aux_elements + mix_output_elements) * 4;
const head_case_bytes: u64 = 16 + (head_input_elements + aux_elements + head_output_elements) * 4;
const file_bytes: u64 = mix_case_bytes + head_case_bytes;

/// Widest f32 difference the re-derived steps may have from the recorded ones. Units: ulps.
const hc_ulp_max: u32 = 20_480;

const measured_ulp = [_][3]u32{
    .{ 16, 2, 17_408 }, // case 0: the attn mix and its combine
    .{ 23, 2, 20_480 }, // case 1: the final mixer
};
const measured_combine_ulp: u32 = 8_192;
const silu_step_differing: u32 = 320;
const divided_first_differing = [_]u32{ 2_429, 2_488 };
const combine_weight_differing: u32 = 10_240;

const Case = struct {
    range: compare.CaseRange,
    input_elements: u32,
    output_elements: u32,
    input_checksum: u64,
    aux_checksum: u64,
    output_checksum: u64,
};

const cases = [_]Case{
    .{
        .range = .{ .first_byte = 0, .last_byte = mix_case_bytes },
        .input_elements = mix_input_elements,
        .output_elements = mix_output_elements,
        .input_checksum = 11_266_661_621_738_895_672,
        .aux_checksum = 7_844_864_262_382_133_787,
        .output_checksum = 14_793_593_696_044_912_927,
    },
    .{
        .range = .{ .first_byte = mix_case_bytes, .last_byte = file_bytes },
        .input_elements = head_input_elements,
        .output_elements = head_output_elements,
        .input_checksum = 15_005_831_111_181_495_619,
        .aux_checksum = 7_967_249_802_182_451_186,
        .output_checksum = 607_593_814_869_851_528,
    },
};

const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

comptime {
    assert(hc_mix_bin.len == file_bytes);
    assert(cases.len == sample.op_case_count);
    assert(compare.cover_of(&cases, hc_mix_bin.len) == .ok);
    assert(mix_case_bytes == 268_852);
    assert(mix_input_elements == 33_280);
    assert(mix_output_elements == 33_924);
    assert(head_input_elements == 20_480);
    assert(head_output_elements == 23_680);
    assert(head_case_bytes == 176_676);
    assert(file_bytes == 445_528);
    // Neither case sits at the framing's count limits, so a header one value wider is an input
    // the walk reads rather than refuses: the limits are `gdn_step.bin`'s test to pin.
    assert(mix_input_elements < sample.op_element_count_max);
    assert(mix_output_elements < sample.op_output_count_max);
    assert(aux_elements < sample.op_aux_count_max);
    // The byte map: each operand's range ends before the next one begins, so an offset read
    // against one of them cannot land in its neighbour.
    assert(width < dim); // one stream ends well inside the four
    assert(gamma_at == dim and gamma_at + dim == block_at);
    assert(block_at + width == residual_at);
    assert(head_input_elements == block_at); // case 1 has no block row and no residual row
    assert(lo_at == dim and lo_at + rank == gate_at);
    assert(gate_at + dim == silu_at and silu_at + rank == mixed_at);
    assert(mixed_at + width == inject_at and inject_at + streams == combine_at);
    assert(head_output_elements == inject_at); // case 1 has no inject row and no combined streams
    assert(cases[0].input_checksum != cases[1].input_checksum);
    assert(cases[0].output_checksum != cases[1].output_checksum);
    assert(cases[0].aux_checksum != cases[1].aux_checksum);
    assert(dim > rank); // the projection's result is the short row of the two
    assert(mix_input_elements != head_input_elements);
    assert(mix_output_elements != head_output_elements);
}

/// Test helper: the `index`th f32 of `section`, little-endian like every section of this framing.
/// The four bytes come through a `volatile` pointer: every section this file reads is embedded, so
/// an optimized build otherwise folds the derive it feeds, and its `@exp` of a recorded gate
/// answers bits the `Debug` run of the same source does not -- the pinned distances of the
/// `measured_ulp` tables move with it.
fn at(section: []const u8, index: u32) f32 {
    assert(section.len % 4 == 0); // a section of this framing holds whole f32 values
    assert(index * 4 + 4 <= section.len);
    const bytes: *const volatile [4]u8 = section[index * 4 ..][0..4];
    const raw: [4]u8 = bytes.*; // the load a constant fold cannot see through
    return @bitCast(std.mem.readInt(u32, &raw, .little));
}

/// Test helper: the `values.len` f32 of `bytes`, little-endian, copied into `values`.
fn f32_values(bytes: []const u8, values: []f32) void {
    assert(bytes.len == values.len * 4); // one f32 per four bytes, and no tail between sections
    for (values, 0..) |*value, index| value.* = at(bytes, @intCast(index));
}

fn input_at(case_index: u32, index: u32) f32 {
    assert(index < cases[case_index].input_elements); // that case's input, not its aux section
    return at(section_of(case_index, .input), index);
}

fn aux_at(case_index: u32, index: u32) f32 {
    assert(index < aux_elements); // five values, whatever the case's two sections hold
    return at(section_of(case_index, .aux), index);
}

fn output_at(case_index: u32, index: u32) f32 {
    assert(index < cases[case_index].output_elements);
    return at(section_of(case_index, .output), index);
}

const Section = enum { input, aux, output };

fn section_of(case_index: u32, which: Section) []const u8 {
    assert(case_index < case_count);
    const input = cases[case_index].input_elements * 4;
    const first = cases[case_index].range.first_byte + 16 + switch (which) {
        .input => @as(u32, 0),
        .aux => input,
        .output => input + aux_elements * 4,
    };
    const len = switch (which) {
        .input => input,
        .aux => aux_elements * 4,
        .output => cases[case_index].output_elements * 4,
    };
    assert(first + len <= hc_mix_bin.len); // the section lies inside the file
    return hc_mix_bin[first .. first + len];
}

/// Test helper: how many of the `made.len` values differ, in bits, from the `golden.len` bytes
/// beside them. This is the count that separates two orders of summation, where a ulp bound
/// inside the recorded noise would not.
fn bits_differing(made: []const f32, golden: []const u8) u32 {
    assert(made.len * 4 == golden.len);
    assert(made.len > 0);
    var count: u32 = 0;
    for (made, 0..) |value, index| {
        const bits = std.mem.readInt(u32, golden[index * 4 ..][0..4], .little);
        if (@as(u32, @bitCast(value)) != bits) {
            count += 1;
        }
    }
    return count;
}

const Shape = struct {
    streams: u32, // the aux section's first value
    width: u32, // its second
    rank: u32, // its third
    epsilon: f32, // its fourth, the RMSNorm epsilon
    inject: bool, // its fifth: does this case have an inject and a combine at all
};

fn shape_of(case_index: u32) Shape {
    const shape = Shape{
        .streams = @intFromFloat(aux_at(case_index, 0)),
        .width = @intFromFloat(aux_at(case_index, 1)),
        .rank = @intFromFloat(aux_at(case_index, 2)),
        .epsilon = aux_at(case_index, 3),
        .inject = aux_at(case_index, 4) != 0,
    };
    assert(shape.streams == streams and shape.width == width); // the shape the offsets assume
    assert(shape.rank == rank);
    assert(shape.epsilon > 0 and shape.epsilon < 1); // an epsilon of the RMSNorm's usual size
    return shape;
}

/// Test helper: the reciprocal rms scale of one stream of `case_index`, a sum over that stream's
/// own `width` squares and nothing else -- the grouping under test.
fn rms_scale(case_index: u32, stream: u32) f32 {
    assert(stream < streams);
    var sum: f32 = 0;
    for (0..width) |column| {
        const element: u32 = @intCast(column); // the helpers below take a u32 element index
        const value = input_at(case_index, stream * width + element);
        sum += value * value;
    }
    const mean = sum / @as(f32, @floatFromInt(width));
    assert(mean > 0); // the drawn stream is not all zeros, so the scale is finite
    return 1.0 / @sqrt(mean + shape_of(case_index).epsilon);
}

fn derive_xn(case_index: u32, stream: u32, element: u32, scale: f32) f32 {
    assert(stream < streams and element < width);
    const gamma = input_at(case_index, gamma_at + stream * width + element);
    assert(std.math.isFinite(gamma)); // the row is the model's own weights, not a drawn NaN
    return (input_at(case_index, stream * width + element) * scale) * gamma;
}

/// Test helper: the case's `silu` step, `x / (1 + exp(-x))` of the down-projection's result divided
/// by the stream count -- `ggml_scale(lo, 1/hc)` then `ggml_silu` in the graph.
fn derive_silu(case_index: u32, index: u32) f32 {
    assert(index < rank); // one entry per rank element, not per stream element
    const scaled = output_at(case_index, lo_at + index) / @as(f32, @floatFromInt(streams));
    return scaled / (1.0 + @exp(-scaled));
}

/// Test helper: the mixed stream of one element, in the order `build_hc_mix` adds the four streams:
/// stream 0 first, then 1, 2 and 3, with the division by the stream count once at the end.
fn derive_mixed(case_index: u32, element: u32, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |s| {
        const stream: u32 = @intCast(s); // the helpers below take a u32 stream index
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated; // stream by stream, the order the graph's four `ggml_add` nodes give
    }
    assert(std.math.isFinite(total));
    return total / @as(f32, @floatFromInt(streams));
}

/// Test helper: the combine of one element of one stream: the residual, plus the block output
/// scaled by that stream's `2 * sigmoid(inject / streams)`.
fn derive_combine(case_index: u32, stream: u32, element: u32) f32 {
    assert(stream < streams and element < width);
    assert(cases[case_index].output_elements == mix_output_elements); // only the mix case combines
    const weight = 2.0 * sigmoid(
        output_at(case_index, inject_at + stream) / @as(f32, @floatFromInt(streams)),
    );
    const block = input_at(case_index, block_at + element);
    return input_at(case_index, residual_at + stream * width + element) + block * weight;
}

fn sigmoid(x: f32) f32 {
    assert(std.math.isFinite(x)); // a gate the record holds is never an infinity
    return 1.0 / (1.0 + @exp(-x));
}

fn scales_of(case_index: u32) [streams]f32 {
    var scales: [streams]f32 = undefined;
    for (0..streams) |stream| {
        scales[stream] = rms_scale(case_index, @intCast(stream));
        assert(std.math.isFinite(scales[stream]) and scales[stream] > 0);
    }
    return scales;
}

test "the second framing's sixth kind walks two cases that cover the file exactly" {
    var walk = try sample.OpCases.init(hc_mix_bin, hc_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(hc_op_id, found.op_id);
        try expectEqual(expect_case.input_elements, found.element_count);
        try expectEqual(aux_elements, found.aux_count);
        try expectEqual(expect_case.output_elements, found.output_count);
        assert(found.input.len == expect_case.input_elements * 4);
        assert(found.aux.len == aux_elements * 4);
        assert(found.output.len == expect_case.output_elements * 4);
        const first = expect_case.range.first_byte + 16;
        assert(first == found.input.ptr - hc_mix_bin.ptr);
        const aux_first = first + found.input.len;
        assert(aux_first == found.aux.ptr - hc_mix_bin.ptr);
        const out_first = aux_first + found.aux.len;
        assert(out_first == found.output.ptr - hc_mix_bin.ptr);
        assert(first < aux_first and aux_first < out_first); // the three sections do not overlap
    }
    assert(try walk.next() == null); // the two cases cover the file, so the walk is done
    try expectError(error.TruncatedOpCase, walk_all(hc_mix_bin[0 .. file_bytes - 1], 1));
    const cut_input = hc_mix_bin[mix_case_bytes..][0 .. 16 + head_input_elements * 4 - 1];
    try expectError(error.TruncatedOpCase, walk_all(cut_input, 0));
    // The empty file holds no case: the refusal comes from `init`, not from a short read.
    try expectError(error.TruncatedOpCase, sample.OpCases.init(&.{}, hc_op_id));
}

/// Test helper: `sample.OpCases` over `bytes`, refusing without reading a case, after reading
/// `read` whole ones.
fn walk_all(bytes: []const u8, read: u32) !void {
    assert(bytes.len >= 16); // long enough to hold a header at all
    var counter: u32 = 0;
    var walker = try sample.OpCases.init(bytes, hc_op_id);
    while (try walker.next() != null) : (counter += 1) {}
    try expectEqual(read, counter);
}

test "a doubled file and a header of another kind are refused at both entry points" {
    const doubled: [file_bytes * 2]u8 = hc_mix_bin.* ++ hc_mix_bin.*;
    assert(doubled.len == file_bytes * 2);
    try expectError(error.OpCaseCountTooLarge, walk_all(&doubled, sample.op_case_count_max));
    var short = try sample.OpCases.init(hc_mix_bin[0..15], hc_op_id);
    try expectError(error.TruncatedOpCase, short.next()); // the refusal is the read, not `init`
    // The id of another case kind is refused by the same compare at both entry points -- the single
    // read and the walk, which stores its `expected` and hands it to that read -- before any count
    // of the sections is measured.
    try expectError(error.UnknownOp, sample.read_op_case(hc_mix_bin, sample.op_id_mrope));
    var other = try sample.OpCases.init(hc_mix_bin, sample.op_id_mrope);
    try expectError(error.UnknownOp, other.next());
}

test "the two cases' bytes carry the checksums the run measured" {
    try expectEqual(file_checksum, sample.checksum(hc_mix_bin));
    var walk = try sample.OpCases.init(hc_mix_bin, hc_op_id);
    for (cases) |expect_case| {
        const found = try walk.next() orelse return error.TestUnexpectedResult;
        try expectEqual(expect_case.input_checksum, sample.checksum(found.input));
        try expectEqual(expect_case.aux_checksum, sample.checksum(found.aux));
        try expectEqual(expect_case.output_checksum, sample.checksum(found.output));
    }
    assert(try walk.next() == null);
}

test "the aux sections name both shapes and only case 0 has an inject" {
    const mix = shape_of(0);
    const head = shape_of(1);
    try expectEqual(streams, mix.streams);
    try expectEqual(width, mix.width);
    try expectEqual(rank, mix.rank);
    try expect(mix.inject); // the attn mix projects an inject and the combine uses it
    try expect(!head.inject); // the final mixer has no inject and nothing to add to
    // The two epsilons are the model's one epsilon, and the fifth value is the only one of the
    // five that differs: the same shape twice would make the cases indistinguishable by aux.
    try expectEqual(mix.epsilon, head.epsilon);
    assert(aux_at(0, 4) != aux_at(1, 4)); // 1.0 and 0.0, the flag the two cases differ by
}

test "the normed streams are the grouped rms norm times the recorded gamma row" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        var made: [dim]f32 = @splat(unwritten);
        const scales = scales_of(case_index);
        for (0..streams) |s| {
            const stream: u32 = @intCast(s);
            for (0..width) |column| {
                const element: u32 = @intCast(column);
                const slot = stream * width + element;
                made[slot] = derive_xn(case_index, stream, element, scales[stream]);
            }
        }
        const report = worst_ulp_difference(&made, section_of(case_index, .output)[0 .. dim * 4]);
        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
        try expectEqual(measured_ulp[case_index][0], report.worst_ulp);
        assert(made[0] != made[width]); // stream 0 and stream 1 are not the same row
        assert(made[dim - 1] != made[width - 1]); // nor is the last element of either
    }
    // The bound is the worst of the measurements above, not a slack above them: a bound moved by
    // one ulp would let a step one rounding worse pass unnoticed.
    assert(measured_ulp[1][2] == hc_ulp_max);
    assert(measured_combine_ulp < hc_ulp_max); // the mixed stream sets the bound, not the combine
}

test "the gamma row is the model's norm row and is not a row of ones" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        var not_one: u32 = 0;
        for (0..dim) |column| {
            const index: u32 = @intCast(column);
            if (input_at(case_index, gamma_at + index) != 1.0) not_one += 1;
        }
        // The converter folds each gamma to `1 + w`, so a row of ones would make the scale step a
        // no-op and the recorded norm a plain rms norm.
        try expectEqual(gamma_not_one, not_one);
        try expect(not_one > 0);
    }
    assert(input_at(0, gamma_at) != input_at(1, gamma_at)); // the two cases read different rows
}

test "the recorded silu is the silu of the down-projection's result divided by the streams" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        var made: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| made[index] = derive_silu(case_index, @intCast(index));
        const golden = section_of(case_index, .output)[silu_at * 4 ..][0 .. rank * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
        try expectEqual(measured_ulp[case_index][1], report.worst_ulp);
        // The scaled input is not the raw one: silu of `lo` itself is a different row, so the
        // division by the stream count is a step the bytes pin, not a rounding.
        var raw: [rank]f32 = @splat(unwritten);
        for (0..rank) |index| {
            const x = output_at(case_index, @intCast(lo_at + index));
            raw[index] = x / (1.0 + @exp(-x));
        }
        try expectEqual(silu_step_differing, bits_differing(&raw, golden));
    }
}

test "the mixed stream is the gated mean of the four streams in the graph's own order" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        const scales = scales_of(case_index);
        var made: [width]f32 = @splat(unwritten);
        for (0..width) |element| {
            made[element] = derive_mixed(case_index, @intCast(element), scales);
        }
        const golden = section_of(case_index, .output)[mixed_at * 4 ..][0 .. width * 4];
        const report = worst_ulp_difference(&made, golden);
        try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
        try expectEqual(measured_ulp[case_index][2], report.worst_ulp);
        // The graph sums streams 0..3 and divides once at the end; dividing each stream first is a
        // different sum, and the count of elements it moves pins that order in the bytes.
        var divided: [width]f32 = @splat(unwritten);
        for (0..width) |element| {
            divided[element] = derive_mixed_divided_first(case_index, @intCast(element), scales);
        }
        try expectEqual(divided_first_differing[case_index], bits_differing(&divided, golden));
    }
}

/// Test helper: the same mean as `derive_mixed` with the division by the stream count applied to
/// each stream instead of once to the sum. The graph does not do this; the test above pins that.
fn derive_mixed_divided_first(case_index: u32, element: u32, scales: [streams]f32) f32 {
    assert(element < width);
    var total: f32 = 0;
    for (0..streams) |s| {
        const stream: u32 = @intCast(s); // the helpers below take a u32 stream index
        const gated = derive_xn(case_index, stream, element, scales[stream]) *
            sigmoid(output_at(case_index, gate_at + stream * width + element));
        total += gated / @as(f32, @floatFromInt(streams));
    }
    assert(std.math.isFinite(total));
    return total;
}

test "the final mixer's case has no inject row and no combined streams" {
    const head = try sample.read_op_case(hc_mix_bin[mix_case_bytes..], hc_op_id);
    try expectEqual(head_output_elements, head.case.output_count);
    assert(head.case.output.len == head_output_elements * 4);
    // The mixed stream is the last thing in the section: nothing after it, so a case that recorded
    // a combine row would have a longer section than this.
    assert(mixed_at + width == head.case.output.len / 4);
    assert(inject_at == head_output_elements); // the mixed stream ends the section: no room
    // for the four inject values, let alone the combined streams that follow them in case 0.
    assert(head.case.input.len == head_input_elements * 4); // and no block or residual row either
    assert(residual_at > head_input_elements); // the residual the mix case adds is absent here
}

test "the combined streams add the scaled block output to each residual stream" {
    var made: [dim]f32 = @splat(unwritten);
    for (0..streams) |s| {
        const stream: u32 = @intCast(s); // the helpers of this file take a u32 stream index
        for (0..width) |column| {
            const element: u32 = @intCast(column);
            made[stream * width + element] = derive_combine(0, stream, element);
        }
    }
    const golden = section_of(0, .output)[combine_at * 4 ..][0 .. dim * 4];
    const report = worst_ulp_difference(&made, golden);
    try expect(report.worst_ulp <= hc_ulp_max); // inside the bound this file names
    try expectEqual(measured_combine_ulp, report.worst_ulp);
    // The weight is `2 * sigmoid(inject/4)` per stream, not `sigmoid(2*inject/4)` and not the same
    // weight for all four streams: each of those reads a different row of the output section.
    var halved: [dim]f32 = @splat(unwritten);
    for (0..streams) |s| {
        const stream: u32 = @intCast(s);
        const weight = sigmoid(
            2.0 * output_at(0, inject_at + stream) / @as(f32, @floatFromInt(streams)),
        );
        for (0..width) |column| {
            const element: u32 = @intCast(column);
            halved[stream * width + element] = input_at(0, residual_at + stream * width + element) +
                input_at(0, block_at + element) * weight;
        }
    }
    try expectEqual(combine_weight_differing, bits_differing(&halved, golden));
    // one weight per stream: the inject row is not one value four times over
    assert(output_at(0, inject_at) != output_at(0, inject_at + streams - 1));
}

test "every recorded value of both cases is finite and inside the ranges the README records" {
    var finite: u32 = 0;
    for (cases, 0..) |item, case_index| {
        for ([_]Section{ .input, .aux, .output }) |which| {
            const section = section_of(@intCast(case_index), which);
            for (0..section.len / 4) |index| {
                const value = at(section, @intCast(index));
                assert(std.math.isFinite(value)); // no NaN and no infinity anywhere in the file
                finite += 1;
                assert(finite <= item.range.last_byte - item.range.first_byte);
            }
        }
    }
    try expectEqual(@as(u32, @intCast((file_bytes - 32) / 4)), finite);
    var strict: u32 = 0;
    for (0..case_count) |case_index| {
        for (0..dim) |index| {
            const gate = sigmoid(output_at(@intCast(case_index), @intCast(gate_at + index)));
            if (gate > 0 and gate < 1) strict += 1;
        }
    }
    try expectEqual(@as(u32, 20_459), strict);
}

test "the README's hyper-connection section states the counts, the order and the cost" {
    const needles = [_][]const u8{
        "## Hyper-connections (the second framing's sixth case kind)",
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hyper_connection.low_rank",
        "blk.0.hc_attn_down.weight",
        "output_hc_down.weight",
        ops_table.total_sentence, // the byte total of the set, as the run states it
        "((gated[0*2560 + e] + gated[1*2560 + e]) + gated[2*2560 + e]) + gated[3*2560 + e]",
        "residual + block*w",
        "hc_mix_test.zig",
    };
    for (needles) |needle| {
        if (std.mem.indexOf(u8, ops_readme, needle) == null) {
            std.debug.print("missing README needle: {s}\n", .{needle});
            return error.TestUnexpectedResult;
        }
    }
    // The hyper-connection section comes after the dense-attention section, the program before it
    // in `run.sh`'s second-framing loop.
    const attn = std.mem.indexOf(
        u8,
        ops_readme,
        "## Dense attention (the second framing's fifth case kind)",
    ) orelse return error.TestUnexpectedResult;
    const hc = std.mem.indexOf(
        u8,
        ops_readme,
        "## Hyper-connections (the second framing's sixth case kind)",
    ) orelse return error.TestUnexpectedResult;
    assert(attn < hc);
    assert(std.mem.indexOf(u8, ops_readme, "unknown") == null); // every tensor name resolved
}

const file_checksum: u64 = 10_085_436_427_191_572_662;
const gamma_not_one: u32 = 10_240;

// The product ops of `src/ops/hyper.zig` against these bytes

/// Each case's worst ulp difference per op of `src/ops/hyper.zig`, as this run measures it: the
/// grouped norm, the low-rank activation, the gated mean and, for case 0, the combine. Units: ulps.
const hyper_measured_ulp = [_][4]u32{
    .{ 0, 2, 128, 8_192 }, // case 0: the attn mix and its combine
    .{ 0, 2, 4, 0 }, // case 1: the final mixer, which has no combine
};
const hyper_worst_index = [_][4]u32{
    .{ 0, 8, 861, 8_160 },
    .{ 0, 27, 1356, 0 },
};
const hyper_differing = [_][4]u32{
    .{ 0, 90, 207, 1_900 },
    .{ 0, 87, 14, 0 },
};

/// Test helper: one recorded stage against the answer the product op of the same name wrote, with
/// the three numbers of the tables above pinned against what the stage measures now. `stage` is the
/// column of those tables: 0 the grouped norm, 1 the activation, 2 the gated mean, 3 the combine.
fn check_stage(stage: u32, case_index: u32, made: []const f32, golden: []const u8) !void {
    assert(made.len > 0 and made.len * 4 == golden.len); // the stage's section, no more and no less
    const report = worst_ulp_difference(made, golden);
    try expect(report.worst_ulp <= hc_ulp_max); // the bound the README states for this file
    try expectEqual(hyper_measured_ulp[case_index][stage], report.worst_ulp);
    try expectEqual(hyper_differing[case_index][stage], bits_differing(made, golden));
    try expectEqual(hyper_worst_index[case_index][stage], report.worst_index);
}

test "the four ops of src/ops/hyper.zig reproduce every recorded stage of both cases" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        const in = section_of(case_index, .input);
        const out = section_of(case_index, .output);
        const shape = shape_of(case_index);
        const hc: u32 = shape.streams; // the op takes the count the case records
        var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
        var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
        var lo: [rank]f32 = @splat(unwritten); // the down-projection's recorded result
        var gate: [dim]f32 = @splat(unwritten); // the up-projection's recorded gate
        f32_values(in[0 .. dim * 4], streams_in[0..]);
        f32_values(in[gamma_at * 4 ..][0 .. dim * 4], gamma[0..]);
        f32_values(out[lo_at * 4 ..][0 .. rank * 4], lo[0..]);
        f32_values(out[gate_at * 4 ..][0 .. dim * 4], gate[0..]);
        var xn: [dim]f32 = @splat(unwritten); // the product's normed streams
        try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape.epsilon, hc);
        try check_stage(0, case_index, xn[0..], out[0 .. dim * 4]);
        var act: [rank]f32 = @splat(unwritten); // the product's activated low-rank row
        try ops.low_rank_activation(act[0..], lo[0..], hc);
        try check_stage(1, case_index, act[0..], out[silu_at * 4 ..][0 .. rank * 4]);
        var mixed: [width]f32 = @splat(unwritten); // the product's mixed stream
        try ops.gate_and_mean(mixed[0..], xn[0..], gate[0..], hc);
        try check_stage(2, case_index, mixed[0..], out[mixed_at * 4 ..][0 .. width * 4]);
        if (case_index == 1) {
            // The final mixer records no inject row and no combined streams, so there is no stage 3
            // to compare: `shape_of` is what says so, and the section ends at the mixed stream.
            try expect(!shape.inject); // the aux section's fifth value, read as a flag
            assert(out.len / 4 == mixed_at + width);
            continue;
        }
        var block: [width]f32 = @splat(unwritten); // the block output, one row for every stream
        var residual: [dim]f32 = @splat(unwritten); // the streams the combine adds to
        var inject: [streams]f32 = @splat(unwritten); // the inject projection's result
        f32_values(in[block_at * 4 ..][0 .. width * 4], block[0..]);
        f32_values(in[residual_at * 4 ..][0 .. dim * 4], residual[0..]);
        f32_values(out[inject_at * 4 ..][0 .. streams * 4], inject[0..]);
        var combined: [dim]f32 = @splat(unwritten); // the product's combined streams
        try ops.combine(combined[0..], residual[0..], block[0..], inject[0..], hc);
        const combine_golden = out[combine_at * 4 ..][0 .. dim * 4]; // the recorded combine
        try check_stage(3, case_index, combined[0..], combine_golden);
    }
}

/// Case 0's combined streams, as the product's `combine` writes them for an all-zero inject row,
/// against the plain add `residual + block` with that same block row repeated over the streams: 0
/// elements differ and no element is a single ulp off. `2 * sigmoid(0 / 4)` is exactly 1.0, the
/// model's own reason for the factor of 2, in `build_hc_combine` of src/models/qwen4exp.cpp.
/// Units: elements, ulps.
const hyper_plain_add_differing: u32 = 0;
const hyper_plain_add_ulp_max: u32 = 0;
/// Each case's mixed stream from four *equal* streams gated by four copies of the recorded gate's
/// first row, against that one stream gated once: 0 elements differ. The sum of four identical f32
/// values and the one scale by `1/4` come back to the gated value whole. Units: elements.
const hyper_gated_differing = [_]u32{ 0, 0 };
/// The same mixed stream against the recorded one, whose four streams are gated by four different
/// rows of the gate: every element of the section differs. That is what makes reading the gate one
/// row per stream a claim about the bytes, not a no-op. Units: elements.
const hyper_shared_gate_differing = [_]u32{ 2_560, 2_560 };

test "an all-zero inject makes the product combine a plain residual add" {
    const in = section_of(0, .input);
    var residual: [dim]f32 = @splat(unwritten); // the streams the combine adds to
    var block: [width]f32 = @splat(unwritten); // the block output, one row for every stream
    f32_values(in[residual_at * 4 ..][0 .. dim * 4], residual[0..]);
    f32_values(in[block_at * 4 ..][0 .. width * 4], block[0..]);
    var zero: [streams]f32 = @splat(0); // the inject row of a case that injects nothing
    var combined: [dim]f32 = @splat(unwritten);
    try ops.combine(combined[0..], residual[0..], block[0..], zero[0..], streams);
    var added: [dim]f32 = undefined; // the plain add, the block row repeated over the four streams
    for (0..dim) |element| added[element] = residual[element] + block[element % width];
    const added_bytes = std.mem.asBytes(&added); // the plain add, as bytes
    try expectEqual(hyper_plain_add_differing, bits_differing(&combined, added_bytes));
    const plain = worst_ulp_difference(&combined, added_bytes);
    try expectEqual(hyper_plain_add_ulp_max, plain.worst_ulp);
    assert(output_at(0, inject_at) != 0);
    assert(output_at(0, inject_at + streams - 1) != 0);
}

test "four equal recorded streams mix to that stream gated" {
    for (0..case_count) |i| {
        const case_index: u32 = @intCast(i); // the helpers of this file take a u32 case index
        const out = section_of(case_index, .output);
        var streams_in: [dim]f32 = @splat(unwritten); // the four drawn streams
        var gamma: [dim]f32 = @splat(unwritten); // the folded `1 + w` norm row
        var gate: [dim]f32 = @splat(unwritten); // the up-projection's recorded gate
        f32_values(section_of(case_index, .input)[0 .. dim * 4], streams_in[0..]);
        f32_values(section_of(case_index, .input)[gamma_at * 4 ..][0 .. dim * 4], gamma[0..]);
        f32_values(out[gate_at * 4 ..][0 .. dim * 4], gate[0..]);
        var xn: [dim]f32 = @splat(unwritten); // the product's own normed streams
        try ops.grouped_norm(xn[0..], streams_in[0..], gamma[0..], shape_of(case_index).epsilon, 4);
        // One stream, four times over, and one row of the gate four times over: the four gated
        // values the mean sums are then the same value, so the mean can only be that value gated.
        var same: [dim]f32 = undefined;
        var same_gate: [dim]f32 = undefined;
        for (0..streams) |stream| {
            for (0..width) |element| {
                same[stream * width + element] = xn[element];
                same_gate[stream * width + element] = gate[element];
            }
        }
        var mixed: [width]f32 = @splat(unwritten);
        try ops.gate_and_mean(mixed[0..], same[0..], same_gate[0..], streams);
        var gated: [width]f32 = undefined; // that one stream, gated by that one row once
        for (0..width) |element| gated[element] = xn[element] * sigmoid(gate[element]);
        const gated_bytes = std.mem.asBytes(&gated); // the same value, as the bytes to compare with
        try expectEqual(hyper_gated_differing[case_index], bits_differing(&mixed, gated_bytes));
        var recorded: [width]f32 = @splat(unwritten);
        try ops.gate_and_mean(recorded[0..], same[0..], gate[0..], streams);
        const mixed_golden = out[mixed_at * 4 ..][0 .. width * 4]; // the recorded mixed stream
        try expectEqual(
            hyper_shared_gate_differing[case_index],
            bits_differing(&recorded, mixed_golden),
        );
    }
}

test "the section copy reads its four bytes little-endian, like every section of this framing" {
    var one: [1]f32 = @splat(unwritten);
    f32_values(&.{ 0x00, 0x00, 0x40, 0x40 }, &one); // 3.0, least-significant byte first
    try expectEqual(@as(f32, 3), one[0]);
    var two: [2]f32 = @splat(unwritten);
    f32_values(&.{ 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x00, 0x80 }, &two);
    try expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(two[0])));
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(two[1])));
}
```

## Appendix C: `tests/golden/swiglu_test.zig` (whole file, 82 lines)

```zig
//! The SwiGLU golden: the one f32 case of `tests/golden/ops/swiglu.bin`, its gate and up vectors
//! handed to `src/ops/swiglu.zig`, and its output section compared with what ggml wrote there -
//! not bit for bit, because the golden's `exp` is `ggml_v_expf` and this op takes `@exp`, but
//! within a bound on the ulp difference of every single element. The framing of that case is
//! pinned in `ops_test.zig`, and the case table and the helpers this file shares with another op
//! test file are in `compare.zig`, which also embeds the bytes, so nothing here opens a file or
//! reads the model.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig");
const compare = @import("compare.zig");
const swiglu = @import("ops").swiglu; // `build.zig` points this at `src/ops.zig`

const files = compare.files;
const swiglu_cases = compare.swiglu_cases;
const f32_values = compare.f32_values;
const unwritten = compare.unwritten;
const ulp_difference = compare.ulp_difference;
const worst_ulp_difference = compare.worst_ulp_difference;
const Report = compare.Report;

// The largest difference this op is allowed against its golden case, in f32 ulps per element. The
// golden's `exp` is `ggml_v_expf` of the ggml build `tests/golden/ops/README.md` records, and this
// op takes `@exp`, so the case cannot be pinned bit for bit the way the RMSNorm case is.
const swiglu_ulp_max: u32 = 4;

test "the ulp distance counts f32 steps, and the bound sits between 4 and 5 of them" {
    // Steps away from 1.0, whose bits are 0x3f80_0000 and whose ulp is 2^-23: the distance is a
    // count of representable values, so the value four steps up is 4 away and five steps up is 5.
    const one: f32 = 1.0;
    const one_up: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const one_up_four: f32 = @bitCast(@as(u32, 0x3f80_0004));
    const one_up_five: f32 = @bitCast(@as(u32, 0x3f80_0005));
    try std.testing.expectEqual(@as(u32, 0), ulp_difference(one, one));
    try std.testing.expectEqual(@as(u32, 1), ulp_difference(one, one_up));
    try std.testing.expectEqual(@as(u32, 4), ulp_difference(one, one_up_four));
    try std.testing.expectEqual(@as(u32, 5), ulp_difference(one, one_up_five));
    try std.testing.expect(ulp_difference(one, one_up_four) <= swiglu_ulp_max);
    try std.testing.expect(!(ulp_difference(one, one_up_five) <= swiglu_ulp_max));
}

test "the SwiGLU op reproduces the output of its golden case within the pinned ulp bound" {
    // `swiglu.bin`, the third of the three files: its one case names f32, so all three of its
    // sections cost 4 bytes per element, and the gate and up vectors are each as long as the
    // output row - the shape `swiglu` asserts of its three slices.
    const file = files[2];
    var gate: [sample.case_vector_elements_max]f32 = undefined;
    var up: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        // The gate vector is operand `a` and the up vector operand `b`, the order `swiglu.c` writes
        // the two halves in, and both are `one.vector_elements` long.
        const gate_start: u64 = position + sample.case_header_bytes;
        const up_start: u64 = gate_start + one.tensor_bytes;
        const output_start: u64 = up_start + one.vector_bytes;
        f32_values(file.bytes[gate_start..][0..one.tensor_bytes], gate[0..one.vector_elements]);
        f32_values(file.bytes[up_start..][0..one.vector_bytes], up[0..one.vector_elements]);
        swiglu(
            made[0..one.vector_elements],
            gate[0..one.vector_elements],
            up[0..one.vector_elements],
        );
        const report = worst_ulp_difference(
            made[0..one.vector_elements],
            file.bytes[output_start..][0..one.output_bytes],
        );
        assert(report.worst_ulp <= swiglu_ulp_max);
        try std.testing.expectEqual(@as(u32, 3), report.worst_ulp);
        try std.testing.expectEqual(@as(u32, 12), report.differing_elements);
        try std.testing.expectEqual(@as(u32, 585), report.worst_index);
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, swiglu_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
```

## Appendix D: `tests/golden/rms_norm_test.zig` (whole file, 83 lines)

```zig
//! The RMSNorm golden: the one f32 case of `tests/golden/ops/rms_norm.bin`, its two operand
//! sections handed to `src/ops/rms_norm.zig`, and its output section compared bit for bit with
//! what ggml wrote there. The framing of that case - what its header declares and what each of
//! its sections costs - is pinned in `ops_test.zig`; the case table and the comparison helpers
//! this file calls are in `compare.zig`, so this file holds the comparison and nothing else. That
//! file embeds the bytes, so nothing here opens a file or reads the model.

const std = @import("std");
const assert = std.debug.assert;
const sample = @import("sample.zig");
const compare = @import("compare.zig");
const rms_norm = @import("ops").rms_norm; // `build.zig` points this at `src/ops.zig`

const ops_readme: []const u8 = @embedFile("ops/README.md");

const files = compare.files;
const rms_norm_cases = compare.rms_norm_cases;
const f32_values = compare.f32_values;
const count_differences = compare.count_differences;
const unwritten = compare.unwritten;

// The epsilon the RMSNorm golden was computed with: `README.md` records it as the f32 the model's
// metadata holds under `qwen4exp.attention.layer_norm_rms_epsilon`, written 9.99999997e-07, which
// is the f32 0x3586_37bd. An op case's header carries no epsilon of its own, so the op is handed
// the value `rms_norm.c` handed ggml, and the golden's output is what that value produced.
const rms_norm_epsilon: f32 = 9.99999997e-07;

/// Test helper: the epsilon the generated record states for this case, as the f32 its decimal
/// spelling parses to.
fn recorded_epsilon() !f32 {
    const open: []const u8 = "Epsilon: `";
    const heading: []const u8 = "## Model metadata and inputs";
    assert(std.mem.count(u8, ops_readme, open) == 1); // one epsilon in the whole record
    const found = std.mem.indexOf(u8, ops_readme, open); // the one line, or null
    assert(found != null); // precondition: the record states an epsilon at all
    assert(std.mem.indexOf(u8, ops_readme[0..found.?], heading) != null); // stated in that section
    const value: []const u8 = ops_readme[found.? + open.len ..];
    const close = std.mem.indexOfScalar(u8, value, '`');
    assert(close != null); // the spelled value is closed by its own backquote
    return try std.fmt.parseFloat(f32, value[0..close.?]);
}

test "the epsilon handed to the op is the one the generated record states" {
    // Bits, not values, so that a different f32 with the same shortest spelling is refused.
    const recorded: f32 = try recorded_epsilon();
    try std.testing.expectEqual(@as(u32, @bitCast(rms_norm_epsilon)), @as(u32, @bitCast(recorded)));
}

test "the RMSNorm op reproduces the output of its golden case bit for bit" {
    const file = files[0];
    var weight: [sample.case_vector_elements_max]f32 = undefined;
    var vector: [sample.case_vector_elements_max]f32 = undefined;
    var made: [sample.case_vector_elements_max]f32 = @splat(unwritten);
    var position: u64 = 0;
    var walked: u32 = 0;
    var walk = try sample.Cases.init(file.bytes, file.kind);
    while (try walk.next()) |one| {
        // The weight vector is operand `a` and the vector being normalized operand
        // `b`, the order `rms_norm.c` writes them in. All three sections are f32, so
        // each costs 4 bytes per element.
        const weight_start: u64 = position + sample.case_header_bytes;
        const vector_start: u64 = weight_start + one.tensor_bytes;
        const output_start: u64 = vector_start + one.vector_bytes;
        f32_values(file.bytes[weight_start..][0..one.tensor_bytes], weight[0..one.vector_elements]);
        f32_values(file.bytes[vector_start..][0..one.vector_bytes], vector[0..one.vector_elements]);
        rms_norm(
            made[0..one.vector_elements],
            vector[0..one.vector_elements],
            weight[0..one.vector_elements],
            rms_norm_epsilon,
        );
        try std.testing.expectEqual(@as(u32, 0), count_differences(
            made[0..one.vector_elements],
            file.bytes[output_start..][0..one.output_bytes],
        ));
        const consumed: u64 = sample.case_header_bytes + one.tensor_bytes + one.vector_bytes +
            one.output_bytes;
        position += consumed;
        walked += 1;
    }
    try std.testing.expectEqual(@as(u32, rms_norm_cases.len), walked);
    try std.testing.expectEqual(@as(u64, file.file_bytes), position);
}
```
