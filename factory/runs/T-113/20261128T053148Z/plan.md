PLAN
## T-113: Comments in `src/ops/`, part 2: fewer, and cite functions, not lines

## 1. Goal

Bring the second half of `src/ops/` and its root file to TigerStyle's comment rules: delete the 93
`path:N` line citations in these eight files and replace each ported function's citation with one
doc-comment line naming the reference **file and function**, and cut the comment-only lines across
them from 651 to at most 302. No byte of code changes.

## 2. Assumptions

- "Comment-only lines" means exactly the acceptance grep `grep -c '^[[:space:]]*//'` — a whole-line
  `//`, `///` or `//!`. Trailing comments on code lines are outside the halving count but inside the
  `path:N` sweep (the acceptance grep counts them), so they lose their line numbers too, and they are
  shortened as well because `comment_ratio` counts them.
- The halving is measured across the eight listed files together ("across the listed files fall by at
  least half"): 651 -> at most 325. The plan aims at 302 for margin and states a target per file so
  no file is left as it was.
- The task base is `3307e14` (`git rev-parse --short HEAD` of this worktree at plan time); every
  "before" command in §6 runs against `git show 3307e141dde47ef5c24c6d4781304b1d96181db1:<file>`.
- `tests/` is not in the file list: nothing under `tests/` changes, and `tests/golden/` stays byte for
  byte (the `golden-regen` gate reproduces it).
- Deleting a whole-line comment may delete the blank line that was only separating it from code,
  because the acceptance `sed | grep .` drops blank lines; a blank line between two *code* lines
  stays exactly where it is, since the `test`/function spans the analyzer measures depend on them.
- A `//!` file header counts as a doc comment and stays, shortened: what it is for and, once, the
  ported citation.

## 3. Files

All eight are modified in place; none is created or deleted. Each is given whole in an appendix, so
the implementer copies the appendix rather than editing:

| File | Purpose of the change | Appendix |
|---|---|---|
| `src/ops.zig` | area root: 20 comment-only lines -> 8, no citations exist | Appendix A |
| `src/ops/rms_norm.zig` | 8 citations -> 0; 34 -> 20 | Appendix B |
| `src/ops/swiglu.zig` | 11 -> 0; 37 -> 22 | Appendix C |
| `src/ops/ple_gate.zig` | 16 -> 0; 80 -> 34 | Appendix D |
| `src/ops/router.zig` | 22 -> 0; 93 -> 42 | Appendix E |
| `src/ops/matvec.zig` | 1 -> 0; 102 -> 46 | Appendix F |
| `src/ops/rope.zig` | 26 -> 0; 114 -> 52 | Appendix G |
| `src/ops/ple_rows.zig` | 9 -> 0; 171 -> 78 | Appendix H |

No other file may change: not `build.zig`, not anything under `tests/`, `bench/`, `docs/`,
`fitness/` or `factory/`, and not the seven `src/ops/` files already swept
(`attention.zig`, `conv1d.zig`, `delta_net.zig`, `delta_net_gates.zig`, `hyper.zig`, `l2_norm.zig`,
`norm_gated.zig`).

## 4. Design

No new types, functions, constants or limits: this is a comment sweep, and the code stays
byte-identical (§6 step 1). What the plan owns is the citation vocabulary and the invariants.

### 4.1 The citation vocabulary

Every replacement names the reference file and the function whose body the Zig code ports, in the doc
comment of that Zig function, once, in TigerStyle's form:

```zig
/// Ported from ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32.
```

Each name in the appendices was resolved by printing the last column-0 definition at or above the
line the file already cites (`python3` over the file in `/home/erik/Documents/gits/Strata`, with
`third_party/llama.cpp/` and `third_party/llama.cpp/ggml/src/` tried as prefixes), so the function
named is the one the old line number sat inside. §4.2 is that record; the fences of Appendices A-H
are the code.

### 4.2 Limits (named, unit last)

- `line_citations_max = 0` per listed file: the acceptance grep
  `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints 0. The plan also keeps the tree-wide
  count that `fitness/run.sh` calls `line_citations` at 251 - 93 = 158.
- `comment_lines_max_total = 325` comment-only lines across the eight files (the acceptance floor,
  half of 651); the plan's own target is 302, per file as in §3.
- `line_width_max = 98` columns for any line the plan writes, under the gate at 100.

### 4.3 The invariants of a comment sweep

1. `I-code`: for each of the eight files, `sed -E 's#[[:space:]]*//.*##' <after> | grep .` equals the
   same command on the task base `3307e14`. This is the acceptance clause and §6 step 2 runs it per
   file.
2. `I-doc`: every `pub` declaration keeps a doc comment that says what it is for; every file header
   keeps what the file is for; each ported function keeps exactly one `Ported from <file>, <function>.`
   sentence; no test loses an assertion.
3. `I-claim`: every number, count and order left in a comment is one the file's own code or its
   golden test holds. A comment that cannot be checked from the code within ten lines is deleted, not
   reworded.
4. `I-symbols`: no backticked name with an underscore that the project or the Strata checkout does
   not hold. `fitness/symbols.sh` on the base tree prints `bad 2`, both outside these eight files
   (`src/cli/inspect.zig:134 dual_hidden_size`, `src/model/testing.zig:248 ple_n_head`), so this task
   fixes none and must break none (§6 step 5).
5. `I-history`: no comment gains a phrase the `no-history-comments` gate greps (task ids, `mutant`,
   `this task`, `the acceptance`, `the evaluator`, `the planner`, `the reviewer`, `pub const `,
   `pub fn `, `renamed from`, `formerly`, `the old name`, `used to be`).
6. `I-tests`: the 538 `test` declarations of the tree, their names and their assertions, are
   untouched: only their comments shrink. `asserts` stays 684 and `assert_density` 2.092.

## 5. Template

The doc-comment form to copy is the one T-112 left in `src/ops/l2_norm.zig`, `l2_norm`'s header: a
`Ported from src/models/models.h, build_gdn_l2_norm, whose body is ...` clause inside the paragraph
saying what the op is for. Appendix B rewrites `src/ops/rms_norm.zig`'s header into that shape, and
Appendix A is the root file, whose re-exports keep one-line docs and no citation.

A line comment survives only when it carries a *why* the code cannot say, in one line:

```zig
    if (n_experts == 0) return error.NoExperts; // every count below divides by it
```

The test-block comment styles to keep: the `unwritten` sentinel's comment (why that pattern cannot
come from the op), one short comment at the head of a `test` naming the fixture's discriminating
pair or the mutant it pins, and nothing else.

## 6. Steps

1. Copy the tree to a scratch directory. For each of the eight files, confirm the base line,
   comment-only and citation counts before editing anything (`wc -l`,
   `grep -c '^[[:space:]]*//'`, `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`); §3's table is that
   record, measured in this session on the task base.
2. Replace each file with its appendix (whole file). No other edit. Then prove `I-code` per file:
   `git -C <tree> show 3307e141dde47ef5c24c6d4781304b1d96181db1:src/ops/rope.zig | sed -E 's#[[:space:]]*//.*##' | grep . > a.txt`,
   the same `sed`/`grep .` on the new file, and `diff a.txt b.txt` -- no output, for each of the
   eight. Any diff is a code edit: put the code back, do not adjust the expectation.
3. Run the acceptance greps per file: the citation grep prints `0` for all eight; sum the
   comment-only counts and check they are at most 302 (the acceptance floor is 325).
4. `zig fmt --check src build.zig`; `zig build test` with a fresh `ZIG_LOCAL_CACHE_DIR` so the log
   prints, and read the exit code (0) and the `N/N steps succeeded` line.
5. `fitness/symbols.sh <tree> /home/erik/Documents/gits/Strata` and check that no line names one of
   the eight files, and `fitness/citations.sh <tree> /home/erik/Documents/gits/Strata` prints nothing
   for them: a file citation left behind must still resolve.
6. `fitness/run.sh <tree> <out>` and read the table: `comment_ratio` down from the measured 0.363,
   `line_citations` down from the measured 251, `citations_bad` 0, `symbols_bad` unchanged at 2, every
   gate green.
7. Write the report: the before/after comment-only count per file (the eight pairs in §3), the
   citation grep printing 0 per file, and the empty `I-code` diff per file.

## 7. Tests

No test is added, deleted, renamed or re-asserted: the change is comment-only, and the
`tests-never-shrink` gate needs the 538 test declarations of the base tree to still be there
(`tests: 538` in both runs, §8). What the implementer runs, in order:

1. Per-file citation grep `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints `0` for all
   eight files (base: 0, 8, 11, 16, 22, 1, 26, 9 in §3's order).
2. Per-file `sed -E 's#[[:space:]]*//.*##' | grep .` diff against `3307e14` is empty for all eight:
   the negative space of a comment sweep, no code moved, no assertion lost, no test renamed.
3. Comment-only line counts at most 8, 20, 22, 34, 42, 46, 52, 78 in §3's order (base 20, 34, 37,
   80, 93, 102, 114, 171), total at most 302 against the acceptance floor of 325.
4. `fitness/symbols.sh <tree> /home/erik/Documents/gits/Strata` still prints `bad 2`, with both lines
   outside `src/ops/`: every function name the new comments backtick exists in the checkout.
5. `fitness/citations.sh <tree> /home/erik/Documents/gits/Strata` prints nothing for these files.
6. `zig build test` exit code 0 with a fresh cache dir; `zig fmt --check` clean.
7. `fitness/run.sh`: every gate passes, and the two metrics the task aims at fall (`comment_ratio`,
   `line_citations`), while `assert_density`, `asserts`, `tests`, `fn_lines_max`, `line_length_max`,
   `vacuous_asserts`, `usize_count`, `history_refs` and `symbols_bad` do not move or improve.
8. The remaining comment-only lines of the tree -- `src/model/` (T-114), the golden harness (T-115,
   T-116), `src/quant/` (T-117), `src/gguf/`, `src/cli/` and `src/main.zig` (T-118) -- are out of
   this task: a file not in §3 keeps its comments exactly as they are, and §6 step 2 forbids editing
   it.

## 8. Fitness risks

The base column is `fitness/run.sh` and the counts of §6 step 1 on the untouched task base, measured
in this session; the after column is the same commands on the scratch tree holding all eight
appendices (§8.1).

| Function (id, op, gate) | Base (measured) | After (measured in scratch) | Risk and how the plan avoids it |
|---|---|---|---|
| `build`, `== 1`, gate | 1 | 1 | Code is byte-identical (§6 step 2). |
| `tests`, `== 1`, gate | 1 | 1 | Test bodies keep every assertion. |
| `format`, `== 1`, gate | 1 | 1 | The appendices are `zig fmt --check` clean. |
| `function-length`, `<= 70`, gate | 66 | not above 66 | Deleting comment lines inside a function only shortens it. |
| `line-length`, `<= 100`, gate | 100 | 100 | Every line the plan writes is at most 98 columns (§4.2). |
| `assertion-density`, `>= 2`, gate | 2.092 (684 asserts / 314 functions) | 2.092 | No assert, no function and no test is touched. |
| `no-vacuous-asserts`, `<= 0`, gate | 0 | 0 | Assert lines are untouched. |
| `tests-never-shrink`, `no_decrease`, gate | 538 | 538 | `test` declarations are not edited. |
| `no-history-comments`, `<= 0`, gate | 0 | 0 | The rewritten comments use none of the banned phrases (§4.3 I-history). |
| `citations-never-grow`, `<= 0`, gate | 0 | 0 | Citations are removed, never added. |
| `symbols-never-grow`, `no_increase`, gate | 2 | 2 | Every function name cited was resolved in the checkout before it was written (§4.1). |
| `line-citations-never-grow`, `no_increase`, gate | 251 | 158 | The 93 citations of these eight files go; 158 stay in files of later tasks. |
| `comment-ratio`, `<= 0.38`, gate | 0.363 | see §8.1 | ~390 commented lines deleted across the eight files. |
| `no-surviving-mutants`, `<= 0`, gate | -- | vacuous | A comment-only diff plants no mutants, so the row is marked vacuous, not pass (as in T-092/T-094). |
| `real-model-inspect`, `== 1`, gate | 1 | 1 | No CLI code is touched. |
| `golden-regen`, `== 1`, gate | 1 | 1 | `tests/golden/` is not touched. |
| `size` (loc), track | 28701 | see §8.1 | the deleted comment lines. |

```fitness-prediction
{"loc": 28311, "files": 65, "functions": 406, "tests": 538, "asserts": 684, "density_functions": 314, "assert_density": 2.092, "fn_lines_max": 66, "line_length_max": 100, "comment_ratio": 0.353, "line_citations": 158, "vacuous_asserts": 0, "usize_count": 0, "parse_errors": 0, "history_refs": 0, "todo_count": 0, "unbounded_loops": 0, "swallowed_errors": 0, "recursive_fns": 0, "layer_violations": 0, "import_cycles": 0, "unreferenced_files": 0, "unregistered_files": 0, "fuzz_tests": 6, "citations_bad": 0, "symbols_bad": 2}
```

### 8.1 How those numbers were measured

```sh
fitness/run.sh "$TMPDIR/t113/work" "$TMPDIR/after"     # scratch tree holding all eight appendices
```

The base tree is the task base `3307e14` as checked out, measured in this session: `line_citations
251`, `comment_ratio 0.363`, and the base row of `fitness/run.sh` on that tree (`loc 28701`,
`files 65`, `functions 406`, `tests 538`, `asserts 684`, `density_functions 314`, `assert_density
2.0923566878980893`, `fn_lines_max 66`, `line_length_max 100`, `symbols_bad 2`, `citations_bad 0`).
Appendices A-H are what §8's after column measures.

## 9. Out of scope

- **No code change of any kind**: no rename, no reformat of a code line, no reworded `test` name, no
  deleted or added assertion, no new constant, no moved code line. The `sed | grep .` diff of §6 step
  2 is the proof.
- **No other file**: the seven swept files of `src/ops/`, everything under `tests/`, `bench/`,
  `docs/`, `fitness/` and `factory/`, and both `build.zig` files. The 158 line citations that stay in
  those files belong to T-114 through T-118.
- **No new gates, no `fitness/manifest.json` edit, no `fitness/history.jsonl` edit, no edit of
  `tests/equivalent_mutants.jsonl`.**
- **No whole-tree comment pass**: the sweep is defined by §3's eight files. Do not grep-and-fix the
  rest of `src/`.
- **No new comments to "improve" the ratio**: deleting a false comment is a fix; adding one to
  explain a deletion is not, and a comment naming this task, the plan, or a review round fails the
  `no-history-comments` gate.

## Appendix A: `src/ops.zig` (whole file, 82 lines)

```zig
//! The module root a test module outside `src/ops/` imports: Zig resolves a relative `@import`
//! inside the directory of the importing module's root file, so a test rooted in `tests/golden/`
//! cannot name `src/ops/rms_norm.zig` as a path. Only names are re-exported, never a new type or
//! table. This is also the area root of `src/ops/`: the test block at the end names every file of
//! the area, so one that no other file imports still reaches the build and its tests run.

const gguf_model = @import("gguf/model_files.zig"); // the tensor pair an op is handed
const tensor_type_module = @import("gguf/tensor_type.zig"); // row_bytes prices a row

pub const Tensor = gguf_model.Tensor;
pub const TensorType = tensor_type_module.TensorType;
pub const row_bytes = tensor_type_module.row_bytes;
pub const from_u32 = tensor_type_module.from_u32;

// Reached from here by the golden tests of the area below: `build.zig` hands this one module to
// every golden test module, under the two names `ops` and `quant` those tests import, because a
// file lives in one module and a second module rooted at `src/quant.zig` could not join one.
const dequantize_module = @import("quant/dequantize.zig");
const iq_tables_module = @import("quant/iq_tables.zig");

const rms_norm_module = @import("ops/rms_norm.zig");
const swiglu_module = @import("ops/swiglu.zig");
const matvec_module = @import("ops/matvec.zig");
const rope_module = @import("ops/rope.zig");
const router_module = @import("ops/router.zig");
const conv1d_module = @import("ops/conv1d.zig");
const delta_net_module = @import("ops/delta_net.zig");
const attention_module = @import("ops/attention.zig");
const hyper_module = @import("ops/hyper.zig");
const ple_rows_module = @import("ops/ple_rows.zig");
const l2_norm_module = @import("ops/l2_norm.zig");
const norm_gated_module = @import("ops/norm_gated.zig");
const delta_net_gates_module = @import("ops/delta_net_gates.zig");
const ple_gate_module = @import("ops/ple_gate.zig");

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

pub const matvec = matvec_module.matvec;
pub const mrope = rope_module.mrope;
pub const MropeParameters = rope_module.Parameters;
pub const route = router_module.route;
pub const conv1d = conv1d_module.conv1d;
pub const recurrent_step = delta_net_module.recurrent_step;
pub const attention = attention_module.attention; // one query token, gated
// The hyper-connection stages, around the projections of a block.
pub const grouped_norm = hyper_module.grouped_norm; // one RMSNorm per stream
pub const low_rank_activation = hyper_module.low_rank_activation; // silu of lo over hc
pub const gate_and_mean = hyper_module.gate_and_mean; // gated mean of the streams
pub const combine = hyper_module.combine; // a block's output back into every stream
pub const ple_token_rows = ple_rows_module.token_rows; // one token's n-gram rows
pub const PleParameters = ple_rows_module.Parameters; // the counts and arrays it hashes with
// The norms and gates that sit between the ops above.
pub const l2_norm = l2_norm_module.l2_norm; // q and k at unit Euclidean length
pub const norm_gated = norm_gated_module.norm_gated; // norm, weight, and a sigmoid gate
pub const beta_gate = delta_net_gates_module.beta_gate; // the step's write strength
pub const decay_gate = delta_net_gates_module.decay_gate; // the step's decay gate
pub const ple_gate = ple_gate_module.ple_gate; // the PLE product's sqrt-magnitude gate

pub const dequantize = dequantize_module.dequantize;
pub const kmask_iq2xs = iq_tables_module.kmask_iq2xs;
pub const ksigns_iq2xs = iq_tables_module.ksigns_iq2xs;
pub const iq3xxs_grid = iq_tables_module.iq3xxs_grid;
pub const iq3s_grid = iq_tables_module.iq3s_grid;
pub const iq2s_grid = iq_tables_module.iq2s_grid;
pub const first_difference = iq_tables_module.first_difference;
test {
    _ = @import("ops/rms_norm.zig");
    _ = @import("ops/swiglu.zig");
    _ = @import("ops/matvec.zig");
    _ = @import("ops/rope.zig");
    _ = @import("ops/router.zig");
    _ = @import("ops/conv1d.zig");
    _ = @import("ops/delta_net.zig");
    _ = @import("ops/attention.zig");
    _ = @import("ops/hyper.zig");
    _ = @import("ops/ple_rows.zig");
    _ = @import("ops/l2_norm.zig");
    _ = @import("ops/norm_gated.zig");
    _ = @import("ops/delta_net_gates.zig");
    _ = @import("ops/ple_gate.zig");
}
```

## Appendix B: `src/ops/rms_norm.zig` (whole file, 70 lines)

```zig
//! RMSNorm: one input vector rescaled to unit root-mean-square and then multiplied element by
//! element by a weight vector, the first reference op of the forward pass. The arithmetic is
//! ggml's value for value, so the op agrees with `tests/golden/ops/rms_norm.bin` bit for bit
//! rather than within a tolerance. The epsilon arrives as an argument: this area sits below
//! `model`, so the metadata field holding the model's epsilon is its caller's to read.

const std = @import("std");
const assert = std.debug.assert;

/// `x` normalized to unit root-mean-square and scaled element by element by `weight`, written to
/// `out`: one row of the norm a transformer block applies to its activations. Ported from
/// ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32, followed by ggml_vec_mul_f32 of
/// ggml-cpu/vec.h for the weight: the sum of squares accumulates in `ggml_float`, each square
/// f32 alone before it is added, the mean is that sum over the element count narrowed to f32
/// once, and the scale is `1.0f/sqrtf(mean + eps)`. Element `i` of the result is
/// `(x[i] * scale) * weight[i]`; swapping the two multiplies moves 919 of the 2 560 values of
/// the golden case.
pub fn rms_norm(out: []f32, x: []const f32, weight: []const f32, epsilon: f32) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(weight.len == x.len); // and every input element has a weight of its own
    assert(x.len > 0); // an empty row has no mean: its 0.0 sum over a count of 0.0 is NaN
    assert(epsilon > 0.0); // with a zero epsilon the scale of an all-zero row is 1/0 = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales a whole row down to zero

    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value);
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len)));
    const scale: f32 = 1.0 / @sqrt(mean + epsilon);
    assert(scale > 0.0); // ggml's own postcondition: a zero scale means an infinity came in

    for (x, weight, 0..) |value, weight_value, index| {
        out[index] = (value * scale) * weight_value;
    }
}

/// What no call of `rms_norm` writes for the fixtures below: every one of their inputs is finite
/// and the op only multiplies, adds and divides, so a float whose bits are all ones, a quiet NaN,
/// marks an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

test "a row of zeros normalizes to zeros and never to NaN" {
    const zeros = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const weights = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var out: [4]f32 = @splat(unwritten);
    rms_norm(&out, &zeros, &weights, 1.0e-6);
    // Take the epsilon out of the scale and it becomes 1/sqrt(0) = inf, (0 * inf) is NaN, and
    // every assertion below fails.
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
    }
}

test "one element: its own magnitude is the divisor" {
    var out: [1]f32 = @splat(unwritten);
    rms_norm(&out, &[_]f32{2.0}, &[_]f32{3.0}, 1.0e-6);
    try std.testing.expectEqual(@as(u32, 0x403f_fffe), @as(u32, @bitCast(out[0]))); // 2.9999995
}

test "a sum of squares past what f32 holds exactly keeps its mean" {
    const elements = 2_560; // the golden row's width, `hidden_size` of gen/ops.c
    const x: [elements]f32 = @splat(1000.0);
    const weight: [elements]f32 = @splat(1.0);
    var out: [elements]f32 = @splat(unwritten);
    rms_norm(&out, &x, &weight, 1.0e-6);
    // An f32 accumulator ends this row at 2 559 905 000, a mean of 999 962.9, and every element
    // at 1.0000186, bits 0x3f80_009c.
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(value)));
    }
}
```

## Appendix C: `src/ops/swiglu.zig` (whole file, 73 lines)

```zig
//! SwiGLU: `silu(gate) * up` one element at a time, the gated linear unit a feed-forward
//! block applies to its activations. Which activations are the gate half and which the up
//! half is `src/model/`'s decision, as much as the epsilon `src/ops/rms_norm.zig` is handed.
//!
//! Ported from ggml-cpu/vec.cpp, ggml_vec_swiglu_f32 through ggml_silu_f32 of ggml-cpu/vec.h,
//! the two functions ggml_compute_forward_swiglu_f32 of ggml-cpu/ops.cpp runs on the case of
//! `tests/golden/ops/swiglu.bin`: its scalar tail writes `y[i] = ggml_silu_f32(x[i]) * g[i]`
//! with `ggml_silu_f32(x)` the expression `x/(1.0f + expf(-x))`, so one element is the silu
//! of the gate multiplied by the up value after. That is the order this file keeps.
//!
//! `@exp` here is Zig's, not the polynomial `ggml_v_expf` that computed the golden, so that
//! golden is compared within a bound on the ulp difference per element, not bit for bit.

const std = @import("std");
const assert = std.debug.assert;

/// `silu(gate) * up` element by element into `out`: one row of the gated linear unit. Every
/// element of `out` is written, and `gate` and `up` are read over exactly that many elements.
///
/// A large negative gate takes `exp(-gate)` to `inf`, so `gate / inf` is a signed zero and
/// `silu` tends to `-0` from below; a large positive gate takes `exp(-gate)` to `0` and
/// `silu` to the gate itself. Neither end needs a guard, and finite operands give no NaN and
/// no infinity.
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    assert(out.len == gate.len); // one output value per gate, no more and no fewer
    assert(up.len == gate.len); // and every gate has an up value to be gated by

    for (gate, up, 0..) |gate_value, up_value, index| {
        out[index] = (gate_value / (1.0 + @exp(-gate_value))) * up_value;
    }
}

// `unwritten` is the quiet-NaN pattern 0xffff_ffff, which no f32 multiplication yields and no
// finite operand pair reaches, so a result element the op leaves alone shows up in the
// comparisons below instead of agreeing with an expected zero by luck.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

test "a large positive gate makes silu the identity, so the up value is scaled by the gate" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 1000.0, 88.0, 20.0 }, &[_]f32{ 2.0, 1.0, 0.5 });
    try std.testing.expectEqual(@as(u32, 0x44fa_0000), @as(u32, @bitCast(out[0]))); // 2000.0
    try std.testing.expectEqual(@as(u32, 0x42b0_0000), @as(u32, @bitCast(out[1]))); // 88.0
    try std.testing.expectEqual(@as(u32, 0x4120_0000), @as(u32, @bitCast(out[2]))); // 10.0
}

test "a large negative gate gives a signed zero, and a moderate one a tiny negative" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ -1000.0, -1000.0, -88.0 }, &[_]f32{ 5.0, -5.0, 1.0 });
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[0]))); // -0.0
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // +0.0
    try std.testing.expectEqual(@as(u32, 0x8335_4ddc), @as(u32, @bitCast(out[2]))); // -5.33e-37
}

test "gate 0 takes the denominator to 2 and the result to a signed zero" {
    var out: [3]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 0.0, -0.0, 0.0 }, &[_]f32{ 3.0, 3.0, -3.0 });
    try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0]))); // 0/2 * 3
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[1]))); // -0/2 * 3
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[2]))); // 0/2 * -3
}

test "a gate of 1 and a gate of -1 are the two halves of silu, to the last bit" {
    var out: [2]f32 = @splat(unwritten);
    swiglu(&out, &[_]f32{ 1.0, -1.0 }, &[_]f32{ 1.0, 1.0 });
    try std.testing.expectEqual(@as(u32, 0x3f3b_26a8), @as(u32, @bitCast(out[0]))); // 0.7310586
    try std.testing.expectEqual(@as(u32, 0xbe89_b2b1), @as(u32, @bitCast(out[1]))); // -0.26894143
}

test "an empty row is legal, and the op writes nothing around it" {
    var out: [1]f32 = @splat(unwritten);
    swiglu(out[0..0], &.{}, &.{});
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(out[0])));
}
```

## Appendix D: `src/ops/ple_gate.zig` (whole file, 121 lines)

```zig
//! The gate of the PLE product: the tensor build_ple of src/models/qwen4exp.cpp multiplies
//! into its value after the key-query score -- the score's sign times the square root of its
//! magnitude, through a sigmoid, so a position whose product is strongly positive keeps its
//! memory and one strongly negative loses it, and neither end can overflow. The arithmetic is
//! the graph's operation for operation: fabsf, a clamp to `ple_magnitude_min` and +inf,
//! sqrtf, a three-way sign, one multiply and `1.f/(1.f + expf(-x))`, with Zig's `@exp`
//! standing in for `expf` as in `src/ops/hyper.zig`. `tests/golden/ops/` records no PLE gate,
//! so nothing here is bit-exact with a golden.

const std = @import("std");
const assert = std.debug.assert;

/// The floor of the magnitude clamp, the `1e-6f` of the `ggml_clamp(ggml_abs(s), 1e-6f,
/// INFINITY)` the graph builds: a score of smaller magnitude is raised to it, so the square
/// root never falls below `sqrt(1e-6) = 1e-3`. A score of exactly zero still gates at one
/// half, because its sign is `0`. Units: none.
pub const ple_magnitude_min: f32 = 1.0e-6;

/// The ceiling of the same clamp, the `INFINITY` of that call: it keeps the clamp's `MIN`
/// from changing any finite magnitude and holds an infinite score's magnitude infinite, so
/// its gate saturates instead of turning into a NaN. Units: none.
const ple_magnitude_max: f32 = std.math.inf(f32);

/// The PLE gate, written to `out`, one value per element of `s`. Ported from
/// src/models/qwen4exp.cpp, build_ple: `s` is its `ggml_sum_rows` of the key-query product,
/// and the two nodes on top of it are `s_mag = ggml_sqrt(ggml_clamp(ggml_abs(s), 1e-6f,
/// INFINITY))` and `gate = ggml_sigmoid(ggml_mul(ggml_sgn(s), s_mag))`. One element per
/// score, in the order that tensor holds them: the sum over `n_embd` leaves one score per
/// hyper-connection stream and token, and the scaling by `1/sqrt(n_embd)` belongs to the node
/// before this one, as it does in the graph. The gate of a score of zero is exactly `0.5`,
/// because `ggml_sgn` of zero is `0`.
pub fn ple_gate(out: []f32, s: []const f32) void {
    assert(out.len == s.len); // one gate value per score, no more and no fewer
    assert(s.len > 0); // an empty score tensor gates nothing into the graph's value
    for (s, 0..) |score, index| {
        const clamped: f32 = @max(@min(@abs(score), ple_magnitude_max), ple_magnitude_min);
        const magnitude: f32 = @sqrt(clamped); // the floor keeps this at 1e-3 or larger
        out[index] = sigmoid(sign(score) * magnitude); // the score's sign, not the magnitude's
    }
}

/// `sign(x)`: the three-way `(x > 0.f) ? 1.f : ((x < 0.f) ? -1.f : 0.f)` that `op_sgn` of
/// ggml-cpu/unary-ops.cpp computes for `ggml_sgn`, spelled the same element by element by
/// `ggml_vec_sgn_f32` of ggml-cpu/vec.h. Three values, and zero is one of them.
fn sign(x: f32) f32 {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0; // a NaN takes this branch, as it does in the reference's three comparisons
}

/// `sigmoid(x)`: the `1.f/(1.f + expf(-x))` that `op_sigmoid` of ggml-cpu/unary-ops.cpp
/// computes for `ggml_sigmoid`, spelled the same by `ggml_vec_sigmoid_f32` of ggml-cpu/vec.h.
/// A score of either sign too large saturates to `+0` or `1.0` and never to a NaN.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gate of the fixtures below writes: their inputs are finite and the op takes an
/// absolute value, a clamp, a root, a sign and a sigmoid, so a quiet NaN marks an unwritten
/// slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const expectEqual = std.testing.expectEqual;

test "a score of 4 gates at the sigmoid of 2" {
    // With no square root the two scores would answer sigmoid(4) = 0x3F7B_6541 and sigmoid(9)
    // = 0x3F7F_F7EA, both past the 1.0 a saturating gate stops at.
    const s: [2]f32 = .{ 4, 9 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F61_7BEA), @as(u32, @bitCast(out[0]))); // sigmoid(2)
    try expectEqual(@as(u32, 0x3F73_DBE6), @as(u32, @bitCast(out[1]))); // sigmoid(3)
}

test "a score of -4 gates at the sigmoid of -2" {
    // The sign comes from the score, never from the clamped magnitude, which is never
    // negative: a gate with no sign would give these two elements the same bits.
    const s: [2]f32 = .{ -4, 4 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3DF4_20A9), @as(u32, @bitCast(out[0]))); // sigmoid(-2)
    try expectEqual(@as(u32, 0x3F61_7BEA), @as(u32, @bitCast(out[1]))); // sigmoid(2)
}

test "a score of zero and of negative zero gate at one half" {
    // A first comparison of `x >= 0.0` in place of `x > 0.0` would gate zero at sigmoid(1e-3)
    // = 0x3F00_1062, and `x <= 0.0` in place of `x < 0.0` at 0x3EFF_DF3C.
    const s: [2]f32 = .{ 0.0, -0.0 };
    var out: [2]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[0]))); // +0.0 as a score
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[1]))); // -0.0 as a score
}

test "a magnitude below the clamp floor is raised to it" {
    // Unclamped, the 1e-8 pair would gate at sigmoid(sqrt(1e-8)) = 0x3F00_01A4, a different
    // pattern from their 1e-6 partners at the floor's 0x3F00_1062.
    const s: [4]f32 = .{ 1.0e-8, -1.0e-8, 1.0e-6, -1.0e-6 };
    var out: [4]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F00_1062), @as(u32, @bitCast(out[0]))); // 1e-8 raised to 1e-6
    try expectEqual(@as(u32, 0x3EFF_DF3C), @as(u32, @bitCast(out[1]))); // its negative
    try expectEqual(@as(u32, 0x3F00_1062), @as(u32, @bitCast(out[2]))); // 1e-6, the floor itself
    try expectEqual(@as(u32, 0x3EFF_DF3C), @as(u32, @bitCast(out[3]))); // its negative
}

test "a huge score saturates the gate at both ends" {
    // A clamp taking its MIN against the floor for that ceiling would leave every element at
    // the floor's gate, 0x3F00_1062 or 0x3EFF_DF3C, instead of 1.0 and +0.
    const s: [4]f32 = .{ 1.0e30, -1.0e30, std.math.inf(f32), -std.math.inf(f32) };
    var out: [4]f32 = @splat(unwritten);
    ple_gate(&out, &s);
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0]))); // 1e30, open
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // -1e30, closed
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[2]))); // +inf, open
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[3]))); // -inf, closed
}
```


## Appendix E: `src/ops/router.zig` (whole file, 283 lines)

```zig
//! The MoE router of one token: the gating build_moe_ffn of src/llama-graph.cpp, the branch
//! qwen4exp.cpp's build_layer_ffn selects. The 512 expert logits of one token come in as they
//! come out of `ggml_mul_mat` of `blk.0.ffn_gate_inp.weight`; the `k` experts of the largest
//! softmax probability go out as ids, with their weights divided by their own sum.
//!
//! The order is that function's, and every rounding step of it is kept, because
//! `tests/golden/ops/router.bin` was written by ggml doing exactly this: softmax over all the
//! logits, the probabilities sorted descending by `ggml_argsort_top_k`, the kept ones read
//! out, their sum clamped to `sum_minimum`, each weight divided by it. There is no scale step
//! and no group path: the model's `ffn_gate_inp.weight` has no `scale` tensor and its
//! `expert_groups` is 1 (`tests/golden/ops/README.md`). The softmax's group-of-four sums and
//! the sum of the kept weights accumulate in `f64`, as the kernel does; `@exp` is not the
//! `ggml_v_expf` polynomial the SIMD branches take, so the golden test pins how far apart the
//! two answers sit.

const std = @import("std");
const assert = std.debug.assert;

/// The smallest the sum of the kept weights may be before the division: the `min` of the
/// `ggml_clamp` that build_moe_ffn puts on the row sum, the value `router_sum_minimum` of
/// `tests/golden/gen/ops.c` writes into the golden's generator. It is exactly 2^-14, so the
/// clamp only binds when a kept weight falls under one part in 16 384. Units: probability.
pub const sum_minimum: f32 = 0.00006103515625;

/// The MoE gating of one token, with no allocation: `logits` is one logit per expert in
/// expert order, and `ids` and `weights` receive the `ids.len` experts the descending argsort
/// puts first and their normalized weights, in that same order.
///
/// `scratch` is the op's workspace, one probability per logit, and it comes back spent: the
/// probability of a kept expert is replaced by `-inf` once that expert has been picked, so
/// the same expert cannot be picked twice. The tie-break of equal probabilities is `top_k`'s.
pub fn route(ids: []u32, weights: []f32, logits: []const f32, scratch: []f32) void {
    assert(ids.len == weights.len); // one weight per id
    assert(scratch.len == logits.len); // one probability per expert
    assert(ids.len <= logits.len); // an expert is kept at most once
    assert(logits.len > 0); // there is an expert to keep
    soft_max(logits, scratch);
    top_k(ids, weights, scratch);
    normalize(weights);
}

/// The probabilities of `logits` into `scratch`, in the order of
/// `ggml_compute_forward_soft_max_f32` of ggml-cpu/ops.cpp with no mask, no sink and a scale
/// of 1: the largest logit, then `exp(logit - top)` for each expert, then every probability
/// scaled by the reciprocal of their total. The total is a `ggml_float` (`double`) that each
/// group of four exponentials reaches as an `f32` sum, as `ggml_vec_soft_max_f32`'s SSE2
/// branch adds them, and the tail of fewer than four reaches it one at a time.
fn soft_max(logits: []const f32, scratch: []f32) void {
    assert(scratch.len == logits.len);
    var top: f32 = -std.math.inf(f32);
    for (logits) |value| top = @max(top, value);
    var total: f64 = 0.0;
    const count: u64 = @intCast(logits.len); // the length both slices are asserted to share
    var index: u64 = 0;
    while (index + 3 < count) : (index += 4) {
        const first = @exp(logits[index] - top);
        const second = @exp(logits[index + 1] - top);
        const third = @exp(logits[index + 2] - top);
        const fourth = @exp(logits[index + 3] - top);
        scratch[index] = first;
        scratch[index + 1] = second;
        scratch[index + 2] = third;
        scratch[index + 3] = fourth;
        total += @floatCast((first + second) + (third + fourth));
    }
    while (index < count) : (index += 1) {
        const value = @exp(logits[index] - top);
        scratch[index] = value;
        total += @as(f64, value);
    }
    assert(total >= 1.0); // the expert that holds `top` contributes exp(0) = 1
    const scale: f32 = @floatCast(1.0 / total); // the f64 reciprocal, narrowed once to f32
    for (scratch) |*probability| {
        const scaled = probability.* * scale;
        probability.* = scaled;
        assert(scaled >= 0.0 and scaled <= 1.0); // Postcondition: a probability, not a raw exp.
    }
}

/// The `ids.len` experts of the largest probability, in the order `ggml_argsort_top_k` puts
/// them: descending, and -- because `cmp_argsort`'s `data[a] > data[b]` says nothing about
/// two equal values, and the golden's crafted case keeps the lower index of its tied pair --
/// the lower index first. `probabilities` is `scratch` after `soft_max`; the slot a pick
/// takes is spent by writing `-inf` into it, a value no probability holds.
fn top_k(ids: []u32, weights: []f32, probabilities: []f32) void {
    assert(ids.len == weights.len);
    for (ids, 0..) |*expert, slot| {
        var best: u64 = 0;
        var value: f32 = -std.math.inf(f32); // a spent slot is not above this, so it is skipped
        for (probabilities, 0..) |probability, index| {
            if (probability > value) { // strict, so the earliest of equal values wins
                value = probability;
                best = index;
            }
        }
        assert(value >= 0.0); // the probabilities of a live expert are never below this
        expert.* = @intCast(best);
        weights[slot] = value;
        probabilities[best] = -std.math.inf(f32);
        for (ids[0..slot], 0..) |kept, before| { // the ids the gating wrote name distinct experts
            assert(kept != expert.*);
            assert(weights[before] >= weights[slot]); // the descending order of the argsort
        }
    }
}

/// `norm_w` of build_moe_ffn of src/llama-graph.cpp: the sum of the kept weights, clamped to
/// `sum_minimum`, and each weight divided by the result. The sum accumulates in `f64` and
/// narrows once, as `ggml_vec_sum_f32` of ggml-cpu/vec.h does; the clamp's maximum is +inf,
/// so only its minimum can move the value.
fn normalize(weights: []f32) void {
    var total: f64 = 0.0;
    for (weights) |weight| total += @as(f64, weight);
    const divisor: f32 = @max(@as(f32, @floatCast(total)), sum_minimum);
    assert(divisor > 0.0); // so the division below has no zero divisor
    for (weights) |*weight| {
        const normalized = weight.* / divisor;
        weight.* = normalized;
        assert(normalized <= 1.0); // Postcondition: the weights divide out their own sum.
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF)); // a value no probability can hold
const experts: u32 = 512;

test "softmax of one logit is 1 and of equal logits is one over their count" {
    var one: [1]f32 = undefined;
    var one_id: [1]u32 = undefined;
    var one_weight: [1]f32 = undefined;
    const one_logit: [1]f32 = .{-3.5};
    route(one_id[0..1], one_weight[0..1], one_logit[0..1], one[0..1]);
    try std.testing.expectEqual(@as(u32, 0), one_id[0]);
    try std.testing.expectEqual(@as(f32, 1.0), one_weight[0]);
    // The one expert is kept, so its probability is the only one the gating spent.
    try std.testing.expect(std.math.isNegativeInf(one[0]));

    var equal: [8]f32 = @splat(2.0);
    var equal_scratch: [8]f32 = undefined;
    var ids: [4]u32 = undefined;
    var weights: [4]f32 = undefined;
    route(ids[0..4], weights[0..4], equal[0..8], equal_scratch[0..8]);
    for (ids, 0..) |id, index| try std.testing.expectEqual(@as(u32, @intCast(index)), id);
    try std.testing.expectEqual(@as(f32, 0.25), weights[0]);
    try std.testing.expectEqual(@as(f32, 0.25), weights[3]);

    // Seven equal logits: the four-at-a-time loop takes slots 0 to 3 and the remainder loop the
    // three behind them, so the shortest input that reaches both leaves seven of them.
    const seven: [7]f32 = @splat(1.0);
    var seven_scratch: [7]f32 = undefined;
    soft_max(seven[0..], seven_scratch[0..]);
    for (seven_scratch) |probability| {
        try std.testing.expectEqual(@as(f32, 0.14285715), probability); // one seventh of the total
    }
}

test "a group of four exponentials reaches the denominator as an f32 sum" {
    // The shortest input whose probabilities the two shapes of the denominator can differ
    // for: four logits, one pass of the group loop, so its f32 partial sum is what reaches
    // f64.
    const four: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 };
    var probabilities: [4]f32 = undefined;
    soft_max(four[0..], probabilities[0..]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[0]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[1]);
    try std.testing.expectEqual(@as(f32, 0.17487772), probabilities[2]);
    try std.testing.expectEqual(@as(f32, 0.47536692), probabilities[3]);
}

test "one dominant logit keeps its expert alone" {
    var logits: [experts]f32 = @splat(-1000.0);
    logits[7] = 1000.0;
    var scratch: [experts]f32 = undefined;
    var ids: [3]u32 = undefined;
    var weights: [3]f32 = undefined;
    route(ids[0..3], weights[0..3], logits[0..], scratch[0..]);
    try std.testing.expectEqual(@as(u32, 7), ids[0]);
    try std.testing.expectEqual(@as(f32, 1.0), weights[0]);
    // The two experts behind it are a tie at -1000, kept in index order, at weight 0.
    try std.testing.expectEqual(@as(u32, 0), ids[1]);
    try std.testing.expectEqual(@as(u32, 1), ids[2]);
    try std.testing.expectEqual(@as(f32, 0.0), weights[1]);
}

test "the workspace of a kept expert is spent, and of a dropped one is not" {
    var logits: [experts]f32 = undefined;
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        logits[index] = 10.0 - 0.01 * (511.0 - expert);
    }
    var scratch: [experts]f32 = undefined;
    var ids: [10]u32 = undefined;
    var weights: [10]f32 = undefined;
    route(ids[0..10], weights[0..10], logits[0..], scratch[0..]);
    for (ids) |id| try std.testing.expect(std.math.isNegativeInf(scratch[id]));
    // The experts the gating dropped keep their probability, and none of them is spent.
    for (scratch, 0..) |probability, index| {
        var kept: bool = false;
        for (ids) |id| kept = kept or id == @as(u32, @intCast(index));
        // A kept slot is spent and a dropped slot keeps its probability: exactly one of them.
        try std.testing.expectEqual(kept, std.math.isNegativeInf(probability));
        try std.testing.expectEqual(!kept, probability > 0.0);
    }
}

test "k equal to the expert count keeps every expert, in probability order" {
    var logits: [experts]f32 = undefined;
    // A ladder of 0.01 per expert: no probability underflows, so every expert keeps its own rank.
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        logits[index] = 10.0 - 0.01 * (511.0 - expert);
    }
    var scratch: [experts]f32 = undefined;
    var ids: [experts]u32 = undefined;
    var weights: [experts]f32 = undefined;
    route(ids[0..], weights[0..], logits[0..], scratch[0..]);
    for (0..experts) |slot| {
        const want: u32 = @intCast(experts - 1 - slot); // the largest logit first
        try std.testing.expectEqual(want, ids[slot]);
    }
    try std.testing.expectEqual(@as(u32, 511), ids[0]); // the ladder tops out at expert 511
    // Every expert is kept, so the weights sum to 1 however the probabilities fall out.
    var total: f64 = 0.0;
    for (weights) |weight| total += @as(f64, weight);
    const back: f32 = @floatCast(total);
    try std.testing.expect(@abs(back - 1.0) < 0.0001);
}

test "a tie at the top-k boundary keeps the lower index" {
    // The crafted ladder of the golden: nine steps down from 10, one rung shared by experts 9 and
    // 10 at 7.75, then a tail below it. The pair's probabilities are bit-equal.
    var logits: [experts]f32 = undefined;
    for (0..experts) |index| {
        const expert: f32 = @floatFromInt(@as(u32, @intCast(index)));
        const ladder: f32 = 10.0 - 0.25 * expert; // experts 0 to 8 step down by a quarter
        const tied: f32 = 7.75; // experts 9 and 10 hold one logit
        const tail: f32 = 7.5 - 0.01 * (expert - 10.0); // the experts below step by a hundredth
        logits[index] = if (index < 9) ladder else if (index < 11) tied else tail;
    }
    var scratch: [experts]f32 = undefined;
    var ids: [10]u32 = undefined;
    var weights: [10]f32 = undefined;
    route(ids[0..10], weights[0..10], logits[0..], scratch[0..]);
    for (0..9) |slot| try std.testing.expectEqual(@as(u32, @intCast(slot)), ids[slot]);
    try std.testing.expectEqual(@as(u32, 9), ids[9]); // the kept half of the pair
    // The dropped half of the tie is expert 10: no kept id names it.
    for (ids) |id| try std.testing.expect(id != 10);
}

test "the sum below the clamp minimum is raised to it" {
    // 17 000 equal logits put every probability at 1/17 000, under `sum_minimum`, so keeping one
    // expert divides by the minimum and not by that probability: the weight comes out below 1.
    var logits: [17_000]f32 = @splat(0.0);
    var scratch: [17_000]f32 = undefined;
    var ids: [1]u32 = undefined;
    var weights: [1]f32 = undefined;
    route(ids[0..1], weights[0..1], logits[0..], scratch[0..]);
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expect(weights[0] < 1.0);
    try std.testing.expect(weights[0] > 0.9);
    // The same shape one expert short of the clamp: 16 000 equal logits, so 1/16 000 is above the
    // minimum and the weight is 1.
    var under: [16_000]f32 = @splat(0.0);
    var under_scratch: [16_000]f32 = undefined;
    route(ids[0..1], weights[0..1], under[0..], under_scratch[0..]);
    try std.testing.expectEqual(@as(f32, 1.0), weights[0]);
}

test "an empty k writes nothing" {
    var logits: [4]f32 = .{ 1.0, 4.0, 2.0, 3.0 };
    var scratch: [4]f32 = undefined;
    var ids: [0]u32 = .{};
    var weights: [1]f32 = .{unwritten};
    route(ids[0..], weights[0..0], logits[0..], scratch[0..]);
    const left: u32 = @bitCast(weights[0]);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), left); // the slot it was not given stays
    // The probabilities are still the softmax of the four logits.
    try std.testing.expect(scratch[1] > scratch[3]); // 4.0 outranks 3.0
    try std.testing.expect(scratch[3] > scratch[2]); // and 3.0 outranks 2.0
}
```

## Appendix F: `src/ops/rope.zig` (whole file, 360 lines)

```zig
//! mRoPE: the rotation one attention layer gives the query and the key of one token, the port
//! of `ggml_rope_multi` in `GGML_ROPE_TYPE_IMROPE` mode. Only the first `n_rot` dimensions of
//! a head turn, and which of a token's four position ids a dimension turns by is decided by
//! the interleaved sections of `ggml_mrope_cache_init`; the dimensions past `n_rot` come back
//! exactly as they went in. The arithmetic is ggml's value for value -- a pair's `theta` is
//! its running product, and the pair is combined in ggml's order -- so the two cases of
//! `tests/golden/ops/mrope.bin` are reproduced and not approximated. The nine parameters
//! arrive as an argument because this area sits below `model`.

const std = @import("std");
const assert = std.debug.assert;

/// The nine parameters of one rope call: those `ggml_rope_multi` is given and
/// `tests/golden/ops/README.md` records under "mRoPE". `sections` are the
/// `qwen4exp.rope.dimension_sections` of the model's call, `11, 11, 10, 0`; they count
/// *pairs*, so they add up to `n_rot / 2`.
pub const Parameters = struct {
    n_rot: u32, // dimensions of a head that turn: `qwen4exp.rope.dimension_count`
    sections: [4]u32, // pairs each of the four position ids claims
    freq_base: f32, // `qwen4exp.rope.freq_base`
    freq_scale: f32, // ggml's `freq_scale`, 1 for this model
    ext_factor: f32, // the YaRN extrapolation strength; only its 0 is implemented
    attn_factor: f32, // YaRN's scale on cos and sin, the `mscale` of `rope_yarn`
    beta_fast: f32, // YaRN's ramp bounds: read only by an extrapolated call
    beta_slow: f32,
    n_ctx_orig: u32, // the trained context: read only by an extrapolated call
};

/// The interleaved rotation of one token. Ported from ggml-cpu/ops.cpp, `ggml_rope_multi`.
/// `x` holds `x.len / head_elements` heads of `head_elements` dimensions each -- the query
/// heads of one attention layer, or its key, one token at a time, because ggml rebuilds its
/// `theta` cache per token -- and the result goes to `out`, one value per element of `x`,
/// every one written. `positions` are that token's four mRoPE position ids, one per section.
///
/// Pair `d` of a head is the dimension pair `(d, d + n_rot / 2)`; the position id it turns by
/// is the one the IMROPE interleave of `ggml_mrope_cache_init` gives the place it holds in a
/// cycle `sections` summed pairs long -- for this model exactly `n_rot / 2`, so the extra
/// vision id `positions[3]` turns none of them. A dimension at or past `n_rot` is copied.
///
/// `out` and `x` are different buffers, so the rotation can read a dimension of a pair after
/// the other one was written. The rotated span starts at dimension 0 of a head: the `n_offs`
/// ggml would add is 0 here.
pub fn mrope(
    out: []f32,
    x: []const f32,
    head_elements: u32,
    positions: [4]i32,
    params: Parameters,
) void {
    assert(out.len == x.len); // one output value per input dimension, no more and no fewer
    assert(x.len > 0); // an operand with no dimension has no head to rotate
    assert(head_elements > 0); // the width that divides the operand and prices a head
    assert(@as(u64, x.len) % @as(u64, head_elements) == 0); // whole heads, no partial row
    assert(params.n_rot >= 2); // a rotation turns a pair, never one dimension alone
    assert(params.n_rot % 2 == 0); // ggml's own `n_dims % 2 == 0`
    assert(params.n_rot <= head_elements); // and it stays inside a head: the rest is copied
    const pairs: u64 = @as(u64, params.sections[0]) + @as(u64, params.sections[1]) +
        @as(u64, params.sections[2]) + @as(u64, params.sections[3]);
    assert(pairs <= @as(u64, params.n_rot) / 2); // the cycle length `sect_dims`
    assert(params.sections[0] != 0 or params.sections[1] != 0 or params.sections[2] != 0);
    // ggml refuses four sections that claim no pair of the rotation.
    assert(params.ext_factor == 0.0); // `rope_yarn`'s YaRN branch

    @memcpy(out, x); // ggml's fill loop: a dimension comes through unless the rotation writes it

    // ggml's `theta_scale`, and `mscale`, which `rope_yarn` passes through unchanged.
    const exponent: f32 = -2.0 / @as(f32, @floatFromInt(params.n_rot));
    const theta_scale: f32 = std.math.pow(f32, params.freq_base, exponent);
    const mscale: f32 = params.attn_factor;
    const half: u64 = @as(u64, params.n_rot) / 2; // the partner offset within a head
    const claims = [4]u64{
        @intCast(params.sections[0]),
        @intCast(params.sections[1]),
        @intCast(params.sections[2]),
        @intCast(params.sections[3]),
    };
    // The four `theta` of `ggml_mrope_cache_init`, each stepped by `theta_scale` once per
    // pair: pair `pair` turns by the product as it reaches it, not by a power computed at
    // that pair, and the two differ in their rounding.
    var theta = [4]f32{
        @floatFromInt(positions[0]),
        @floatFromInt(positions[1]),
        @floatFromInt(positions[2]),
        @floatFromInt(positions[3]),
    };
    var sector: u64 = 0; // the place in the cycle
    var pair: u64 = 0;
    while (pair < half) : (pair += 1) {
        const chosen: f32 = if (sector % 3 == 1 and sector < 3 * claims[1])
            theta[1]
        else if (sector % 3 == 2 and sector < 3 * claims[2])
            theta[2]
        else if (sector % 3 == 0 and sector < 3 * claims[0])
            theta[0]
        else
            theta[3]; // the pair no `sections` entry claims: the extra vision id
        const angle: f32 = params.freq_scale * chosen; // ggml's `theta_interp`
        const cos_theta: f32 = @cos(angle) * mscale;
        const sin_theta: f32 = @sin(angle) * mscale;
        rotate_pair(out, x, head_elements, pair, half, cos_theta, sin_theta);
        sector += 1;
        if (sector == pairs) sector = 0; // the cycle is `sections` summed pairs long
        for (0..4) |index| theta[index] *= theta_scale;
    }
}

/// ggml's `rotate_pairs` for one pair of one token: that pair's cosine and sine applied to
/// the same two dimensions of every head, the kernel reading its per-token `cache` once per
/// head. The two products are ggml's, unfused, as the generator compiled them.
fn rotate_pair(
    out: []f32,
    x: []const f32,
    head_elements: u32,
    pair: u64,
    half: u64,
    cos_theta: f32,
    sin_theta: f32,
) void {
    var head: u64 = 0;
    while (head < @as(u64, out.len)) : (head += @as(u64, head_elements)) {
        const low: u64 = head + pair; // `src[0]`
        const high: u64 = low + half; // `src[n_offset]`, the partner at `n_dims / 2`
        const x0: f32 = x[low];
        const x1: f32 = x[high];
        out[low] = x0 * cos_theta - x1 * sin_theta;
        out[high] = x0 * sin_theta + x1 * cos_theta;
    }
}

/// What no call of `mrope` writes for the fixtures below: their inputs are finite and the op
/// only multiplies, adds, and takes a sine and cosine, so a quiet NaN marks an unwritten
/// slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the nine parameters of this model, as `tests/golden/ops/README.md` records
/// them.
const model = Parameters{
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

test "a token whose four position ids are all zero comes back exactly as it went in" {
    const x: [512]f32 = blk: {
        var row: [512]f32 = undefined;
        for (0..512) |index| row[index] = @as(f32, @floatFromInt(index)) * 0.125 - 32.0;
        break :blk row;
    };
    var out: [512]f32 = @splat(unwritten);
    mrope(&out, &x, 256, .{ 0, 0, 0, 0 }, model);
    // Every angle is `1.0 * 0.0`, so both products are exact and all 512 values keep their
    // bits.
    for (out, x) |made, given| try std.testing.expectEqual(made, given);
}

test "the sections hand their pairs to the four positions in ggml's interleave" {
    // `sections` of one pair each claim three of the four pairs, so the cycle is three long,
    // and `head_elements` of 16 is not `n_rot`: the pair partner's offset of 4 is `n_rot /
    // 2`.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 1, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const positions = [4]i32{ 0, 3, 7, 11 }; // section 3 claims no pair, so 11 is never used
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, positions, params);
    // Pair 3 sits at place 0 once the cycle wrapped; a cycle of `n_rot / 2` would turn it by
    // 11.
    for ([_]u32{ 0, 3 }, [_]u32{ 4, 7 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]); // cos 0 is 1 and sin 0 is 0 exactly
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // The two pairs that turn, from the position their section names and the running product.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const one: f32 = 3.0 * scale; // pair 1, section 1's position of 3, stepped once
    const two: f32 = (7.0 * scale) * scale; // pair 2, section 2's position of 7, stepped twice
    for ([_]f32{ one, two }, [_]u32{ 1, 2 }, [_]u32{ 5, 6 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "a pair none of the sections claims turns by the fourth position id" {
    // The cycle is two places, so place 1 falls to 11: the arm no `mrope.bin` case reaches.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 0, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    // Place 2 wrapped to 0 and is the identity; unwrapped it would take 7 and turn.
    for ([_]u32{ 0, 2 }, [_]u32{ 4, 6 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // Without the cap on a section claiming no pair, pair 1 would take position 3.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const once: f32 = 11.0 * scale;
    const thrice: f32 = ((11.0 * scale) * scale) * scale;
    for ([_]f32{ once, thrice }, [_]u32{ 1, 3 }, [_]u32{ 5, 7 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "the cycle of the interleave counts the fourth section's pairs too" {
    // Leave section 3 out of the cycle and pair 2 becomes place 0, takes 0, comes back
    // unmoved.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 0, 1, 1 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    // Places 0 and 3 open the cycle with section 0's 0, an angle that turns nothing.
    for ([_]u32{ 0, 3 }, [_]u32{ 4, 7 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    // Place 1 falls past the empty section 1 to 11; place 2 takes 7 stepped twice.
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const extra: f32 = 11.0 * scale;
    const third: f32 = (7.0 * scale) * scale;
    for ([_]f32{ extra, third }, [_]u32{ 1, 2 }, [_]u32{ 5, 6 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "a section's run of places ends at three per claimed pair, not one place later" {
    // Place 3 sits exactly at the `3 * sections[0]` one claimed pair buys, so it falls to 11;
    // a cap of `sector <= 3 * sections[0]` would hold it on the angle-0 position 0.
    const params = Parameters{
        .n_rot = 12,
        .sections = .{ 1, 1, 1, 1 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    // Pairs 0 and 4 open the cycle with 0; their partners sit `n_rot / 2` = 6 along the head.
    for ([_]u32{ 0, 4 }, [_]u32{ 6, 10 }) |pair, partner| {
        try std.testing.expectEqual(x[pair], out[pair]);
        try std.testing.expectEqual(x[partner], out[partner]);
    }
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 12.0);
    const angles = [_]f32{
        3.0 * scale, // place 1, section 1's 3, stepped once
        (7.0 * scale) * scale, // place 2, section 2's 7, stepped twice
        ((11.0 * scale) * scale) * scale, // place 3, which no section claims
    };
    for (angles, [_]u32{ 1, 2, 3 }, [_]u32{ 7, 8, 9 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle);
        const sin_theta: f32 = @sin(angle);
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    for (12..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "an attention factor other than 1 scales the cosine and the sine of every pair" {
    // `attn_factor` is ggml's `mscale`, on the cosine and sine of this branch too. Every
    // other fixture here and both `mrope.bin` cases carry 1, where the factor cannot be seen.
    const params = Parameters{
        .n_rot = 8,
        .sections = .{ 1, 1, 1, 0 },
        .freq_base = 10_000_000.0,
        .freq_scale = 1.0,
        .ext_factor = 0.0,
        .attn_factor = 2.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .n_ctx_orig = 262_144,
    };
    const x: [16]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: [16]f32 = @splat(unwritten);
    mrope(&out, &x, 16, .{ 0, 3, 7, 11 }, params);
    const scale: f32 = std.math.pow(f32, params.freq_base, -2.0 / 8.0);
    const angles = [_]f32{ 0.0, 3.0 * scale, (7.0 * scale) * scale, 0.0 }; // places 0..3
    for (angles, [_]u32{ 0, 1, 2, 3 }, [_]u32{ 4, 5, 6, 7 }) |angle, pair, partner| {
        const cos_theta: f32 = @cos(angle) * 2.0; // the factor, spelled out on both terms
        const sin_theta: f32 = @sin(angle) * 2.0;
        try std.testing.expectEqual(x[pair] * cos_theta - x[partner] * sin_theta, out[pair]);
        try std.testing.expectEqual(x[pair] * sin_theta + x[partner] * cos_theta, out[partner]);
    }
    // A factor divided instead of multiplied answers 0.5, 2.5, 2 and 4 here.
    try std.testing.expectEqual(@as(f32, 2.0), out[0]);
    try std.testing.expectEqual(@as(f32, 10.0), out[4]);
    try std.testing.expectEqual(@as(f32, 8.0), out[3]);
    try std.testing.expectEqual(@as(f32, 16.0), out[7]);
    for (8..16) |index| try std.testing.expectEqual(x[index], out[index]);
}

test "the 192 dimensions past the rotation of a head pass through, the 64 inside it do not" {
    const x: [512]f32 = blk: {
        var row: [512]f32 = undefined;
        for (0..512) |index| row[index] = @as(f32, @floatFromInt(index)) * 0.0625 - 16.0;
        break :blk row;
    };
    var out: [512]f32 = @splat(unwritten);
    mrope(&out, &x, 256, .{ 4_096, 1, 4_096, 131_071 }, model);
    var kept: u32 = 0; // dimensions whose bits came back unchanged
    for (out, 0..) |made, index| {
        const dimension: u32 = @intCast(index % 256); // the stride is `head_elements` alone
        if (made == x[index]) {
            kept += 1;
        } else {
            // Only the first `n_rot` dimensions of a head turn, and all 64 of each head move
            // here.
            try std.testing.expect(dimension < model.n_rot);
        }
    }
    // 192 dimensions per head past the rotation, of two heads: the pass-through count.
    try std.testing.expectEqual(@as(u32, 384), kept);
}
```
