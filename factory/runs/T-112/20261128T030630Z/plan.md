PLAN
## T-112: Comments in `src/ops/`, part 1: fewer, and cite functions, not lines

## 1. Goal

Bring the first seven files of `src/ops/` to TigerStyle's comment rules: delete the 95
`path:N` line citations and replace each ported function's citation with one doc-comment line
naming the reference **file and function**, and cut the comment-only lines in those files from 735
to at most 320. No byte of code changes.

## 2. Assumptions

- "Comment-only lines" means exactly the acceptance grep `grep -c '^[[:space:]]*//'` — a whole-line
  `//`, `///` or `//!`. Trailing comments on code lines are outside the halving count but inside the
  `path:N` sweep (the acceptance grep counts them), so they lose their line numbers too.
- The halving is measured across the seven listed files together ("across the listed files fall by
  at least half"), so 735 -> at most 367. The plan aims at 320 to keep margin, and states a target
  per file so no file is left as it was.
- `tests/` is not in the file list: nothing under `tests/` changes, and `tests/golden/` stays
  byte for byte (the `golden-regen` gate reproduces it).
- The task's `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is the definition of "no code changes",
  so a line whose comment is deleted must keep its code exactly, and blank lines left by a deleted
  comment are allowed (they are dropped by `grep .`). The plan deletes the blank-free comment lines
  outright so that no code line moves.
- The reference checkout is `/home/erik/Documents/gits/Strata`; a citation such as
  `src/models/qwen4exp.cpp` is read under `third_party/llama.cpp/` there, which is the same relative
  path the files already use. Names were checked in that checkout with the enclosing-definition
  resolver in §4.

## 3. Files

All seven are modified in place; none is created or deleted. Each is given whole in an appendix, so
the implementer copies it rather than editing:

| File | Purpose of the change | Appendix |
|---|---|---|
| `src/ops/attention.zig` | 17 citations -> 0; comment-only lines 121 -> SEEATTN | Appendix F |
| `src/ops/conv1d.zig` | 8 -> 0; 80 -> 38 | Appendix B |
| `src/ops/delta_net.zig` | 9 -> 0; 104 -> 55 | Appendix E |
| `src/ops/delta_net_gates.zig` | 12 -> 0; 86 -> 40 | Appendix C |
| `src/ops/hyper.zig` | 9 -> 0; 166 -> SEEHYP | Appendix G |
| `src/ops/l2_norm.zig` | 19 -> 0; 86 -> 38 | Appendix A |
| `src/ops/norm_gated.zig` | 21 -> 0; 92 -> 48 | Appendix D |

No other file may change: not `build.zig`, not `tests/`, not the other seven files of `src/ops/`
(`matvec.zig`, `ple_gate.zig`, `ple_rows.zig`, `rms_norm.zig`, `rope.zig`, `router.zig`,
`swiglu.zig`), which are part 2 of this sweep.

## 4. Design

No new types, functions, constants or limits: this is a comment sweep, and the code is byte-identical
(§6 step 1). What the plan owns is the citation vocabulary and the invariants.

### 4.1 The citation vocabulary

Every replacement names the reference file and the function whose body the Zig code ports, in the
doc comment of that Zig function, once, in TigerStyle's form:

```zig
/// Ported from ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32.
```

Each name below was resolved by printing the last column-0 definition at or above the line the file
already cites (`awk` over the file in the checkout, `def@<line>` is where that definition starts),
so the function named is the one the old line number sat inside. The implementer copies the fences;
these rows exist to check them.

| Zig declaration being documented | Reference file | Function (definition line in the checkout) | old citations it absorbs |
|---|---|---|---|
| `attention` | `ggml-cpu/ops.cpp` | `ggml_compute_forward_soft_max_f32` (5584) | `:5647 :5655 :5667-5668 :5675 :5682-5683 :5683` |
| `attention` (values) | `ggml-cpu/vec.h` | `ggml_vec_mad_f32` (319) | `vec.h:319` |
| `attention` (values) | `ggml-cpu/ops.cpp` | `ggml_compute_forward_out_prod_f32` (4371) | `:4474` |
| `attention` (gate) | `ggml-cpu/vec.h` | `ggml_vec_sigmoid_f32` (936) | `vec.h:936` |
| `attention` (graph) | `src/models/qwen4exp.cpp` | `build_layer_attn` (775) | `:838 :843 :849 :852` |
| `conv1d` | `ggml-cpu/ops.cpp` | `ggml_compute_forward_ssm_conv_f32` (9703) | `:9743 :9744 :9748 :9750` |
| `conv1d`, `kernel_taps_max` | `src/models/qwen4exp.cpp` | `build_conv_state_at` (1131), `load_arch_hparams` (26) | `:1131-1183 :1167-1179 :920 :923 :33` |
| `recurrent_step` | `src/models/delta-net-base.cpp` | `build_delta_net_autoregressive` (289) | `:289-371 :319 :321 :339 :340 :345 :349 :350 :358-361 :359 :361 :365-366 :366` |
| `recurrent_step` (both sums) | `ggml-cpu/ops.cpp` | `ggml_compute_forward_sum_rows_f32` (1460) | `:1483-1486` |
| `recurrent_step` (layout) | `src/models/qwen4exp.cpp` | `build_layer_attn_linear` (861) | `:916 :931 :937 :943 :885 :902 :960-964` |
| `decay_gate`, `beta_gate`, `sigmoid`, `softplus` | `ggml-cpu/unary-ops.cpp` | `op_sigmoid` (31), `op_softplus` (80), `ggml_compute_forward_sigmoid` (265), `ggml_compute_forward_softplus` (305) | `:31-33 :80-82 :81 :266 :305-306` |
| `decay_gate` | `ggml-cpu/binary-ops.cpp` | `op_add` (9), `op_mul` (17), `ggml_compute_forward_add_non_quantized` (140) | `:9-11 :17-19 :140-142` |
| `decay_gate`, `beta_gate` (graph) | `src/models/qwen4exp.cpp` | `build_layer_attn_linear` (861), `load_arch_tensors` (150) | `:861 :884 :888 :891-899 :895 :896 :899 :233-234 :234` |
| `grouped_norm`, `low_rank_activation`, `gate_and_mean`, `combine` (graph) | `src/models/qwen4exp.cpp` | `build_hc_mix` (267), `build_hc_combine` (323) | `:285 :298 :316 :332-333` |
| `grouped_norm`, `norm_gated` (norm) | `ggml-cpu/ops.cpp` | `ggml_compute_forward_rms_norm_f32` (3924) | `:3949 :3960 :3963 :3964 :3967 :3978` |
| `grouped_norm` (grouping) | `tests/golden/gen/hc_mix.c` | `run_hc_case` (225) | `:249` |
| `l2_norm` | `src/models/models.h` | `build_gdn_l2_norm` (14) | `:14-18 :15 :17` |
| `l2_norm` (graph) | `src/models/qwen4exp.cpp` | `build_layer_attn_linear` (861) | `:954 :956-957` |
| `norm_gated` | `src/models/qwen4exp.cpp` | `build_norm_gated` (476) | `:476-485 :481 :483 :485 :975` |
| `norm_gated` (epsilon) | `src/llama-graph.cpp` | `build_norm` (1583) | `:1591 :1605` |
| `hidden` (test helper) | `tests/golden/gen/dense_attn.c` | the `attn_mask_hidden` macro | `:97` |

`ggml_float` is a `typedef` (`ggml-cpu/vec.h`, `typedef double ggml_float;`), not a function, so the
files keep naming it as the type it is and cite no line for it.

### 4.2 Limits (named, unit last)

- `line_citations_max = 0` per listed file: the acceptance grep
  `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints 0. The plan also keeps the tree-wide
  `[A-Za-z0-9_./-]+\.(c|cc|cpp|h|hpp|zig|py|cu|cuh|sh|metal):[0-9]+` count (that of `fitness/run.sh`'
  s `line_citations`) at 347 - 95 = 252.
- `comment_lines_max_total = 367` comment-only lines across the seven files (half of 735, the
  acceptance floor); the plan's own target is 320, per file as in §3.
- `line_width_max = 98` columns for any line the plan writes, under the gate at 100.

### 4.3 What must stay true (the invariants of a comment sweep)

1. `I-code`: for each file, `sed -E 's#[[:space:]]*//.*##' <after> | grep .` equals the same command
   on the task base `9af7d5f`. This is the acceptance clause and §6 step 1 runs it per file.
2. `I-doc`: every `pub` declaration keeps a doc comment that says what it is for; every non-public
   helper that ports a reference keeps one `Ported from <file>, <function>.` line; every
   `error set` member keeps the one line that says which input triggers it.
3. `I-claim`: every number, count and order left in a comment is one the file's own code or tests
   hold — the ulp counts, the "sums in f64", the multiply order, the "exp(-1) times these four
   cells". A comment that cannot be checked from the code within ten lines is deleted, not reworded.
4. `I-symbols`: no backticked name with an underscore that the checkout or the project does not
   hold — `fitness/symbols.sh` reports `symbols 1219 bad 2` on the base tree and both bad names sit
   in `src/cli/inspect.zig:134` and `src/model/testing.zig:248`, outside this task's files; after
   the sweep the count stays 2, so this task fixes none and breaks none (§6 step 4).
5. `I-history`: no comment gains a phrase the `no-history-comments` gate greps (`mutant`, `this
   task`, `the acceptance`, `the evaluator`, `the planner`, `the reviewer`, `pub const `, `pub fn `,
   `renamed from`, `formerly`, `the old name`, `used to be`), and no task id appears.
6. `I-tests`: the 538 `test` declarations of the tree, their names and their assertions, are
   untouched — only their comments shrink. `asserts` stays 684 and `assert_density` 2.092.

## 5. Template

The doc-comment form to copy is `src/ops/rms_norm.zig`'s `rms_norm` header (its `Ported from ...`
clause, minus that file's own line citations, which are part 2) and `src/ops/l2_norm.zig`'s current
`Ported from \`build_gdn_l2_norm\`` sentence. Appendix A rewrites that sentence into the contract's
shape:

```zig
/// `x` rescaled to unit Euclidean length, written to `out`: one head's q or k vector as the
/// recurrent step reads it. Ported from src/models/models.h, build_gdn_l2_norm, whose body is
/// `ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))`.
```

A line comment survives only when it carries a *why* the code cannot say, in one line:

```zig
    if (head_elements == 0) return error.HeadElementsInvalid; // every count below divides by it
```

The three test-block comment styles to copy are the `unwritten` sentinel's doc comment (why the
pattern cannot come from the op), one short block comment at the head of a `test` naming the
fixture's discriminating pair, and nothing else.

## 6. Steps

1. Copy the tree to a scratch directory. For each of the seven files, confirm the base line and
   comment counts before editing anything
   (`wc -l`, `grep -c '^[[:space:]]*//'`, `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+'`), and record
   them for the report; §3's table is that record.
2. Replace each file with its appendix (whole file). No other edit.
3. Prove `I-code` per file, against the task base, before anything else:
   `git -C <tree> show 9af7d5f:src/ops/attention.zig | sed -E 's#[[:space:]]*//.*##' | grep . > a.txt`
   and the same `sed`/`grep .` on the new file, then `diff a.txt b.txt` — no output, for each of the
   seven. Any diff is a code edit: put the code back, do not adjust the expectation.
4. Run the acceptance greps per file: the citation grep prints `0` for all seven; sum the
   comment-only counts and check they are at most 320 (the floor is 367).
5. `zig fmt --check src build.zig`; `zig build test` with a fresh `ZIG_LOCAL_CACHE_DIR` so the log
   prints, and read the exit code (0) and the `N/N steps succeeded` line.
6. `fitness/run.sh <tree> <out>` and read the table: `comment_ratio` down from the measured 0.372,
   `line_citations` down from the measured 347, `citations_bad` 0, `symbols_bad` unchanged at 2,
   every gate green. Then `fitness/symbols.sh <tree> /home/erik/Documents/gits/Strata` and check
   that no line names one of the seven files.
7. Write the report: the before/after comment-only count per file (the seven pairs in §3), the
   citation grep printing 0 per file, and the `I-code` diff being empty per file.

## 7. Tests

No test is added, deleted, renamed or re-asserted: the change is comment-only, and the
`tests-never-shrink` gate needs the 538 test declarations of the base tree to still be there
(`tests: 538` in both runs, §8). What the implementer runs, in order:

1. Per-file citation grep `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>` prints `0` for all
   seven files (base: 17, 8, 9, 12, 9, 19, 21).
2. Per-file `sed -E 's#[[:space:]]*//.*##' | grep .` diff against `9af7d5f` is empty for all seven.
3. Comment-only line counts: at most 52, 38, 48, 36, 70, 38, 38 (base 121, 80, 104, 86, 166, 86, 92),
   total at most 320 against the acceptance floor of 367.
4. `fitness/symbols.sh <tree> /home/erik/Documents/gits/Strata` still prints `bad 2`, with both lines
   outside `src/ops/` — the negative space of the citation rewrite: every function named in the new
   comments exists.
5. `fitness/citations.sh <tree> /home/erik/Documents/gits/Strata` prints nothing for these files: a
   file citation left behind must still resolve.
6. `zig build test` exit code 0 with a fresh cache dir; `zig fmt --check` clean.
7. `fitness/run.sh`: every gate passes, and the two metrics the task aims at fall (`comment_ratio`,
   `line_citations`), while `assert_density`, `asserts`, `tests`, `fn_lines_max`, `line_length_max`,
   `vacuous_asserts`, `usize_count`, `history_refs` do not move or improve.
8. The remaining 1 663 comment-only lines of the tree (10 034 commented lines in total at the base)
   are out of this task: a file not in §3 keeps its comments exactly as they are, and §6 step 2
   forbids editing it.

## 8. Fitness risks

Measured on the scratch tree holding all seven appendices (§8.1); the base column is the same
commands on the untouched copy of `9af7d5f`, taken in this session, not from `history.jsonl`.

| Function (id, op, gate) | Base (measured) | After (measured in scratch) | Risk and how the plan avoids it |
|---|---|---|---|
| `build`, `== 1`, gate | 1 | 1 | Code is byte-identical (§6 step 3). |
| `tests`, `== 1`, gate | 1 | 1 | Test bodies keep every assertion. |
| `format`, `== 1`, gate | 1 | 1 | A deleted whole-line comment cannot break `zig fmt`; the appendices are `zig fmt --check` clean. |
| `function-length`, `<= 70`, gate | 66 | 62 | Deleting comment lines inside a function only shortens it. |
| `line-length`, `<= 100`, gate | 100 | 100 | Every line the plan writes is at most 98 columns (§4.2). |
| `assertion-density`, `>= 2`, gate | 2.092 (684 asserts / 314 functions) | 2.092 | No assert, no function and no test is touched. |
| `no-vacuous-asserts`, `<= 0`, gate | 0 | 0 | Assert lines are untouched. |
| `tests-never-shrink`, `no_decrease`, gate | 538 | 538 | `test` declarations are not edited. |
| `no-history-comments`, `<= 0`, gate | 0 | 0 | The rewritten comments use none of the twelve banned phrases (§4.3 I-history). |
| `citations-never-grow`, `<= 0`, gate | 0 | 0 | Citations are removed, never added. |
| `symbols-never-grow`, `no_increase`, gate | 2 | 2 | Every function name in §4.1 was resolved against the checkout before it was written. |
| `line-citations-never-grow`, `no_increase`, gate | 347 | 252 | The nine `path:N` forms per file that are not in these seven files stay; the 95 in these files go. |
| `comment-ratio`, `<= 0.38`, gate | 0.372 | 0.363 | 10 034 commented of 26 945 non-blank lines at the base; ~415 comment-only lines are deleted. |
| `no-surviving-mutants`, `<= 0`, gate | — | vacuous | A comment-only diff plants no mutants: `mutants_planted` 0 of 0, so the row is marked vacuous, not pass (as in T-092/T-094). |
| `real-model-inspect`, `== 1`, gate | 1 | 1 | No CLI code is touched. |
| `golden-regen`, `== 1`, gate | 1 | 1 | `tests/golden/` is not touched. |
| `size` (loc), track | 29 084 | 28 669 | ~415 comment lines deleted. |

```fitness-prediction
{"loc": 28669, "files": 65, "functions": 406, "tests": 538, "asserts": 684, "density_functions": 314, "assert_density": 2.092, "fn_lines_max": 62, "line_length_max": 100, "comment_ratio": 0.363, "line_citations": 252, "vacuous_asserts": 0, "usize_count": 0, "parse_errors": 0, "history_refs": 0, "todo_count": 0, "unbounded_loops": 0, "swallowed_errors": 0, "recursive_fns": 0, "layer_violations": 0, "import_cycles": 0, "unreferenced_files": 0, "unregistered_files": 0, "fuzz_tests": 6, "citations_bad": 0, "symbols_bad": 2}
```

### 8.1 How those numbers were measured

```sh
fitness/run.sh <scratch-with-all-seven-appendices> "$TMPDIR/fit"   # or the analyzer + the two
                                                                   # counts of fitness/run.sh
```

The base tree is the copy of `9af7d5f` at `$TMPDIR/t112/sweep` before the appendices were applied:
`loc 29084`, `files 65`, `functions 406`, `tests 538`, `asserts 684`, `density_functions 314`,
`assert_density 2.0923566878980893`, `fn_lines_max 66`, `line_length_max 100`, `comment_ratio
0.372` (10034 of 26945 non-blank lines), `line_citations 347`, `symbols_bad 2`,
`citations_bad 0`, and `zig build test` exit 0.

## 9. Out of scope

- **No code change of any kind**: no rename, no reformat of a code line, no moved blank line that
  changes a function's span, no reworded `test` name, no deleted or added assertion, no new
  constant. The `sed | grep .` diff of §6 step 3 is the proof.
- **No other file**: the seven files of `src/ops/` that this task does not list
  (`matvec.zig`, `ple_gate.zig`, `ple_rows.zig`, `rms_norm.zig`, `rope.zig`, `router.zig`,
  `swiglu.zig`), everything under `tests/`, `bench/`, `docs/`, `fitness/` and `factory/`, and both
  `build.zig` files. The 252 line citations that stay in those files belong to part 2.
- **No new gates, no manifest edit, no `fitness/history.jsonl` edit.**
- **No whole-tree comment pass**: the sweep is defined by §3's seven files. Do not grep-and-fix the
  rest of `src/`.
- **No new comments to "improve" the ratio**: deleting a false comment is a fix; adding one to
  explain a deletion is not, and a comment naming this task, the plan, or a review round fails the
  `no-history-comments` gate.

## Appendix A: `src/ops/l2_norm.zig` (whole file, 133 lines)

```zig
//! The L2 norm of the q and k vectors of the DeltaNet recurrent path: the pair is divided by its
//! Euclidean length rather than by its root-mean-square, as build_gdn_l2_norm of
//! src/models/models.h does it -- ggml_rms_norm, whose scale is applied element by element, then
//! a row scale of `1/sqrtf(n)` on the result, never one fused product.

const std = @import("std");
const assert = std.debug.assert;

/// `x` rescaled to unit Euclidean length, written to `out`: one head's q or k vector as the
/// recurrent step reads it. Ported from src/models/models.h, build_gdn_l2_norm, whose body is
/// `ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))` with `n` the row's element
/// count. One call is one row: the norm reduces over the first dimension alone, so a caller
/// holding a whole q or k tensor applies this to each head's vector in turn.
///
/// `epsilon` is the model's `qwen4exp.attention.layer_norm_rms_epsilon`, divided by the row length
/// here before it reaches the norm; reading that field is the caller's, this area sits below it.
pub fn l2_norm(out: []f32, x: []const f32, epsilon: f32) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(x.len > 0); // n divides the epsilon and forms the mean: an empty row has neither
    assert(epsilon > 0.0); // a zero epsilon scales an all-zero row by inf, giving NaN
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    const n: f32 = @floatFromInt(x.len);
    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the product is f32
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len)));
    const scale: f32 = 1.0 / @sqrt(mean + epsilon / n); // the epsilon enters divided by n
    assert(scale > 0.0); // a zero scale means an infinity came in
    const row_scale: f32 = 1.0 / @sqrt(n); // takes the row from unit RMS to unit L2
    assert(row_scale <= 1.0); // n is 1 or more, so the row scale never grows a value

    for (x, 0..) |value, index| {
        out[index] = (value * scale) * row_scale; // the norm's scale first, then ggml_scale's
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no call of `l2_norm` writes for the fixtures below: every one of their inputs is finite and
/// the op only adds, multiplies and divides, so a float whose bits are all ones, a quiet NaN, marks
/// an output slot the op left unwritten.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`: the value the graph passes
/// to both recorded calls of the norm. Units: none.
const epsilon_model: f32 = 1.0e-6;
/// An epsilon large enough that dividing it by the row length moves an answer: the model's
/// `1e-06` lies far below the f32 ulp of any mean below. Units: none.
const epsilon_large: f32 = 1.0;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a row of 3 and 4 becomes 3/5 and 4/5" {
    const x: [2]f32 = .{ 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3F19_9999, 0x3F4C_CCCC }; // 0.59999996 and 0.79999995
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // The row scale is what separates this op from rms_norm: no output here reaches 1.0.
    try expect(out[1] < 1.0);
}

test "a row of four is normalized on the length of four" {
    // The mean is 30/4, and dividing that sum by 4 while the epsilon and the row scale keep 4 is
    // the same arithmetic as dividing the sum by the 30 of the row's own length once.
    const x: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3E3A_F4BA, 0x3EBA_F4BA, 0x3F0C_378C, 0x3F3A_F4BA };
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // A mean divided by 5 while the epsilon and the row scale keep 4 answers a last element of
    // 0.81649655 (0x3F51_05EB), not the pinned 0.73029673 (0x3F3A_F4BA).
    try expect(out[3] > 0.73 and out[3] < 0.731);
}

test "each element takes the norm's scale before the row scale" {
    // The two multiplies in the order the header gives them, never one fused scale.
    const x: [3]f32 = .{ 2, 3, 6 };
    var out: [3]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    const expected = [_]u32{ 0x3E92_4924, 0x3EDB_6DB7, 0x3F5B_6DB7 };
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
}

test "the epsilon is divided by the row length before it reaches the norm" {
    // The epsilon divided by n = 4 puts 0.25 inside the square root, and the two scales answer
    // 1/sqrt(5). An epsilon used undivided answers 0.3535534 (0x3EB5_04F3), and one multiplied
    // by n answers 0.2236068 (0x3E64_F92E).
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(out[0])));
    for (out[1..]) |value| try expectEqual(@as(u32, 0x3EE4_F92E), @as(u32, @bitCast(value)));
    // A row of four equal elements has to answer four equal values.
    try expect(out[0] == out[3]);
}

test "a row whose L2 norm is 0 answers zeros" {
    // The epsilon of 1 over n = 4 leaves 0.25 inside the root, so the scale is 2.0 and every
    // output is 0 * 2 * 0.5, a positive zero. An epsilon of 0 is refused above.
    const x: [4]f32 = .{ 0, 0, 0, 0 };
    var out: [4]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_large);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
    try expect(out[0] == 0.0); // +0 and not -0: the sign of the zero is what the pins above read
}

test "a negative row keeps its sign and the same length" {
    // -3 and 4 have the same Euclidean length of 5 as the first fixture: the row's sign is the
    // element's, never the row's.
    const x: [2]f32 = .{ -3, 4 };
    var out: [2]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    try expectEqual(@as(u32, 0xBF19_9999), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x3F4C_CCCC), @as(u32, @bitCast(out[1])));
    try expect(out[0] < 0.0 and out[1] > 0.0); // the sign of each element survives its own scale
}

test "a one-element row is normalized on its own magnitude" {
    // n = 1 is the shortest row the op allows and the only one whose row scale is exactly 1.0, so
    // normalizing a one-element row cannot move it.
    const x: [1]f32 = .{7};
    var out: [1]f32 = @splat(unwritten);
    l2_norm(&out, &x, epsilon_model);
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    const y: [1]f32 = .{-7};
    var out_y: [1]f32 = @splat(unwritten);
    l2_norm(&out_y, &y, epsilon_model);
    try expectEqual(@as(u32, 0xBF80_0000), @as(u32, @bitCast(out_y[0])));
    try expect(out[0] == -out_y[0]); // the two rows differ only in sign, so their answers do too
}
```

## Appendix B: `src/ops/conv1d.zig` (whole file, 170 lines)

```zig
//! The causal conv1d of the DeltaNet recurrent path: the depthwise conv that build_conv_state_at
//! of src/models/qwen4exp.cpp wraps around ggml_ssm_conv. Each channel keeps its own `taps - 1`
//! columns of past tokens; a step lays the new token's column after them, dots those `taps`
//! with that channel's kernel row, and leaves the state the next token reads. No activation here:
//! the model applies ggml_silu after the conv, and that is another op.

const std = @import("std");
const assert = std.debug.assert;

/// The widest kernel this op accepts. Units: taps per channel. The model's value is 4,
/// `qwen4exp.ssm.conv_kernel`, and it arrives as an argument because this area sits below
/// `model`. The guard in `conv1d` runs before any length is derived from the width.
pub const kernel_taps_max: u32 = 16;

/// One token of the depthwise causal conv, over every channel at once, with no allocation. Ported
/// from ggml-cpu/ops.cpp, ggml_compute_forward_ssm_conv_f32; the state it leaves behind is the
/// tail build_conv_state_at of src/models/qwen4exp.cpp copies for the next token.
///
/// `state` holds `out.len` channels of `taps - 1` columns each, oldest first, channel fastest, so
/// channel `j` sits at `j * (taps - 1)` through `j * (taps - 1) + taps - 2`; on return those are
/// the window's columns 1 to `taps - 1`, with `token[j]` in the newest slot. `kernel` holds
/// `taps` taps per channel in tap order, channel fastest, and `out` gets the dot of the window
/// (its state columns, then its own token) with its own kernel row: nothing outside that pair,
/// so the op is causal. A width outside `1 ... kernel_taps_max` is an error
/// rather than an assert, because `taps` comes from metadata and the guard runs before the
/// subtraction of 1 that a width of 0 would underflow.
pub fn conv1d(
    out: []f32,
    state: []f32,
    token: []const f32,
    kernel: []const f32,
    taps: u32,
) !void {
    if (taps == 0 or taps > kernel_taps_max) return error.KernelWidthInvalid;
    const channels: u64 = @intCast(out.len); // one output value and one token value per channel
    const state_columns: u64 = taps - 1; // the columns one channel's state holds, 1 or more
    assert(@as(u64, token.len) == channels); // every channel of the token is a channel of `out`
    assert(@as(u64, state.len) == channels * state_columns); // `taps - 1` columns for each of them
    assert(@as(u64, kernel.len) == channels * taps); // and `taps` taps for each, that channel's row

    for (0..channels) |channel| {
        const state_base: u64 = channel * state_columns; // the channel's own state columns
        const tap_base: u64 = channel * @as(u64, taps); // and its own row of taps
        var sum: f32 = 0; // f32 from the start, not a double accumulator
        for (0..state_columns) |column| {
            sum += state[state_base + column] * kernel[tap_base + column];
        }
        sum += token[channel] * kernel[tap_base + state_columns]; // the token is the newest tap
        out[channel] = sum; // the f32 sum, in tap order
        // Every column moves one slot towards the past, so working upwards reads each one before
        // the write that replaces it.
        for (0..state_columns) |column| {
            const next: f32 = if (column + 1 < state_columns)
                state[state_base + column + 1]
            else
                token[channel];
            state[state_base + column] = next;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no sum of the fixtures below can produce: every value they hold is a small integer or
/// 1e8, so a slot still carrying this pattern (a quiet NaN) was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const taps_model: u32 = 4; // the model's `qwen4exp.ssm.conv_kernel`

test "the state after two steps holds the last three columns of that channel" {
    // One channel's history, oldest first: the state 1, 2, 3 then two tokens, 4 then 5. After the
    // two steps the state holds 3, 4, 5. Channel 1 carries the reversed kernel row, so a channel
    // that read another channel's row would answer something else.
    const kernel: [8]f32 = .{ 1, 2, 4, 8, 8, 4, 2, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 4 }, &kernel, taps_model);
    // Each tap carries its own weight: 1*1 + 2*2 + 3*4 + 4*8 for channel 0, and
    // 1*8 + 2*4 + 3*2 + 4*1 for channel 1.
    try std.testing.expectEqual(@as(f32, 49), out[0]);
    try std.testing.expectEqual(@as(f32, 26), out[1]);
    try std.testing.expectEqual(@as(f32, 2), state[0]); // 1 gone, 2 now the oldest column
    try std.testing.expectEqual(@as(f32, 4), state[2]); // the first token in the newest slot

    try conv1d(out[0..], state[0..], &.{ 5, 5 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 3), state[0]); // 2 left the window, 3 is the oldest now
    try std.testing.expectEqual(@as(f32, 4), state[1]);
    try std.testing.expectEqual(@as(f32, 5), state[2]); // the second token in the newest slot
    try std.testing.expectEqual(@as(f32, 3), state[3]); // channel 1 rolls the same way
    try std.testing.expectEqual(@as(f32, 5), state[5]);
    try std.testing.expectEqual(@as(f32, 64), out[0]);
    try std.testing.expectEqual(@as(f32, 41), out[1]);
}

test "a one-hot kernel copies the matching column of the window" {
    // Channel 0 reads tap 0 and channel 1 tap 3, of a state 1, 2, 3 and tokens 4 and 7: tap 0 is
    // the oldest state column and tap 3 the token's own column.
    const kernel: [8]f32 = .{ 1, 0, 0, 0, 0, 0, 0, 1 };
    var state: [6]f32 = .{ 1, 2, 3, 1, 2, 3 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 7 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 1), out[0]); // tap 0, the oldest state column
    try std.testing.expectEqual(@as(f32, 7), out[1]); // tap 3, this channel's own token
    // The same step rolls the state even though the kernel ignored two of its columns.
    try std.testing.expectEqual(@as(f32, 2), state[0]); // channel 0's state after the roll
    try std.testing.expectEqual(@as(f32, 4), state[2]); // its newest column is its token
    try std.testing.expectEqual(@as(f32, 7), state[5]); // channel 1's is its own token, not 4
}

test "the sum is f32 in tap order, not wider and not reversed" {
    // 1e8 has an ulp of 8 there: the f32 total loses 2 of each 10 and stops at 100000024.
    const kernel: [8]f32 = @splat(1);
    var state: [6]f32 = .{ 1.0e8, 10, 10, 1.0e8, 10, 10 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 10, 10 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC23), @as(u32, @bitCast(out[0]))); // 100000024
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC23), @as(u32, @bitCast(out[1])));
    const wider: f32 = @floatCast(1.0e8 + 10.0 + 10.0 + 10.0); // f64 all the way, one narrowing
    try std.testing.expectEqual(@as(u32, 0x4CBE_BC24), @as(u32, @bitCast(wider))); // 100000032
    try std.testing.expectEqual(@as(f32, 8), wider - out[0]); // one ulp of 1e8 apart
}

test "a kernel width outside the named maximum is refused, at both sides" {
    var state: [3]f32 = .{ 1, 2, 3 }; // handed to a refusal, so it is never written
    const token: [1]f32 = .{4};
    var out: [1]f32 = @splat(unwritten);
    // The named maximum exactly: 16 taps means 15 state columns holding 1 to 15, whose sum of 120
    // takes the token's 4. Then 17 taps is refused, so the bound is the number this file names.
    const wide_kernel: [16]f32 = @splat(1);
    var wide_state: [15]f32 = undefined;
    for (0..15) |column| wide_state[column] = @floatFromInt(column + 1);
    try conv1d(out[0..1], wide_state[0..], token[0..1], wide_kernel[0..16], 16);
    try std.testing.expectEqual(@as(f32, 124), out[0]);
    try std.testing.expectEqual(@as(f32, 2), wide_state[0]); // its oldest column left the window

    // One tap is legal: no state column, and the output is the token times the tap.
    const one_tap: [1]f32 = .{3};
    var no_columns: [0]f32 = .{}; // a one-tap channel owns no state column at all
    try conv1d(out[0..1], no_columns[0..], token[0..1], one_tap[0..1], 1);
    try std.testing.expectEqual(@as(f32, 12), out[0]); // 4 times 3
    for ([_]u32{ 0, 17 }) |width| {
        try std.testing.expectError(
            error.KernelWidthInvalid,
            conv1d(out[0..1], state[0..3], token[0..1], one_tap[0..1], width),
        );
    }
    try std.testing.expectEqual(@as(f32, 12), out[0]); // a refusal writes no output
    // An exhaustive switch: `KernelWidthInvalid` is the only member of the op's error set.
    conv1d(out[0..1], state[0..3], token[0..1], &.{ 1, 2, 3, 4 }, 4) catch |err| switch (err) {
        error.KernelWidthInvalid => {},
    };
}

test "a step over no channels writes nothing around them" {
    var guard: [1]f32 = @splat(unwritten);
    var nothing: [0]f32 = .{}; // no channels, so no state, token or kernel values either
    try conv1d(guard[0..0], nothing[0..], nothing[0..], nothing[0..], taps_model);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(guard[0])));
    // Channel 1 holds nothing but zeros: its output and its state stay zero.
    const kernel: [8]f32 = .{ 1, 1, 1, 1, 5, 5, 5, 5 };
    var state: [6]f32 = .{ 1, 2, 3, 0, 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    try conv1d(out[0..], state[0..], &.{ 4, 0 }, &kernel, taps_model);
    try std.testing.expectEqual(@as(f32, 10), out[0]); // 1 + 2 + 3 + 4
    try std.testing.expectEqual(@as(f32, 0), out[1]); // its row is read, and it multiplies zeros
    try std.testing.expectEqual(@as(f32, 0), state[3]); // its state stays the zeros it came with
    try std.testing.expectEqual(@as(f32, 0), state[5]);
}
```

## Appendix C: `src/ops/delta_net_gates.zig` (whole file, 137 lines)

```zig
//! The two gates of the DeltaNet recurrent step: `beta`, the write strength, and the decay gate
//! `g` the step multiplies its state by. Both are built in build_layer_attn_linear of
//! src/models/qwen4exp.cpp, as separate nodes, and the arithmetic here is the graph's operation
//! for operation: op_add of ggml-cpu/binary-ops.cpp, op_softplus of ggml-cpu/unary-ops.cpp, and
//! op_mul with `ssm_a` as its second operand. `@exp` and `@log` stand in for `expf` and `logf`:
//! they disagree on a fraction of f32 inputs, and no golden of this layer records a gate, so
//! nothing here is bit-exact with one.

const std = @import("std");
const assert = std.debug.assert;

/// The softplus switch of the reference: at and above this value of `x`, `log(1 + exp(x))` cannot
/// be told apart from `x` in `f32`, and above about `88.7` its `exp` overflows to `inf`. Units:
/// none. Naming it keeps the guard and the test that crosses it on the same number.
const softplus_linear_min: f32 = 20.0;

/// The decay gate `g` of the recurrent step, written to `out`: one value per value head, in the
/// order the step reads them (`src/ops/delta_net.zig`). Ported from the three nodes that build it
/// in build_layer_attn_linear of src/models/qwen4exp.cpp: `ggml_add(alpha, ssm_dt)`,
/// `ggml_softplus(alpha_biased)` and `ggml_mul(alpha_softplus, ssm_a)`. The reference's comment
/// on that last node, `// -A_log.exp() * softplus`, is what says `a` holds `-A_log.exp()` and so
/// is negative for every head -- with the softplus never below `0`, the gate is never above `0`.
///
/// One call covers the whole gate tensor: `alpha`, `dt_bias` and `a` each hold the same
/// `alpha.len` elements, and repeating the per-head values over a head is the caller's.
pub fn decay_gate(out: []f32, alpha: []const f32, dt_bias: []const f32, a: []const f32) void {
    assert(out.len == alpha.len); // one gate value per projection value
    assert(dt_bias.len == alpha.len); // one bias per projection value (the broadcast, laid out)
    assert(a.len == alpha.len); // one decay factor per projection value, for the same reason
    assert(alpha.len > 0); // an empty tensor leaves the step with no decay factor to read
    for (alpha, dt_bias, a, 0..) |alpha_value, bias_value, factor, index| {
        out[index] = softplus(alpha_value + bias_value) * factor; // add, softplus, multiply
    }
}

/// The write strength `beta` of the recurrent step, written to `out`: one value per head, in
/// the order the step reads them. Ported from `ggml_sigmoid(beta)` of build_layer_attn_linear of
/// src/models/qwen4exp.cpp. The result lies in `[0, 1]`: a large negative input takes `@exp(-x)`
/// to `inf` and the gate to `+0`, a large positive one to exactly `1.0`.
pub fn beta_gate(out: []f32, beta: []const f32) void {
    assert(out.len == beta.len); // one gate value per projection value, no more and no fewer
    assert(beta.len > 0); // an empty tensor has no value for the step's beta operand
    for (beta, 0..) |value, index| out[index] = sigmoid(value); // one gate per value
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of op_sigmoid of ggml-cpu/unary-ops.cpp, spelled the same
/// in ggml_vec_sigmoid_f32 of ggml-cpu/vec.h. Sigmoid, not `silu`: the `beta` of the graph goes
/// through `ggml_sigmoid` and nothing else.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// `softplus(x)`: `(x > 20.0f) ? x : logf(1.0f + expf(x))` of op_softplus of
/// ggml-cpu/unary-ops.cpp. The guard is not a clamp: below `softplus_linear_min` the logarithm is
/// the value the graph records, and above it the `exp` overflows `f32` at about `88.7`.
fn softplus(x: f32) f32 {
    if (x > softplus_linear_min) return x; // the guarded branch
    return @log(1.0 + @exp(x)); // the logarithm branch
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gate of the fixtures below writes: their inputs are finite and the ops only add,
/// exponentiate, take a logarithm and multiply, so a quiet NaN marks an unwritten output slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

const expectEqual = std.testing.expectEqual;

test "the bias is added to alpha before the softplus" {
    // The bias is inside the softplus: added after it, the first answer is 0xC12B_1722.
    const alpha: [2]f32 = .{ 0, -10 };
    const dt_bias: [2]f32 = .{ 10, 0 };
    const a: [2]f32 = .{ -1, 1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0xC120_0030), @as(u32, @bitCast(out[0]))); // -softplus(10)
    try expectEqual(@as(u32, 0x383E_7EE4), @as(u32, @bitCast(out[1]))); // softplus(-10)
}

test "a small biased alpha takes the logarithm branch" {
    // Under the guard the answer is the logarithm; on the guarded branch it would be the input.
    const alpha: [2]f32 = .{ 0, 0 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ 1, -1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x3F31_7218), @as(u32, @bitCast(out[0]))); // log 2
    try expectEqual(@as(u32, 0xBF31_7218), @as(u32, @bitCast(out[1]))); // -log 2
}

test "a large biased alpha keeps its size and never overflows" {
    // Without the guard the expression is log(1 + exp(100)), and `@exp(100.0)` is already +inf.
    const alpha: [2]f32 = .{ 100, 100 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ -0.5, 1 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0xC248_0000), @as(u32, @bitCast(out[0]))); // -50.0, no inf
    try expectEqual(@as(u32, 0x42C8_0000), @as(u32, @bitCast(out[1]))); // 100.0
}

test "a very negative biased alpha gates to an exact zero" {
    // `@exp(-100.0)` is a denormal, so 1.0 plus it is exactly 1.0 and log(1.0) is a positive 0.
    const alpha: [2]f32 = .{ -100, -100 };
    const dt_bias: [2]f32 = .{ 0, 0 };
    const a: [2]f32 = .{ 2, -3 };
    var out: [2]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0]))); // +0
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[1]))); // -0
}

test "the threshold at 20 and one below it both answer the value itself" {
    // 19 takes the logarithm branch and 20 the guard; at 89 only the guard answers 89.
    const alpha: [4]f32 = .{ 19, 20, 88, 89 };
    const dt_bias: [4]f32 = .{ 0, 0, 0, 0 };
    const a: [4]f32 = .{ 1, 1, 1, 1 };
    var out: [4]f32 = @splat(unwritten);
    decay_gate(&out, &alpha, &dt_bias, &a);
    try expectEqual(@as(u32, 0x4198_0000), @as(u32, @bitCast(out[0]))); // 19, logarithm branch
    try expectEqual(@as(u32, 0x41A0_0000), @as(u32, @bitCast(out[1]))); // 20, the threshold
    try expectEqual(@as(u32, 0x42B0_0000), @as(u32, @bitCast(out[2]))); // 88, both branches
    try expectEqual(@as(u32, 0x42B2_0000), @as(u32, @bitCast(out[3]))); // 89, guard only
}

test "beta is the sigmoid of the projection and nothing else" {
    // The saturating inputs answer exactly 1.0 and +0, so no gate leaves [0, 1].
    const beta: [4]f32 = .{ 0, -2, 1000, -1000 };
    var out: [4]f32 = @splat(unwritten);
    beta_gate(&out, &beta);
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(out[0]))); // one half
    try expectEqual(@as(u32, 0x3DF4_20A9), @as(u32, @bitCast(out[1]))); // sigmoid(-2)
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[2]))); // open, exactly 1.0
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[3]))); // closed, +0
}
```

## Appendix D: `src/ops/norm_gated.zig` (whole file, 137 lines)

```zig
//! The gated RMSNorm the DeltaNet layer applies to its attention output: build_norm_gated of
//! src/models/qwen4exp.cpp, the norm the model writes as `self.norm(core_attn_out, z)` -- an
//! RMSNorm with a weight row, multiplied element by element by the `sigmoid` of a gate tensor of
//! the same shape. The gate is a `sigmoid` and not a `silu`: that is the one numerical difference
//! the reference's own comment names between this layer and the next model's version of the step.
//! `@exp` stands in for `expf` here as it does in `src/ops/hyper.zig`: the two disagree on a
//! fraction of f32 inputs, and the goldens of `tests/golden/ops/` record no gated norm.

const std = @import("std");
const assert = std.debug.assert;

/// `x` normalized by its own root-mean-square, scaled element by element by `weight`, and gated
/// by the `sigmoid` of `gate`, all written to `out`: the last step of one DeltaNet attention
/// output row. Ported from build_norm_gated of src/models/qwen4exp.cpp -- build_norm with
/// `LLM_NORM_RMS`, then `ggml_sigmoid(gate)`, then `ggml_mul(normalized, gated)` -- over the
/// arithmetic of ggml_compute_forward_rms_norm_f32 of ggml-cpu/ops.cpp.
///
/// One call is one row: the norm reduces over ne[0] alone, so `x`, `weight` and `gate` each hold
/// the same `x.len` elements of one row. `weight` is one row of the `ssm_norm` tensor, broadcast
/// the way ggml broadcasts it; `gate` is the matching slice of `z`. `epsilon` is the model's
/// `layer_norm_rms_epsilon`, unscaled by the row length, unlike `src/ops/l2_norm.zig`.
pub fn norm_gated(
    out: []f32,
    x: []const f32,
    weight: []const f32,
    gate: []const f32,
    epsilon: f32,
) void {
    assert(out.len == x.len); // one output value per input element, no more and no fewer
    assert(weight.len == x.len); // one weight per input element, from the norm's own row
    assert(gate.len == x.len); // and one gate value per input element, from the same index of `z`
    assert(x.len > 0); // the mean has no divisor, and its sum over an empty row is 0
    assert(epsilon > 0.0); // an epsilon of 0 leaves an all-zero row's scale at 1/sqrt(0) = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales the whole row down to zero

    var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
    for (x) |value| sum_squares += @as(f64, value * value); // the f32 product, then widened
    const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(x.len))); // one narrowing
    const scale: f32 = 1.0 / @sqrt(mean + epsilon); // over the epsilon as the model has it
    assert(scale > 0.0); // a zero scale means an infinity upstream

    for (x, weight, gate, 0..) |value, weight_value, gate_value, index| {
        const normalized: f32 = (value * scale) * weight_value; // norm first, then weight
        out[index] = normalized * sigmoid(gate_value); // the gate multiplies last
    }
}

/// `sigmoid(x)`: `1.f/(1.f + expf(-x))` of op_sigmoid of ggml-cpu/unary-ops.cpp, spelled the same
/// in ggml_vec_sigmoid_f32 of ggml-cpu/vec.h. A large negative `x` takes `@exp(-x)` to `inf` and
/// the gate to `+0`, so the element it scales closes to zero rather than to a NaN; a large
/// positive one takes `@exp(-x)` to `0` and the gate to exactly `1.0`. Neither end needs a guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no gated norm of the fixtures below writes: their inputs are all finite and the op only
/// adds, multiplies, exponentiates and divides, so a quiet NaN marks an unwritten output slot.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, which build_norm hands to
/// `ggml_rms_norm` unchanged. Units: none.
const epsilon_model: f32 = 1.0e-6;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

test "a gate of zero halves the normalized row" {
    // The row 3, 4 has mean 12.5, so the scale is 1/sqrt(12.5 + 1e-6) and a weight row of ones
    // leaves the normed row 0.84852809, 1.13137078; sigmoid(0) is 0.5, so each answer is half
    // of its normed value, and with an epsilon of 0 it is one ulp higher.
    const x: [2]f32 = .{ 3, 4 };
    const weight: [2]f32 = .{ 1, 1 };
    const gate: [2]f32 = .{ 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    const expected = [_]u32{ 0x3ED9_3923, 0x3F10_D0C2 }; // 0.42426404 and 0.56568540
    for (out, expected) |value, want| try expectEqual(want, @as(u32, @bitCast(value)));
    // A gate taken as an addend answers 1.34852810, and a `silu` gate answers 0 for both.
}

test "the gate closes one end to zero and keeps the other whole" {
    // sigmoid(-1000) is exactly +0 -- its `exp(1000)` overflows to an infinity -- and
    // sigmoid(1000) is exactly 1.0, so the two elements answer a zero and 4/sqrt(12.5 + 1e-6).
    // The weight of -1 sets the sign of that zero: the graph's order multiplies the normed
    // -0.84852809 by +0, so the sign bit pins the order of the two multiplies.
    const x: [2]f32 = .{ 3, 4 };
    const weight: [2]f32 = .{ -1, 1 };
    const gate: [2]f32 = .{ -1000, 1000 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    try expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(out[0]))); // -0.0, a closed gate
    try expectEqual(@as(u32, 0x3F90_D0C2), @as(u32, @bitCast(out[1]))); // 1.13137078, an open one
}

test "a row of zeros stays zero and never becomes a NaN" {
    // The mean of a zero row is 0 and the model's epsilon of 1e-6 leaves the scale at
    // 1/sqrt(1e-6) = 999.99994, finite, so every output is a positive zero whatever the weight
    // and the gate hold. An epsilon of 0 would put an infinity in that scale and a NaN here.
    const x: [2]f32 = .{ 0, 0 };
    const weight: [2]f32 = .{ 2, 3 };
    const gate: [2]f32 = .{ 0, 20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    for (out) |value| try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(value)));
}

test "the weight pairs with the gate at the same index" {
    // The row 2, 2 has mean 4, so the scale is 1/sqrt(4 + 1e-6) and the normed row is
    // 0.99999988, 0.99999988. sigmoid(20) is exactly 1.0, and sigmoid(-20) is 2.0611537e-09.
    // Reading `weight` as the gate and `gate` as the weight answers 19.0514812 (0x4198_696F).
    const x: [2]f32 = .{ 2, 2 };
    const weight: [2]f32 = .{ 3, 5 };
    const gate: [2]f32 = .{ 20, -20 };
    var out: [2]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, epsilon_model);
    try expectEqual(@as(u32, 0x403F_FFFE), @as(u32, @bitCast(out[0]))); // 2.99999952
    try expectEqual(@as(u32, 0x3231_0D3F), @as(u32, @bitCast(out[1]))); // 1.0305768e-08
    // The gate multiplies last: taking it before the weight answers 0x3231_0D3E, one ulp away.
}

test "this norm's epsilon is not divided by the row length" {
    // The row of four ones has mean 1, so with an epsilon of 1 the scale is 1/sqrt(1 + 1):
    // build_norm hands `f_norm_rms_eps` to ggml as the model has it. build_gdn_l2_norm of
    // src/models/models.h divides its epsilon by the row length first, and that placement puts
    // 0x3F64_F92E on this row. A gate of 20 is a sigmoid of exactly 1.0, so the gate cannot
    // hide where the epsilon sits.
    const x: [4]f32 = .{ 1, 1, 1, 1 };
    const weight: [4]f32 = .{ 1, 1, 1, 1 };
    const gate: [4]f32 = .{ 20, 20, 20, 20 };
    var out: [4]f32 = @splat(unwritten);
    norm_gated(&out, &x, &weight, &gate, 1.0);
    for (out) |value| try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(value)));
    try expect(@as(u32, @bitCast(out[3])) != 0x3F64_F92E); // the other file's epsilon placement
}
```

## Appendix E: `src/ops/delta_net.zig` (whole file, 327 lines)

```zig
//! The recurrent step of the DeltaNet linear attention: one token of the gated delta rule, the
//! graph build_delta_net_autoregressive of src/models/delta-net-base.cpp builds node for node --
//! the same graph tests/golden/gen/gdn_step.c ran to record tests/golden/ops/gdn_step.bin. One
//! value head holds a `head_size` by `head_size` block of state; a step decays that block by
//! `exp(g)`, prices the correction `d` the new value needs against its own key vector, adds the
//! rank-one update `k * d` back in, and reads the output off the block after it.
//!
//! The fold of the key heads is the model's own tiling: value head `h` reads key head
//! `h % key_heads`, the mapping tests/golden/ops/README.md records as "value head h of the file
//! reads key head h mod 2".
//!
//! Both sums are the recorded `ggml_sum_rows` over a whole dimension, which accumulates in
//! `ggml_float` -- `double`, ggml_vec_sum_f32 of ggml-cpu/vec.h -- so each narrows to f32 only at
//! the end, and `exp(g)` is taken in f64 for the same reason: over the gates the generator can
//! draw, f64 `exp` narrowed once agrees with the graph's `expf` where the f32 `@exp` does not.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// One token of the gated delta rule, over every value head at once, in place, no allocation.
///
/// `state` is the state before the step and, when the call returns, the state the next token
/// reads. It holds one `head_size` by `head_size` block per value head, head by head, and a cell
/// of a block sits at `row + column * head_size`: `column` is the dimension the output reads and
/// `row` the dimension both sums run over -- the layout tests/golden/gdn_step_test.zig measured
/// of the recorded bytes, and what ggml_sum_rows of ggml-cpu/ops.cpp reduces.
///
/// `q` and `k` hold `head_size` elements per key head, `v` holds `head_size` per value head, and
/// `g` and `beta` one gate each, for one token. Value head `h` reads key head
/// `h % (q.len / head_size)`. `out` receives one f32 per element of `v`, in the same head-major
/// order, and every one of them is read from the state after the update, never before it.
///
/// `head_size` is the model's `qwen4exp.ssm.state_size`; it arrives as an argument because this
/// area sits below `model`. It is guarded rather than asserted because the division and the fold
/// take it, so a 0 has to be answered before any length is derived from it. The remaining lengths
/// are asserted: they are the tensor shapes the caller read out of the file.
pub fn recurrent_step(
    out: []f32,
    state: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g: []const f32,
    beta: []const f32,
    head_size: u32,
) !void {
    if (head_size == 0) return error.HeadSizeInvalid; // the division below takes it
    const head_elements: u64 = @intCast(head_size); // one head's worth of elements
    const key_heads: u64 = @divTrunc(@as(u64, q.len), head_elements); // whole vectors of `q`
    if (key_heads == 0) return error.NoKeyValueHeads; // the fold below takes it
    const value_heads: u64 = g.len; // one gate pair per value head
    assert(@as(u64, q.len) % head_elements == 0); // `q` holds whole key vectors
    assert(@as(u64, k.len) == q.len); // one key vector of `k` per key head, as for `q`
    assert(@as(u64, beta.len) == value_heads); // one beta per gate
    assert(@as(u64, v.len) == value_heads * head_elements); // one value per element of a head
    assert(@as(u64, out.len) == v.len); // one output value per value
    assert(@as(u64, state.len) == @as(u64, v.len) * head_elements); // a block per value head
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_size))); // the graph's 1/sqrt

    for (0..value_heads) |head| {
        const block: u64 = head_elements * head_elements; // one head's cells
        const state_base: u64 = head * block; // its block, and no other head's
        const key_base: u64 = (head % key_heads) * head_elements; // README's "h mod 2" fold
        const v_base: u64 = head * head_elements; // its `v`, and its place in `out`
        const decay: f32 = @floatCast(@exp(@as(f64, g[head]))); // :339, one f32 per head
        const b: f32 = beta[head]; // :350

        // One column at a time, because a column is the unit `d` prices: the decay, update
        // the output of a column read and write only that column's cells.
        for (0..head_size) |column| {
            const column_elements: u64 = @intCast(column);
            const first: u64 = state_base + column_elements * head_elements; // the column's first
            var dot: f64 = 0; // sum_rows(mul(mul(s, exp(g)), k)) of :339-345
            for (0..head_size) |row| {
                const row_elements: u64 = @intCast(row);
                dot += @as(f64, state[first + row_elements] * decay * k[key_base + row_elements]);
            }
            const need: f32 = v[v_base + column_elements] - @as(f32, @floatCast(dot)); // :349
            const d: f32 = need * b; // :350
            var sum: f64 = 0; // sum_rows(mul(s, q)) of :365-366, over the block :361 wrote
            for (0..head_size) |row| {
                const row_elements: u64 = @intCast(row);
                const decayed: f32 = state[first + row_elements] * decay; // :340, the head's f32
                const updated: f32 = decayed + k[key_base + row_elements] * d; // :359, :361
                state[first + row_elements] = updated; // the state the next token reads
                sum += @as(f64, updated * (q[key_base + row_elements] * scale)); // :321, :366
            }
            out[v_base + column_elements] = @floatCast(sum); // the f64 sum narrows once, :366
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no sum of the fixtures below can produce: every value they hold is a small integer or a
/// product of one with `1/sqrt(2)`, so a slot still carrying this pattern was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the fixture every one-head case shares. `head_two` elements per head, so one
/// value head's block is two columns of two cells, and each of the four cells has its own effect.
const head_two: u32 = 2; // the fixture's `head_size`, in elements
const q_north: [2]f32 = .{ 1, 0 }; // scaled by `1/sqrt(2)` before it reaches `o`
const k_east: [2]f32 = .{ 0, 1 }; // the key vector the dot runs over
const v_pair: [2]f32 = .{ 5, -3 }; // the new value of each of the two columns
const beta_none: [1]f32 = .{0}; // one value head, and none of the update added
const gate_zero: [1]f32 = .{0}; // `exp(0)` is 1 exactly, so the decay moves nothing
const gate_minus_one: [1]f32 = .{-1}; // `exp(-1)` narrowed to one f32

test "beta of zero leaves the state decayed and adds nothing to it" {
    // The block is 1, 2, 3, 4: column 0 holds the cells 1 and 2, column 1 the cells 3 and 4.
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &gate_minus_one,
        &beta_none,
        head_two,
    );
    try expectEqual(@as(u32, 0x3EBC_5AB2), @as(u32, @bitCast(state[0]))); // 1 * exp(-1)
    try expectEqual(@as(u32, 0x3F3C_5AB2), @as(u32, @bitCast(state[1]))); // 2 * exp(-1)
    try expectEqual(@as(u32, 0x3F8D_4406), @as(u32, @bitCast(state[2]))); // 3 * exp(-1)
    try expectEqual(@as(u32, 0x3FBC_5AB2), @as(u32, @bitCast(state[3]))); // 4 * exp(-1)
    try expect(@as(u32, 0x3F80_0000) != @as(u32, @bitCast(state[0]))); // it came with 1
    try expectEqual(@as(u32, 0x3E85_2FC4), @as(u32, @bitCast(out[0]))); // (1 * exp(-1)) * scale
    try expectEqual(@as(u32, 0x3F47_C7A7), @as(u32, @bitCast(out[1]))); // (3 * exp(-1)) * scale
}

test "g of zero with beta of zero leaves the state exactly as it came" {
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &gate_zero,
        &beta_none,
        head_two,
    );
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(state[0]))); // 1, unchanged
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(state[1]))); // 2, unchanged
    try expectEqual(@as(u32, 0x4040_0000), @as(u32, @bitCast(state[2]))); // 3, unchanged
    try expectEqual(@as(u32, 0x4080_0000), @as(u32, @bitCast(state[3]))); // 4, unchanged
    try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(out[0]))); // 1 * (1/sqrt(2))
    try expectEqual(@as(u32, 0x4007_C3B6), @as(u32, @bitCast(out[1]))); // 3 * (1/sqrt(2))
}

test "a zero state and beta of zero answer zero and stay zero" {
    var state: [4]f32 = @splat(0);
    var out: [2]f32 = @splat(unwritten);
    const q_both: [2]f32 = .{ 1, -1 };
    const k_both: [2]f32 = .{ 1, -1 };
    const gate_minus_two: [1]f32 = .{-2};
    try recurrent_step(
        out[0..],
        state[0..],
        &q_both,
        &k_both,
        &v_pair,
        &gate_minus_two,
        &beta_none,
        head_two,
    );
    for (state) |cell| {
        // Zero, and positive zero at that: `-0.0` is a different bit pattern, and the sum of these
        // zeros has no reason to carry a sign.
        try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(cell)));
    }
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
}

test "value head h reads key head h mod key_heads" {
    // Four value heads of two by two, every block the same bytes, and two key heads in `q`.
    var state: [16]f32 = .{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    var out: [8]f32 = @splat(unwritten);
    const q_two_heads: [4]f32 = .{ 1, 0, 0, 1 };
    const k_all_rows: [4]f32 = .{ 1, 1, 1, 1 }; // every row of the dot, for both key heads
    const v_four: [8]f32 = .{ 5, 6, 5, 6, 7, 8, 7, 8 };
    const gates_four: [4]f32 = @splat(0);
    try recurrent_step(
        out[0..],
        state[0..],
        &q_two_heads,
        &k_all_rows,
        &v_four,
        &gates_four,
        &gates_four,
        head_two,
    );
    // A fold that divided instead of taking the remainder would pair head 0 with head 1.
    try expectEqual(@as(u32, @bitCast(out[0])), @as(u32, @bitCast(out[4]))); // head 0 and head 2
    try expectEqual(@as(u32, @bitCast(out[1])), @as(u32, @bitCast(out[5])));
    try expectEqual(@as(u32, @bitCast(out[2])), @as(u32, @bitCast(out[6]))); // head 1 and head 3
    try expectEqual(@as(u32, @bitCast(out[3])), @as(u32, @bitCast(out[7])));
    try expect(@as(u32, @bitCast(out[0])) != @as(u32, @bitCast(out[2]))); // the two key heads
    try expectEqual(@as(u32, 0x3F35_04F3), @as(u32, @bitCast(out[0]))); // 1 * (1/sqrt(2))
    try expectEqual(@as(u32, 0x3FB5_04F3), @as(u32, @bitCast(out[2]))); // 2 * (1/sqrt(2))
    const came: [4]f32 = .{ 1, 2, 3, 4 };
    for (state, 0..) |cell, index| {
        try expectEqual(@as(u32, @bitCast(came[index % 4])), @as(u32, @bitCast(cell)));
    }
}

test "the update feeds the output, so o is read from the state after the step" {
    // Column 0 of the block is the rows 2 and 2, `k` is 1, 0 and `v` is 4, 0, so the dot prices 2
    // and `d` is (4 - 2) * 1 = 2: row 0 of that column gains `1 * 2` and row 1 nothing.
    var state: [4]f32 = .{ 2, 2, 0, 0 };
    var out: [2]f32 = @splat(unwritten);
    const q_row_zero: [2]f32 = .{ 1, 0 };
    const k_row_zero: [2]f32 = .{ 1, 0 };
    const v_four_zero: [2]f32 = .{ 4, 0 };
    const beta_full: [1]f32 = .{1};
    try recurrent_step(
        out[0..],
        state[0..],
        &q_row_zero,
        &k_row_zero,
        &v_four_zero,
        &gate_zero,
        &beta_full,
        head_two,
    );
    try expectEqual(@as(f32, 4), state[0]); // 2 + 1 * 2, the rank-one update's own cell
    try expectEqual(@as(f32, 2), state[1]); // 2 + 0 * 2, `k`'s zero row adds nothing
    try expectEqual(@as(f32, 0), state[2]); // column 1: `v` is 0 there, so `d` is 0
    try expectEqual(@as(u32, 0x4035_04F3), @as(u32, @bitCast(out[0])));
    try expect(@as(u32, 0x3FB5_04F3) != @as(u32, @bitCast(out[0]))); // the pre-update sum
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // the untouched column
}

test "a head size of 0 and a q with no whole vector are refused, and 1 answers" {
    var state: [4]f32 = .{ 1, 2, 3, 4 };
    var out: [2]f32 = @splat(unwritten);
    const zero_gates: [1]f32 = .{0};
    const no_vectors: [0]f32 = .{}; // no key vector at all, for `q` or for `k`
    const one_element: [1]f32 = .{1}; // one element, one short of the fixture's whole vector
    try expectError(error.HeadSizeInvalid, recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &zero_gates,
        &beta_none,
        0,
    ));
    // No `q` at all: the fold has no divisor, so the other guard answers it.
    try expectError(error.NoKeyValueHeads, recurrent_step(
        out[0..],
        state[0..],
        &no_vectors,
        &no_vectors,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ));
    // Both at once answers the earlier guard's error, which is what pins their order.
    try expectError(error.HeadSizeInvalid, recurrent_step(
        out[0..],
        state[0..],
        &no_vectors,
        &no_vectors,
        &v_pair,
        &zero_gates,
        &beta_none,
        0,
    ));
    // One element short of a whole key vector is the same refusal, not a partial vector.
    try expectError(error.NoKeyValueHeads, recurrent_step(
        out[0..],
        state[0..],
        &one_element,
        &one_element,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ));
    // A refusal writes nothing: `out` still holds the pattern no sum can produce.
    for (out) |value| {
        try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }
    // The smallest legal shape: `d` is (5 - 2) * 0.5 = 1.5, the cell becomes 3.5, and `o` is it.
    var one_state: [1]f32 = .{2};
    var one_out: [1]f32 = @splat(unwritten);
    const one_value: [1]f32 = .{5};
    const half: [1]f32 = .{0.5};
    try recurrent_step(
        one_out[0..],
        one_state[0..],
        &one_element,
        &one_element,
        &one_value,
        &zero_gates,
        &half,
        1,
    );
    try expectEqual(@as(f32, 3.5), one_state[0]);
    try expectEqual(@as(f32, 3.5), one_out[0]);
    // An exhaustive switch: `HeadSizeInvalid` and `NoKeyValueHeads` are the only two members of
    // the op's error set.
    recurrent_step(
        out[0..],
        state[0..],
        &q_north,
        &k_east,
        &v_pair,
        &zero_gates,
        &beta_none,
        head_two,
    ) catch |err| switch (err) {
        error.HeadSizeInvalid => {},
        error.NoKeyValueHeads => {},
    };
}
```

## Appendix F: `src/ops/attention.zig` (whole file, 414 lines)

```zig
//! One query token's gated dense attention over the keys it has cached: the dense attention
//! layer of Qwen3.8-Flash-Next, the graph build_layer_attn of src/models/qwen4exp.cpp builds --
//! its `kq_scale`, its `ggml_sigmoid` gate and the `ggml_mul` after it. The recorded bytes of one
//! token of it are tests/golden/ops/dense_attn.bin, whose generated document
//! tests/golden/ops/README.md states the shapes of a case -- 24 query heads onto 2 KV heads of
//! 256 elements, in groups of 12 -- and this op follows them.
//!
//! The arithmetic runs in the order tests/golden/dense_attn_test.zig re-derives the recorded
//! cases, because tests/golden/ops/README.md records that a plain-f32 version of it sits up to
//! 3984 ulps from ggml's bytes: scores accumulate `total += q[e] * k[e]` in element order over
//! f32, then `total * scale + mask[r]`, as ggml_compute_forward_soft_max_f32 of ggml-cpu/ops.cpp
//! does; the softmax subtracts a row maximum started at `-INFINITY` and sums the exponentials in
//! `ggml_float` (ggml_vec_soft_max_f32 of ggml-cpu/vec.cpp); the values accumulate
//! `total += weight[r] * v[r][e]` in key order, ggml_vec_mad_f32 of ggml-cpu/vec.h; and the gate
//! is `total * (1 / (1 + exp(-gate[e])))`, ggml_vec_sigmoid_f32 of the same header.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// The errors of `attention`: every one is a shape the caller handed, not a value in the tensors.
pub const AttentionError = error{
    /// `head_elements` is 0, and every count below divides by it.
    HeadElementsInvalid,
    /// `mask` holds no key, so there is nothing to attend to and the sum below is 0.
    NoCachedKeys,
    /// `scores` holds fewer slots than `mask` holds keys, so a score would not fit.
    ScratchTooSmall,
    /// Every mask value is hidden, so the softmax would price `exp(-inf - -inf)`, which is NaN.
    AllKeysMasked,
};

/// One query token's gated dense attention over `mask.len` cached keys, bit for bit the
/// reference's. `q` is `query_heads` head vectors of `head_elements` elements, `gate` the same
/// shape as `q`, and `out` is written with one value per element of `q`. `k` and `v` are
/// `kv_heads` KV heads, each holding `mask.len` rows of `head_elements` elements. Query head `h`
/// reads KV head `h / (query_heads / kv_heads)`, the mapping tests/golden/ops/README.md records
/// for this model as query heads 0..11 onto KV head 0 and 12..23 onto KV head 1. `scores` is the
/// caller's scratch and needs `mask.len` slots; it holds the last query head's softmax weights
/// when the call returns. `scale` is the `kq_scale` of build_layer_attn, `1.0f /
/// sqrtf(float(key_length))`, exactly 0.0625 for the 256 elements this model records.
///
/// Preconditions: the shapes above, checked by assertion where they come from tensor lengths and
/// by `AttentionError` where a count or a width divides; nothing is written to `out` on an error.
/// Postcondition: every element of `out` is written, and `scores[0 .. mask.len]` holds the
/// weights that priced it, each in 0 .. 1 and summing to 1 up to rounding.
pub fn attention(
    out: []f32,
    q: []const f32,
    gate: []const f32,
    k: []const f32,
    v: []const f32,
    mask: []const f32,
    scores: []f32,
    scale: f32,
    head_elements: u32,
) AttentionError!void {
    if (head_elements == 0) return error.HeadElementsInvalid; // every count below divides by it
    const elements: u64 = @intCast(head_elements); // one head of `q`, `k`, `v` or `gate`
    const keys: u64 = @intCast(mask.len); // the cached key rows this token reads
    if (keys == 0) return error.NoCachedKeys; // with no key the sum below is 0 and its assert fires
    if (@as(u64, scores.len) < keys) return error.ScratchTooSmall; // one score slot per key
    var mask_top: f32 = -std.math.inf(f32); // the largest mask value; a hidden row is -inf
    for (mask) |value| mask_top = @max(mask_top, value);
    if (!std.math.isFinite(mask_top)) return error.AllKeysMasked; // every key hidden, or one +inf

    assert(@as(u64, q.len) % elements == 0); // `q` is whole head vectors
    const query_heads: u64 = @divTrunc(@as(u64, q.len), elements); // 24 for the recorded case
    const row_elements: u64 = keys * elements; // one KV head's rows, stacked
    assert(@as(u64, k.len) == @as(u64, v.len)); // `k` and `v` are the same shape
    assert(@as(u64, k.len) % row_elements == 0); // `k` and `v` are whole KV heads
    const kv_heads: u64 = @divTrunc(@as(u64, k.len), row_elements); // 2 for the recorded case
    assert(kv_heads > 0); // with no KV head there is no row for any query head
    assert(query_heads % kv_heads == 0); // exact groups, the README's 24 query over 2 KV heads
    assert(@as(u64, out.len) == @as(u64, q.len)); // one output value per element of `q`
    assert(@as(u64, gate.len) == @as(u64, q.len)); // one gate value per output value

    const heads_per_kv: u64 = @divExact(query_heads, kv_heads); // 12 for the recorded case
    const weights = scores[0..keys]; // this head's weights, and nothing past them

    for (0..query_heads) |head| {
        const head_base: u64 = head * elements; // the head's `q`, `gate` and `out` elements
        const kv_base: u64 = (head / heads_per_kv) * row_elements; // its KV head's first row
        var top: f32 = -std.math.inf(f32); // the row maximum starts at -inf
        for (0..keys) |row| {
            const row_base: u64 = kv_base + row * elements; // this key's row in `k`
            var total: f32 = 0; // the dot in f32, over the elements in order
            for (0..elements) |element| {
                total += q[head_base + element] * k[row_base + element];
            }
            weights[row] = total * scale + mask[row]; // scale, then the mask: :5647, :5655
            top = @max(top, weights[row]);
        }
        var sum: f64 = 0; // `ggml_float`: the sum is never f32
        for (0..keys) |row| {
            weights[row] = @exp(weights[row] - top); // the maximum comes off first
            sum += @as(f64, weights[row]); // the exponentials summed in f64, in key order
        }
        assert(sum >= 1.0); // the row holding `top` gives exp(0) = 1, so the divide is real
        const reciprocal: f32 = @floatCast(1.0 / sum); // one narrowing to f32
        for (0..keys) |row| weights[row] *= reciprocal; // the reciprocal reaches every weight
        for (0..elements) |element| {
            var core: f32 = 0; // the weighted sum, ggml_vec_mad_f32 of ggml-cpu/vec.h
            for (0..keys) |row| {
                core += weights[row] * v[kv_base + row * elements + element];
            }
            const index: u64 = head_base + element; // this element of `gate` and `out`
            out[index] = core * (1.0 / (1.0 + @exp(-gate[index]))); // sigmoid, then multiply
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no result of the fixtures below can produce: their values are small integers or
/// products of one with a sigmoid, so a slot still carrying this pattern was never written.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: the fill for a masked key, `attn_mask_hidden` of tests/golden/gen/dense_attn.c.
const hidden: f32 = -std.math.inf(f32);

/// Test helper: the fixture every one-head case shares, at `scale` 0.25 the score of `q_pair`.
const width_two: u32 = 2; // the fixture's `head_elements`, in elements
const q_pair: [2]f32 = .{ 3, 1 }; // one query head
const k_row: [2]f32 = .{ 1, 2 }; // one key row of one KV head
const v_row: [2]f32 = .{ 4, -2 }; // the value row that key reads
const mask_read: [1]f32 = .{0}; // one key, and no mask on it
const gate_zero_pair: [2]f32 = @splat(0); // sigmoid(0) is 0.5 exactly

test "one key answers that key's value times the sigmoid of its gate" {
    const gate_pair: [2]f32 = .{ 0, -2 }; // the second element's gate is not 0
    var scores: [4]f32 = @splat(unwritten); // twice the scratch the call needs
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_pair[0..2],
        k_row[0..2],
        v_row[0..2],
        mask_read[0..1],
        scores[0..4],
        0.25,
        width_two,
    );
    // One visible key: weight exp(1.25 - 1.25) = 1, not the score 1.25 = 0x3FA0_0000.
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(scores[0])));
    // out is `v` times the gate's sigmoid, element by element: 4 * 0.5 and -2 times sigmoid(-2).
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0xBE_74_20A9), @as(u32, @bitCast(out[1])));
    try expect(!std.math.isNan(out[1]) and out[1] != v_row[1]); // the gate moved it off `v`
    for (1..4) |slot| try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(scores[slot])));
    for (out) |value| try expect(!std.math.isNan(value)); // every output slot was written
}

test "equal scores average the values of the key rows that head reads" {
    // Four identical key rows of one KV head: the answer is the mean of the values, at 0.5.
    const k_rows: [8]f32 = .{ 1, 2, 1, 2, 1, 2, 1, 2 }; // four identical rows
    const v_rows: [8]f32 = .{ 1, 0, 3, 0, 5, 0, 7, 0 }; // their values, first column 1 3 5 7
    const mask_four: [4]f32 = @splat(0); // four keys, none hidden
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..8],
        v_rows[0..8],
        mask_four[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    for (scores) |weight| { // every weight is 0.25
        try expectEqual(@as(u32, 0x3E80_0000), @as(u32, @bitCast(weight)));
    }
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1]))); // the second column is 0
}

test "the row maximum comes off every score before the exponential" {
    // The same rows at scores of 1e8 instead of 5: the subtraction leaves exp(0) = 1 each.
    const q_big: [2]f32 = .{ 10000, 0 }; // 10000 * 10000 is 1e8, exact in f32
    const k_rows: [8]f32 = .{ 10000, 1, 10000, 1, 10000, 1, 10000, 1 };
    const v_rows: [8]f32 = .{ 1, 0, 3, 0, 5, 0, 7, 0 };
    const mask_four: [4]f32 = @splat(0);
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);
    try attention(
        out[0..2],
        q_big[0..2],
        gate_zero_pair[0..2],
        k_rows[0..8],
        v_rows[0..8],
        mask_four[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    for (scores) |weight| { // the weights are 0.25 again
        try expectEqual(@as(u32, 0x3E80_0000), @as(u32, @bitCast(weight)));
    }
    // The same mean as the flat case, at the same gate.
    try expectEqual(@as(u32, 0x4000_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    // What the subtraction is for: `exp` of the score itself overflows f32.
    const raw: f32 = 1.0e8;
    try expect(std.math.isInf(@exp(raw)));
}

test "a key masked with minus infinity changes nothing" {
    // Two of four keys hidden, their value rows 100 and 200: unmasked the answer is 94.4.
    const k_four: [8]f32 = .{ 1, 2, 1, 2, 2, 0, 3, 0 }; // rows 2 and 3 have larger dots
    const v_four: [8]f32 = .{ 1, 0, 3, 0, 100, 0, 200, 0 }; // and values that would move the mean
    const mask_half: [4]f32 = .{ 0, 0, hidden, hidden }; // the model's own fill for a hidden key
    const k_two: [4]f32 = .{ 1, 2, 1, 2 };
    const v_two: [4]f32 = .{ 1, 0, 3, 0 };
    const mask_two: [2]f32 = @splat(0);
    var scores: [4]f32 = @splat(unwritten);
    var wide: [2]f32 = @splat(unwritten);
    var short: [2]f32 = @splat(unwritten);
    try attention(
        wide[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_four[0..8],
        v_four[0..8],
        mask_half[0..4],
        scores[0..4],
        1.0,
        width_two,
    );
    try attention(
        short[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_two[0..4],
        v_two[0..4],
        mask_two[0..2],
        scores[0..2],
        1.0,
        width_two,
    );
    for (wide, short) |one, other| { // the two answers are the same bits
        try expectEqual(@as(u32, @bitCast(one)), @as(u32, @bitCast(other)));
    }
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(wide[0]))); // (1+3)/2 = 2, at gate 0.5
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(wide[1])));
    // The hidden rows end up with weight 0 and the visible ones with 0.5.
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(scores[0]))); // 0.5
    try expectEqual(@as(u32, 0x3F00_0000), @as(u32, @bitCast(scores[1])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[2])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[3])));
    try expect(k_four[4] != k_four[0] and v_four[4] != v_four[0]);
}

test "query head h reads KV head h divided by the heads per KV head" {
    // A fold that took the remainder instead of the quotient pairs head 0 with head 2.
    const q_heads: [8]f32 = @splat(1); // every query head the same vector
    const k_heads: [4]f32 = .{ 1, 0, 0, 2 }; // KV head 0's row, then KV head 1's row
    const v_heads: [4]f32 = .{ 2, 0, 0, 4 }; // the value row each group reads
    const gate_heads: [8]f32 = @splat(0);
    var scores: [1]f32 = @splat(unwritten);
    var out: [8]f32 = @splat(unwritten);
    try attention(
        out[0..8],
        q_heads[0..8],
        gate_heads[0..8],
        k_heads[0..4],
        v_heads[0..4],
        mask_read[0..1],
        scores[0..1],
        1.0,
        width_two,
    );
    // Heads 0 and 1 read KV head 0 and answer 2 * 0.5, 0; heads 2 and 3 read KV head 1 and
    // answer 0, 4 * 0.5: what reaches `out` is the value row of the KV head the mapping picked.
    const expected = [_]u32{
        0x3F80_0000, 0x0000_0000, 0x3F80_0000, 0x0000_0000, // heads 0 and 1
        0x0000_0000, 0x4000_0000, 0x0000_0000, 0x4000_0000, // heads 2 and 3
    };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(scores[0])));
}

test "a zero head width, no keys, a short scratch and a hidden row are refused, and 1 answers" {
    // The two rows differ in both operands: the wrong row answers a different value.
    const k_rows: [4]f32 = .{ 1, 0, 0, 1 };
    const v_rows: [4]f32 = .{ 2, 0, 0, 4 };
    const mask_two: [2]f32 = @splat(0); // two keys, neither hidden
    const mask_hidden: [2]f32 = .{ hidden, hidden }; // two keys, both hidden
    const mask_part: [2]f32 = .{ 0, hidden }; // two keys, one of them hidden
    const no_keys: [0]f32 = .{}; // no key at all, for `mask`
    var scores: [4]f32 = @splat(unwritten);
    var out: [2]f32 = @splat(unwritten);

    // The head width is the first guard: this call has an empty `mask` as well.
    try expectError(error.HeadElementsInvalid, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        0,
    ));
    // The key count comes next: a mask scan that ran first would answer `AllKeysMasked`.
    try expectError(error.NoCachedKeys, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        width_two,
    ));
    // One slot short of the two keys this call declares, and `k_rows` is short too.
    try expectError(error.ScratchTooSmall, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_two[0..2],
        scores[0..1],
        1.0,
        width_two,
    ));
    // The same short scratch with every key hidden: the scratch guard runs before the mask scan.
    try expectError(error.ScratchTooSmall, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_hidden[0..2],
        scores[0..1],
        1.0,
        width_two,
    ));
    // A refusal writes nothing: `out` still holds the unwritten pattern.
    for (out) |value| try expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    try attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_part[0..2],
        scores[0..2],
        1.0,
        width_two,
    );
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    try expectError(error.AllKeysMasked, attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        mask_hidden[0..2],
        scores[0..4],
        1.0,
        width_two,
    ));
    // The smallest legal shape: the dot is 2 * 3 = 6, the score at `scale` 0.5 is 3.
    const one_element: [1]f32 = .{2};
    const one_key: [1]f32 = .{3};
    const one_value: [1]f32 = .{7};
    const gate_zero_one: [1]f32 = .{0}; // sigmoid(0) is 0.5
    var one_scores: [1]f32 = @splat(unwritten);
    var one_out: [1]f32 = @splat(unwritten);
    try attention(
        one_out[0..1],
        one_element[0..1],
        gate_zero_one[0..1],
        one_key[0..1],
        one_value[0..1],
        mask_read[0..1],
        one_scores[0..1],
        0.5,
        1,
    );
    try expectEqual(@as(u32, 0x4060_0000), @as(u32, @bitCast(one_out[0]))); // 3.5
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(one_scores[0]))); // weight 1
    // The last legal call above wrote both slots of `out`.
    try expectEqual(@as(u32, 0x3F80_0000), @as(u32, @bitCast(out[0])));
    try expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(out[1])));
    // An exhaustive switch: the four names above are the whole of the op's error set.
    attention(
        out[0..2],
        q_pair[0..2],
        gate_zero_pair[0..2],
        k_rows[0..4],
        v_rows[0..4],
        no_keys[0..0],
        scores[0..4],
        1.0,
        width_two,
    ) catch |err| switch (err) {
        error.HeadElementsInvalid => {},
        error.NoCachedKeys => {},
        error.ScratchTooSmall => {},
        error.AllKeysMasked => {},
    };
}
```

## Appendix G: `src/ops/hyper.zig` (whole file, 332 lines)

```zig
//! The four elementwise stages of a hyper-connection block, the steps build_hc_mix and
//! build_hc_combine of src/models/qwen4exp.cpp put between their projections: a grouped
//! RMSNorm, a `silu`, the gated mean over the streams, and the combine that adds a block's
//! output back to them. The stage boundaries of all four are tests/golden/ops/hc_mix.bin,
//! whose generated document tests/golden/ops/README.md states the widths -- 4 streams of
//! 2 560 elements, low rank of 320.
//!
//! The arithmetic is the recorded graph's, and its `exp` is the one thing that cannot match
//! bit for bit: the recorded bytes take `expf` of op_sigmoid of ggml-cpu/unary-ops.cpp and
//! of ggml_silu_f32 of ggml-cpu/vec.h, whose `__SSE2__` form ggml_vec_silu_f32 of
//! ggml-cpu/vec.cpp runs through the `ggml_v_expf` polynomial. Both `exp`s here are Zig's
//! `@exp`, so only the two activations differ from the recorded bytes.

const std = @import("std");
const assert = std.debug.assert;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;

/// The errors of the four ops: every one is a count or a length the caller handed.
pub const HyperError = error{
    /// `stream_count` is 0: the stream width and the graph's `1/stream_count` divide by it.
    StreamCountInvalid,
    /// A section holds no elements at all, or its length is not a whole number of
    /// `stream_count` streams; an empty stream has no mean, its scale is NaN.
    StreamShapeInvalid,
};

/// `sigmoid(x)`, the gate of the non-fused path: `1.f/(1.f + expf(-x))` of op_sigmoid of
/// ggml-cpu/unary-ops.cpp; `+0` at one end and exactly `1.0` at the other need no guard.
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// `silu(x)`: `x/(1.0f + expf(-x))` of ggml_silu_f32 of ggml-cpu/vec.h.
fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

/// One RMSNorm per stream, each scaled by its own gamma: the normed streams the mix starts
/// with, written to `out`. `x`, `gamma` and `out` each hold `stream_count` streams of equal
/// length, stream `s` at `s * width` with `width = x.len / stream_count`. The grouping is the
/// width of the reduction: `ggml_rms_norm` reduces over `ne[0]` only, so each stream is
/// normalized on its own. Its scale is ggml's -- squares summed in `f64`, each product in
/// f32, the mean narrowed once, one element `(x[i] * scale) * gamma[i]`, the order
/// `src/ops/rms_norm.zig` keeps. `epsilon` is the model's `attention.layer_norm_rms_epsilon`.
pub fn grouped_norm(
    out: []f32,
    x: []const f32,
    gamma: []const f32,
    epsilon: f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // the width below divides by it
    if (x.len == 0 or x.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(out.len == x.len); // one output value per input element
    assert(gamma.len == x.len); // and one gamma per input element
    assert(epsilon > 0.0); // a zero epsilon leaves an all-zero stream's scale at 1/0 = inf
    assert(std.math.isFinite(epsilon)); // an infinite epsilon scales a whole stream to zero

    const streams: u64 = stream_count;
    const width: u64 = @divExact(@as(u64, x.len), streams); // one stream's elements
    for (0..streams) |stream| {
        const base: u64 = stream * width; // this stream's elements, and no other stream's
        var sum_squares: f64 = 0.0; // ggml's `ggml_float`, wider than the f32 squares it adds
        for (0..width) |element| {
            const value = x[base + element];
            sum_squares += @as(f64, value * value); // the product is f32, the sum is not
        }
        const mean: f32 = @floatCast(sum_squares / @as(f64, @floatFromInt(width)));
        const scale: f32 = 1.0 / @sqrt(mean + epsilon);
        assert(scale > 0.0); // ggml's own postcondition: a zero scale means an infinity came in
        for (0..width) |element| {
            out[base + element] = (x[base + element] * scale) * gamma[base + element];
        }
    }
}

/// The mix's low-rank activation: `silu` of the down projection's result scaled by `1.0f/hc`,
/// written to `out` over `lo.len` elements; it is the operand of the up projection. The
/// scale comes first -- `ggml_vec_scale_f32`, then `silu` -- so an un-scaled `lo` differs.
pub fn low_rank_activation(out: []f32, lo: []const f32, stream_count: u32) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // the scale below divides by it
    assert(out.len == lo.len); // one output value per element of the projection's result

    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // the graph's 1.0f/hc
    assert(inverse > 0.0 and inverse <= 1.0); // the reciprocal of a count of 1 or more
    for (0..lo.len) |index| {
        out[index] = silu(lo[index] * inverse); // scaled first, then `silu`, never the reverse
    }
}

/// The gated mean of the mix: every stream scaled by `sigmoid` of the up projection's gate and
/// averaged over the streams, written as one vector of `out.len` elements; `xn` and `gate` each
/// hold `stream_count` streams of `out.len` elements, stream `s` at `s * out.len`.
/// build_hc_mix adds streams 1, 2 and 3 to stream 0's view, then scales the sum once.
pub fn gate_and_mean(
    out: []f32,
    xn: []const f32,
    gate: []const f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // no stream to start the sum at
    if (out.len == 0 or xn.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(xn.len == gate.len); // one gate value per normed element
    assert(xn.len == out.len * stream_count); // whole streams of exactly `out.len` elements

    const width: u64 = @intCast(out.len); // one stream's elements, the output's length
    const streams: u64 = stream_count;
    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // one scale for the mean
    for (0..width) |element| {
        var total: f32 = 0.0; // stream 0's gated value, then 1, 2, 3 in that order
        for (0..streams) |stream| {
            const at: u64 = stream * width + element;
            total += xn[at] * sigmoid(gate[at]); // the whole tensor is gated before it is summed
        }
        out[element] = total * inverse; // one scale for the whole mean
    }
}

/// The combine: a block's output added back to every stream, each stream scaled by its own
/// `2 * sigmoid(inject / hc)`. `out` and `residual` each hold `stream_count` streams of
/// `block.len` elements, stream `s` at `s * block.len`; `inject` holds one value per stream.
/// The weight is the `ggml_scale(ggml_sigmoid(ggml_scale(inject, 1.0f/hc)), 2.0f)` of
/// build_hc_combine, so an all-zero `inject` leaves every weight at 1.
pub fn combine(
    out: []f32,
    residual: []const f32,
    block: []const f32,
    inject: []const f32,
    stream_count: u32,
) HyperError!void {
    if (stream_count == 0) return error.StreamCountInvalid; // no stream to scale, no row to write
    if (out.len == 0 or out.len % stream_count != 0) return error.StreamShapeInvalid;
    assert(residual.len == out.len); // one residual per output element
    assert(inject.len == stream_count); // one inject value per stream
    assert(block.len * stream_count == out.len); // the block row, repeated over every stream

    const width: u64 = @intCast(block.len); // one stream's elements, the block row's length
    const streams: u64 = stream_count;
    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(stream_count)); // inject first, then sigmoid
    for (0..streams) |stream| {
        const weight: f32 = 2.0 * sigmoid(inject[stream] * inverse);
        const base: u64 = stream * width; // this stream's elements
        for (0..width) |element| {
            out[base + element] = residual[base + element] + block[element] * weight;
        }
    }
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// What no op here can write: every fixture value below is a small integer or a product of one
/// with a sigmoid, so a slot still holding this pattern was never written by the op.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));
/// The bits of `unwritten`, for the calls that must leave a buffer untouched.
const unwritten_bits: u32 = 0xFFFF_FFFF;
/// The model's `qwen4exp.attention.layer_norm_rms_epsilon`, `1e-06`, the epsilon of both
/// recorded cases. Units: none.
const epsilon_model: f32 = 1.0e-6;
/// Hyper-connection streams of the model, `qwen4exp.hyper_connection.count`. Units: streams.
const streams_model: u32 = 4;

test "two streams of different size are each normalized on their own" {
    // Two streams of two elements, the second a thousand times the first.
    const x: [4]f32 = .{ 3, 4, 3000, 4000 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    const expected = [_]u32{ 0x3F59_3923, 0x3F90_D0C2, 0x3F59_3924, 0x3F90_D0C3 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // One mean over all four elements (6 250 006) would answer 0.0011999995 here.
    try expect(out[0] > 0.8 and out[0] < 0.9);
    try expect(out[2] > 0.8 and out[2] < 0.9);
    try expect(x[2] == 1000 * x[0] and x[3] == 1000 * x[1]);
}

test "each stream is scaled by its own row of gamma" {
    // Both streams share one rms scale here, so only the gamma row can move the answers.
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = .{ 2, 3, 5, 7 };
    var out: [4]f32 = @splat(unwritten);
    try grouped_norm(&out, &x, &gamma, epsilon_model, 2);
    const expected = [_]u32{ 0x3FD9_3923, 0x4059_3923, 0x4087_C3B6, 0x40FD_6D54 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    // One gamma row shared by both streams would answer 1.6970562 and 3.3941123 twice.
    try expect(gamma[0] != gamma[2] and gamma[1] != gamma[3]);
    try expect(out[2] > out[0] and out[3] > out[1]);
}

test "a zero stream count, an empty stream and a part stream are refused" {
    const x: [4]f32 = .{ 3, 4, 3, 4 };
    const gamma: [4]f32 = @splat(1);
    var out: [4]f32 = @splat(unwritten);
    const empty_x = x[0..0]; // an empty section
    const empty_gamma = gamma[0..0]; // and its gamma row, the same length
    // The count is 0 as well as the section empty: the count's guard runs first.
    try expectError(
        error.StreamCountInvalid,
        grouped_norm(&out, empty_x, empty_gamma, epsilon_model, 0),
    );
    // The count is fine and the section is empty: an empty stream has no mean.
    try expectError(
        error.StreamShapeInvalid,
        grouped_norm(&out, empty_x, empty_gamma, epsilon_model, 2),
    );
    // Five elements over two streams is not a whole number of streams.
    const odd: [5]f32 = .{ 3, 4, 5, 6, 7 };
    try expectError(error.StreamShapeInvalid, grouped_norm(&out, &odd, &odd, epsilon_model, 2));
    // And the count wider than the fixture's: 4 elements over 3 streams leaves remainder 1.
    try expectError(error.StreamShapeInvalid, grouped_norm(&out, &x, &gamma, epsilon_model, 3));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the mean of four equal streams is that stream gated" {
    // Four streams of the same two elements, gated by `0` in 0 and 2, `20` in 1 and 3.
    const xn: [8]f32 = .{ 4, -8, 4, -8, 4, -8, 4, -8 }; // stream s at s * 2
    const gate: [8]f32 = .{ 0, 0, 20, 20, 0, 0, 20, 20 };
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 3), out[0]); // 0.75 * 4
    try expectEqual(@as(f32, -6), out[1]); // 0.75 * -8
    try expect(xn[0] == xn[2] and xn[1] == xn[3]);
    try expect(gate[0] != gate[2]);
}

test "the mean adds stream 0 first, then 1, 2 and 3" {
    // Gated values 1e8, 1, -1e8 and 1: stream 0's 1e8 swallows the 1 added after it, so the
    // mean is 0.25; adding the cancelling streams first keeps both ones and answers 0.5.
    const xn: [8]f32 = .{ 1.0e8, -1.0e8, 1, -1, -1.0e8, 1.0e8, 1, -1 };
    const gate: [8]f32 = @splat(20);
    var out: [2]f32 = @splat(unwritten);
    try gate_and_mean(&out, &xn, &gate, streams_model);
    try expectEqual(@as(f32, 0.25), out[0]);
    try expectEqual(@as(f32, -0.25), out[1]);
    try expectEqual(@as(f32, 0), xn[0] + xn[4]);
}

test "a zero stream count, an empty vector and a part stream are refused by the mean" {
    const xn: [4]f32 = @splat(1);
    const gate: [4]f32 = @splat(0);
    var out: [2]f32 = @splat(unwritten);
    // Count 0 first: the shape guard below would take its lengths modulo 0.
    const odd: [5]f32 = @splat(1);
    try expectError(error.StreamCountInvalid, gate_and_mean(out[0..1], odd[0..4], odd[0..4], 0));
    // An output vector of no elements: nothing to write, and no width to index a stream by.
    try expectError(error.StreamShapeInvalid, gate_and_mean(out[0..0], &xn, &gate, 2));
    // Four elements over two streams is a whole number, and five over two is not.
    try expectError(error.StreamShapeInvalid, gate_and_mean(out[0..1], odd[0..5], odd[0..5], 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "the activation divides by the stream count before its silu" {
    // `lo` of 4, -4 and 0 over four streams: each is scaled to 1, -1 and 0 before `silu`.
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try low_rank_activation(&out, &lo, streams_model);
    const expected = [_]u32{ 0x3F3B_26A8, 0xBE89_B2B1, 0x0000_0000 };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    try expectEqual(@as(f32, 0), out[2]);
    try expect(out[1] > -1 and out[1] < 0);
}

test "a zero stream count is refused by the activation, and it writes nothing" {
    const lo: [3]f32 = .{ 4, -4, 0 };
    var out: [3]f32 = @splat(unwritten);
    try expectError(error.StreamCountInvalid, low_rank_activation(&out, &lo, 0));
    // One stream is legal: its reciprocal is 1.0, so the row is activated unscaled.
    var single: [3]f32 = @splat(unwritten);
    try low_rank_activation(&single, &lo, 1);
    try expectEqual(@as(u32, 0x407B_6541), @as(u32, @bitCast(single[0])));
    // The count is the op's only divisor, and an empty row is legal: it writes nothing.
    try low_rank_activation(out[0..0], lo[0..0], streams_model);
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}

test "an all-zero inject makes the combine a plain residual add" {
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    try expectEqual(@as(f32, 13), out[0]);
    try expectEqual(@as(f32, 24), out[1]);
    try expectEqual(@as(f32, 13), out[2]);
    try expectEqual(@as(f32, 24), out[3]);
    try expectEqual(@as(f32, 0), out[0] - out[2]);
}

test "each stream's weight is its own inject's" {
    // The same operands with injects of 1000 and -1000: `sigmoid(500)` is exactly 1.0.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = .{ 1000, -1000 };
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    try expectEqual(@as(f32, 16), out[0]); // 10 + 3 * 2.0
    try expectEqual(@as(f32, 28), out[1]); // 20 + 4 * 2.0
    try expectEqual(@as(f32, 10), out[2]); // 10 + 3 * 0.0
    try expectEqual(@as(f32, 20), out[3]); // 20 + 4 * 0.0
    // Both ends of `sigmoid` are exact, so the two weights are 2.0 and 0.0 and not a rounding.
    try expect(out[0] > out[2]);
}

test "the weight is 2*sigmoid(inject/hc), not sigmoid(2*inject/hc)" {
    // Scale, then sigmoid, then scale again -- on an inject of 4 over two streams.
    const residual: [4]f32 = .{ 10, 20, 10, 20 };
    const block: [2]f32 = .{ 3, 4 };
    const inject: [2]f32 = .{ 4, 4 };
    var out: [4]f32 = @splat(unwritten);
    try combine(&out, &residual, &block, &inject, 2);
    const expected = [_]u32{ 0x4174_8E78, 0x41D8_5EFA, 0x4174_8E78, 0x41D8_5EFA };
    for (out, 0..) |value, index| try expectEqual(expected[index], @as(u32, @bitCast(value)));
    try expect(out[0] > 15 and out[0] < 16);
    try expect(out[1] > 27 and out[1] < 28);
}

test "a zero stream count, empty streams and a part vector are refused by the combine" {
    const residual: [4]f32 = @splat(1);
    const block: [2]f32 = @splat(1);
    const inject: [2]f32 = @splat(0);
    var out: [4]f32 = @splat(unwritten);
    // Count 0 with a part vector as well: the count's guard runs before the length check.
    var part: [3]f32 = @splat(unwritten); // an output vector that is not a whole number of streams
    try expectError(error.StreamCountInvalid, combine(&part, &residual, &block, &inject, 0));
    try expectError(error.StreamShapeInvalid, combine(out[0..0], &residual, &block, &inject, 2));
    // Three elements over two streams is not a whole number of streams, whatever `block` is.
    try expectError(error.StreamShapeInvalid, combine(&part, &residual, &block, &inject, 2));
    for (out) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
    for (part) |value| try expectEqual(unwritten_bits, @as(u32, @bitCast(value)));
}
```
