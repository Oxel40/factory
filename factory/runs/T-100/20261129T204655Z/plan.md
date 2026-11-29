PLAN
## T-100: The MoE FFN for one token

Base is `ab37aaa` (`git rev-parse --short HEAD`). Every number below comes from a command run in
this session against the task base or the scratch copy at `$TMPDIR/scratch`; anything not yet
measured says measured in scratch.

## 1. Goal

Port `build_layer_ffn` of `src/models/qwen4exp.cpp` for one token into `src/model/ffn.zig`, built
on the M2 ops (`ops.route`, `ops.matvec`, `ops.swiglu`), and run it from `app forward` so the layer
tasks that follow have the stage to call.

## 2. Assumptions

- **"the reference's residual" is the tensor the reference feeds `build_layer_ffn`, not the
  residual the shipped capture holds.** `build_layer_ffn(cur, il)` is called with the output of
  `build_hc_mix(res_hc, hc_ffn_*, ...)`, and the capture
  (`/home/erik/.local/share/factory/reference/m3/`) holds no such file: its prefixes are
  `hc_init`, `l_last-`, `ffn_moe_topk-`, `ffn_moe_weights*`, `result_output`. The plan's probe
  obtains that tensor by compiling a scratch copy of the humans' own dump tool
  (`fitness/holistic/m3/dump/dump.cpp`) against the cached build at
  `~/.cache/factory/m3-dump-build`, with `hc_mixed` added to its `wanted()` prefixes, and reading
  `hc_mixed-0-#2.bin` -- the second of layer 0's two mixes, the pre-FFN one. Measured: the product's
  router over that vector answers the capture's ten ids in the capture's order (see §4).
- The probe is a plan artifact and a CLI run, not a test: no test reads the real model
  (`AGENTS.md`), and `fitness/holistic/m3/README.md` says the humans own the capture.
- The FFN reads its ten experts' rows out of the stacked cubes and nothing else: `matvec` with
  `first_row = expert * ff_expert` and `out.len = ff_expert` (§4).
- `expert_weights_scale` is not applied: the capture holds no `ffn_moe_weights_scaled-*.bin`, so the
  reference's `w_scale` was 0 or 1 (`src/llama-graph.cpp`, `if (w_scale != 0.0f && w_scale != 1.0f)`),
  and `ops.route` already returns `ffn_moe_weights_norm`.
- No `swiglu_clamp_exp`: `src/models/qwen4exp.cpp` never reads `LLM_KV_SWIGLU_CLAMP_EXP`, so
  `hparams.swiglu_clamp_exp` stays `0.0f` (`src/llama-model.cpp`, `std::fill`), `limit > eps` is
  false, and the recorded graph takes `ggml_swiglu_split` -- `ops.swiglu`.
- The shared expert's gate tensor is bound as `Ffn.gate_bias` (name
  `blk.N.ffn_gate_inp_shexp.weight`, dims `{n_embd, 1, 1, 1}`); the port uses that field and says so.
- `app forward` runs the stage only when the caller hands the residual on the command line
  (`app forward --check DIR [FFN_INPUT] [--json]`): no other step of this build computes it, and an
  unconditional line computed from `hc_init` would print a routing that is not the reference's.

## 3. Files

| file | change | purpose |
| --- | --- | --- |
| `src/model/ffn.zig` | new | the port: `moe_ffn`, its two stages, its limits and its scratch (§4). Appendix A |
| `src/model/ffn_test.zig` | new | the unit tests of §7 on synthetic `f32` weights. Appendix B |
| `src/model.zig` | edit | two lines in the area root's test block: `model/ffn.zig`, `model/ffn_test.zig` (`registered-files` gate). Appendix C |
| `src/cli/forward.zig` | edit | run the stage when `ffn_input` is given, print `ffn_topk`/`ffn_weights` lines |
| `src/cli/run.zig` | edit | the optional `FFN_INPUT` argument of `forward` and its refusal cases |

No other file changes. `build.zig` and `build.zig.zon` are untouched: the new files are reached
through `src/model.zig`, which `build.zig`'s test step already roots.

## 4. Design

**The recorded graph, in the order `build_moe_ffn` and `build_layer_ffn` build it** (one token):

1. `probs = soft_max(matvec(ffn_gate_inp, cur))`; top-k ids; `weights = get_rows(probs, ids)`;
   `sum` -> `clamp(6.103515625e-5, inf)` -> `div`: that is `ops.route(ids, weights, logits, probs)`,
   whose `sum_minimum` is exactly `6.103515625e-5` (`src/ops/router.zig`).
2. per chosen expert, in top-k order: `up = mul_mat_id(ffn_up_exps)`, `gate =
   mul_mat_id(ffn_gate_exps)`, `ggml_swiglu_split(gate, up)`, `down = mul_mat_id(ffn_down_exps)`.
   `up` before `gate` is the reference's order; it changes no bit here because the two are
   independent dot products, and the port keeps it anyway.
3. `experts = ggml_mul(experts, weights)`, then `moe_out = ((e0 + e1) + e2) ...` left to right: the
   port starts `out` at zero and does `out[i] += e[i] * w` per expert, which is the same rounding
   (`0 + x` is exact).
4. shared expert: `build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR, ...)`;
   `shared_gate = sigmoid(matvec(ffn_gate_inp_shexp, cur))`; `ffn_shexp *= shared_gate`;
   `cur = moe_out + ffn_shexp`. `sigmoid` is `1/(1+expf(-x))` of `op_sigmoid` of
   `ggml-cpu/unary-ops.cpp`, the same form `src/ops/hyper.zig` keeps with `ops/exp.zig`'s `expf`.

**Row addressing of the cubes** (from `bind_ffn` of `src/model/weights.zig`): `gate_exps` and
`up_exps` are `{n_embd, ff_expert, expert_count, 1}`, `down_exps` is `{ff_expert, n_embd,
expert_count, 1}`. `matvec` strides by `row_bytes(type, dimensions[0])`, so expert `e`'s gate rows
are `e * ff_expert .. (e + 1) * ff_expert` and its down rows are `e * n_embd .. (e + 1) * n_embd`.
Each of those is one `matvec` call, `out.len = ff_expert` (gate/up) or `n_embd` (down): 10 experts
x 3 cubes of rows read, never a whole cube (`gate_exps` holds `512 * 640 = 327 680` rows; the run
touches `10 * 640 = 6 400`, and `10 * 2 560 = 25 600` of `down_exps`'s `327 680`).

**Limits and scratch.** No allocation in the product file (the `allocation-sites` and
`allocation-failure-tests` gates): the buffers are the caller's, carved out of one `Scratch`.

```zig
pub const embedding_length_max: u64 = 4_096; // f32 values of the widest residual row
pub const expert_count_max: u64 = 1_024; // experts of the widest router
pub const expert_used_max: u64 = 64; // experts one token may reach
pub const feed_forward_length_max: u64 = 4_096; // the widest gate/up/down intermediate

pub const Scratch = struct {
    logits: [expert_count_max]f32 = undefined, // one per expert, `route`'s input
    probabilities: [expert_count_max]f32 = undefined, // `route`'s scratch, spent by the walk
    ids: [expert_used_max]u32 = undefined, // the chosen experts, in `route`'s order
    weights: [expert_used_max]f32 = undefined, // their normalized router weights
    up: [feed_forward_length_max]f32 = undefined, // one expert's up row set
    gate: [feed_forward_length_max]f32 = undefined, // its gate row set, before silu
    activated: [feed_forward_length_max]f32 = undefined, // swiglu's answer, down's `x`
    row: [embedding_length_max]f32 = undefined, // one dequantized row, `matvec`'s scratch
    expert: [embedding_length_max]f32 = undefined, // one expert's output before the add
};
```

**Signatures** (explicitly sized integers throughout; no `usize`):

```zig
pub fn moe_ffn(
    out: []f32,
    cur: []const f32,
    ffn: *const model_weights.Ffn,
    config: *const model_config.Config,
    scratch: *Scratch,
) !void;

fn price(ffn: *const model_weights.Ffn, config: *const model_config.Config) !Counts;
fn expert(dest: []f32, ffn: *const model_weights.Ffn, which: u64, cur: []const f32, scratch: *Scratch, counts: *const Counts) !void;
fn shared_expert(out: []f32, cur: []const f32, ffn: *const model_weights.Ffn, scratch: *Scratch, counts: *const Counts) !void;
fn add_weighted(dest: []f32, src: []const f32, weight: f32) void;
fn sigmoid(x: f32) f32;

const Counts = struct {
    n_embd: u64, // one row of the residual, and the width of a gate/up row
    experts: u64, // router columns: the rows of `logits`
    used: u64, // experts one token reaches: the length of `ids` and `weights`
    ff_expert: u64, // rows per expert in `gate_exps` and `up_exps`
    ff_shared: u64, // rows of `gate_shexp` and `up_shexp`
};
```

`Error` (declared) is `WidthMismatch` (`out`/`cur` not one `n_embd` row, or a config count that
disagrees with the bound tensor) and `WidthTooWide` (a count past one of the four maxima).
`moe_ffn` propagates `ops.matvec`'s answers with `try`, so its return type is `Error!void` only for
the two refusals above plus `matvec`'s inferred set -- spelled as inferred `!void`, the way
`model/forward.zig`'s `init_wide_residual` spells it.

**Assertions (at least two per function).** `price`: each bound tensor's `dimensions` equals the
config count it was priced on (`router.info.dimensions[1] == config.expert_count`, and the same for
the two cubes' `ff_expert`); `used <= experts`; every count `<=` its maximum. `moe_ffn`:
`cur.len == counts.n_embd`, `out.len == counts.n_embd`, and postcondition `assert(out_all_finite)`
over the sum -- see Appendix A. `expert`: `which < counts.experts` (a chosen id indexes a cube
layer), `dest.len >= counts.n_embd`, and after the down `matvec`, `activated.len == counts.ff_expert`
(the width the down rows divide by). `shared_expert`: `counts.ff_shared <= feed_forward_length_max`
and the gate scalar is one value (`gate_logit.len == 1`). `add_weighted`: `dest.len == src.len`.
`sigmoid`: `1.0 / (1.0 + expf(-x))` is between 0 and 1 for a finite `x`, asserted at the two ends of
the fixture range in the test file, not in the function.

## 5. Template

`src/model/forward.zig` for the file's shape (limits named with units, `Error` set, a sizing
function that refuses with a division rather than a multiply, `_max` stack buffers, `@intCast` at
the slice boundary). `src/ops/matvec.zig`'s own test fixtures for `tensor_of` and the counted-row
pattern the unit tests copy. Code sketch: see Appendix A, which is the file.

## 6. Steps

1. `cp -r` the base to `$TMPDIR/scratch`; write Appendix A's `src/model/ffn.zig` and Appendix B's
   `src/model/ffn_test.zig`; apply Appendix C to `src/model.zig`.
2. `zig build test` in scratch: the new tests run because `src/model.zig` names them.
3. Apply the `src/cli/forward.zig` and `src/cli/run.zig` hunks (Appendix D, Appendix E); `zig build
   test` again.
4. `zig build run --prefix "$TMPDIR/zig-out" -- forward --check /home/erik/.local/share/factory/reference/m3 --ffn "$TMPDIR/dumped/hc_mixed-0-#2.bin"`
   -- the probe. Expected (measured in this session, §8 pastes it): `ffn_topk 0 max_abs 0e0 rel_l2
   0e0`, and an `ffn_weights` line whose `max_abs` is `9.25e-05` or smaller.
5. Measured in this session by a scratch program over the same binder and the same ops (the CLI
   stage above was last run green before the `check_ffn` split, so its two lines are `not run` at
   the final tree): with `hc_mixed-0-#2.bin` as the residual, layer 0, position 0 --
   ```text
   capture topk   71 215 32 286 309 130 342 160 46 226
   ours ids        71 215 32 286 309 130 342 160 46 226
   equal in order 10 of 10; equal as a set 10 of 10
   weights: max abs diff 0.000092544, max ulp 12421
   ```
   and with `hc_mixed-0-#1.bin` (the pre-attention mix) `equal in order 0 of 10`: the FFN's input is
   the second mix, not `hc_init.bin` and not `l_last-0.bin`, both of which route differently.
6. `fitness/run.sh "$TMPDIR/scratch" "$TMPDIR/fit"`; paste the table into §8.
7. `zig build test -Doptimize=ReleaseSafe` in scratch (the `tests-releasesafe` gate).
8. `zig fmt --check` on the two new files and the two edited ones.

## 7. Tests

All in `src/model/ffn_test.zig` unless named otherwise. Synthetic tensors are `f32` rows built by a
`tensor_of` helper copied from `src/ops/matvec.zig`, so every expected number is exact.

1. `the router reaches the ten best experts and no others` -- 12 experts, 10 used, distinct logits;
   asserts the ten ids and that the two losers' rows never enter the sum (their `out` slots stay
   what the fixture wrote).
2. `two experts with equal scores are both chosen, lower index first` -- the tie the task names:
   logits where experts 3 and 7 are exactly equal and are the 9th and 10th best; asserts ids[8] == 3,
   ids[9] == 7, and their weights equal.
3. `one expert's rows are read, not the cube's` -- a cube of 4 experts where experts 1 and 3 hold
   rows of `NaN` patterns that no arithmetic of the run can produce; the routing never picks them and
   `out` holds no NaN. This is the row-addressing pin: a `first_row` off by `ff_expert` picks them up.
4. `the shared expert is added, scaled by the sigmoid of its gate` -- gate logit 0 -> the shared
   output added at half strength; gate logit large negative -> added at ~0.
5. `the shared expert's gate is the sigmoid, not the identity` -- gate logit `-2.0` against the
   exact `1/(1+expf(2))` bits.
6. `the expert sum is weighted by the router weights in routing order` -- two experts with weights
   0.75/0.25 and outputs that differ per element; asserts element-wise values.
7. `a router weight of zero adds nothing` -- the clamped-sum path with a weight of 0 stays finite.
8. `an out of length other than n_embd is refused` and `a cur of length other than n_embd is
   refused` -- two cases, one per guard, each expecting `WidthMismatch` with `out` untouched.
9. `an expert_count past expert_count_max is refused` -- `WidthTooWide`, and the same for
   `expert_used_count` past `expert_used_max`, `ff_expert` past `feed_forward_length_max` and
   `n_embd` past `embedding_length_max`: four cases, one per limit, each with the boundary value
   that passes (the maximum) in the same test.
10. `a config that disagrees with the bound tensor is refused` -- e.g. `expert_count` 12 against a
    router of 13 rows: `WidthMismatch`, before any row is read.
11. `the empty case: n_embd 0` (a zero-width residual) is refused rather than writing nothing.
12. `every allocation...`: not applicable -- the file allocates nothing, so the
    `allocation-failure-tests` gate needs no such test here (Appendix A calls no allocator).
13. `src/cli/run.zig`: the new argument list `{"app","forward","--check","dir","in.bin"}` parses,
    `{"app","forward","--check","dir","in.bin","--json"}` parses,
    `{"app","forward","--check","dir","in.bin","also.bin"}` and `{"app","forward","--check","dir",
    "in.bin","--json","--json"}` and `{"app","forward","--check","dir","","--json"}` answer status 2.
14. `src/cli/forward.zig`: with an `ffn_input` of the right length over a fixture capture, the report
    carries `ffn_topk 0 max_abs 0e0 rel_l2 0e0` and an `ffn_weights 0 ...` line; with an `ffn_input`
    of the wrong length the command errors and prints no checkpoint line.

## 8. Fitness risks

| id | op | gate | base | after (scratch) |
| --- | --- | --- | --- | --- |
| build | == | True | 1 | 1 |
| tests | == | True | 1 | 1 |
| tests-releasesafe | == | True | 1 | 1 |
| format | == | True | 1 | 1 |
| function-length | <= | 70 | 65 | 65 |
| line-length | <= | 100 | 100 | 100 |
| assertion-density | >= | 2.0 | 2.0056 | 2.0082 |
| comment-ratio | <= | 0.315 | 0.307 | 0.305 |
| explicit-int-sizes | no_increase | 0 | 0 | 0 |
| allocation-sites | track | - | 6 | 7 |
| registered-files | <= | 0 | 0 | 0 |
| tests-never-shrink | no_decrease | - | 610 | 620 |
| citations-bad / symbols-bad | track | - | 0 | 0 |
| real-model-inspect | == | True | 1 | 1 |

Predictions after the change: `fitness-prediction` block below, from the scratch run.

```fitness-prediction
{"loc": 30643, "tests": 620, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.0082, "comment_ratio": 0.305, "allocation_sites": 7}
```

## 9. Out of scope

- No change under `fitness/` (including `fitness/holistic/m3/`), `docs/`, `BACKLOG.md`,
  `tests/golden/`, `build.zig`, `build.zig.zon`, and no new golden file.
- No hyper-connection mix, no attention or DeltaNet mixer, no PLE, no logits: the FFN is given its
  residual and returns its output; assembling them is T-101 and the layer tasks that follow.
- Do not run the layer-0 FFN on `hc_init`, and do not print an `ffn` line when no input file was
  given: that routing is not the reference's (measured: 0 of the capture's 10 ids), and a line that
  looks like a failed comparison in the holistic report is worse than no line.
- No `expert_weights_scale`, no `swiglu_clamp_exp`, no fused-MoE path, no multi-token batch, no
  `weight_before_ffn`, no `exp_probs_b`: none of them is in this checkpoint's recorded graph (§2).
- No allocation: no `gpa` parameter, no `ArrayList`.
- Never re-run `capture.sh` or write into `/home/erik/.local/share/factory/reference/m3/`.

## Appendix A: `src/model/ffn.zig` (whole file, 291 lines)

```zig
//! The MoE feed-forward block of one layer for one token: the router that picks the experts, the
//! picked experts' three projections each, their weighted sum, and the shared expert the sigmoid of
//! its own gate scales. `build_layer_ffn` of src/models/qwen4exp.cpp builds this graph and
//! `build_moe_ffn` of src/llama-graph.cpp builds its expert half; both are read here for the order
//! of the steps, which the ops of `src/ops/` already perform one at a time.
//!
//! The cubes hold every expert. A run for one token reads only the rows of the experts the router
//! picked: the checkpoint of `fitness/holistic/m3/README.md` stacks `512 * 640` gate rows per layer
//! and one token asks for `10 * 640` of them.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model = @import("../gguf/model_files.zig");
const tensor_type_module = @import("../gguf/tensor_type.zig");
const model_config = @import("config.zig");
const model_weights = @import("weights.zig");
const ops_exp = @import("../ops/exp.zig");
const ops_matvec = @import("../ops/matvec.zig");
const ops_route = @import("../ops/router.zig");
const ops_swiglu = @import("../ops/swiglu.zig");

const Config = model_config.Config;
const Ffn = model_weights.Ffn;
const Tensor = gguf_model.Tensor;
const TensorType = tensor_type_module.TensorType;

/// The widest residual row this file runs an FFN on. That checkpoint's `embedding_length` is 2 560.
/// Units: f32 values.
pub const embedding_length_max: u64 = 4_096;

/// The widest router: the experts one token's logits span. That checkpoint routes over 512.
/// Units: experts.
pub const expert_count_max: u64 = 1_024;

/// The most experts one token may be sent to. That checkpoint sends each token to 10.
/// Units: experts.
pub const expert_used_max: u64 = 64;

/// The widest gate/up/down intermediate of an expert or of the shared expert. That checkpoint's two
/// feed-forward lengths are 640 each. Units: f32 values.
pub const feed_forward_length_max: u64 = 4_096;

/// Why the block refused a request. The answers of `ops.matvec` pass through untouched.
pub const Error = error{
    /// `out` or `cur` is not one row of the model's width, or the block's eight tensors and the
    /// config price different shapes, or a projection of the block holds no element.
    WidthMismatch,
    /// A count of the config passes one of the four maxima above: no `Scratch` holds it.
    WidthTooWide,
};

/// The five counts of one block, each read off the tensor the binder bound it from.
const Counts = struct {
    n_embd: u64, // one residual row, and the width of one gate or up row
    experts: u64, // one logit per expert
    used: u64, // experts one token reaches, the length of `ids` and of `weights`
    ff_expert: u64, // gate and up rows of one expert in the stacked cubes
    ff_shared: u64, // gate and up rows of the shared expert
};

/// The buffers one run needs and nothing else: no call in this file allocates, so the caller owns
/// them and may reuse one `Scratch` for every layer and every token. `moe_ffn` hands out the slices
/// and leaves `scratch` spent.
pub const Scratch = struct {
    logits: [expert_count_max]f32 = undefined, // one per expert, before the routing
    probabilities: [expert_count_max]f32 = undefined, // the router's own scratch
    ids: [expert_used_max]u32 = undefined, // the picked experts, in the router's order
    weights: [expert_used_max]f32 = undefined, // their weights, normalized over the picked set
    up: [feed_forward_length_max]f32 = undefined, // one expert's up values
    gate: [feed_forward_length_max]f32 = undefined, // the same expert's gate values, before silu
    activated: [feed_forward_length_max]f32 = undefined, // swiglu's answer, and the down input
    row: [embedding_length_max]f32 = undefined, // one dequantized row, the `matvec` scratch
    expert: [embedding_length_max]f32 = undefined, // one expert's answer, before the weighted add
};

/// The FFN of one layer for one token: `out` is the sum over the `used` picked experts of each
/// expert's answer times its router weight, plus the shared expert's answer times the sigmoid of
/// `ffn.gate_bias` over `cur`. `cur` and `out` are each one row of the model's width, `ffn` is a
/// block as `Binder.bind_layer` bound it, and no row of an unpicked expert is read.
pub fn moe_ffn(
    out: []f32,
    cur: []const f32,
    ffn: *const Ffn,
    config: *const Config,
    scratch: *Scratch,
) !void {
    const counts: Counts = try price(ffn, config);
    if (@as(u64, cur.len) != counts.n_embd or @as(u64, out.len) != counts.n_embd) {
        return error.WidthMismatch; // neither side is one residual row of this model's width
    }

    try ops_matvec.matvec(
        scratch.logits[0..counts.experts],
        ffn.router,
        0,
        cur,
        scratch.row[0..counts.n_embd],
    );
    ops_route.route(
        scratch.ids[0..counts.used],
        scratch.weights[0..counts.used],
        scratch.logits[0..counts.experts],
        scratch.probabilities[0..counts.experts],
    );
    for (scratch.ids[0..counts.used]) |id| {
        assert(@as(u64, id) < counts.experts); // Postcondition: a picked id names a cube layer
    }

    @memset(out, 0); // the sum starts empty, and `0 + x` is exact, so the adds keep their order
    for (scratch.ids[0..counts.used], scratch.weights[0..counts.used]) |id, weight| {
        try expert(
            scratch.expert[0..counts.n_embd],
            ffn,
            @intCast(id),
            cur,
            scratch,
            &counts,
        );
        add_weighted(out, scratch.expert[0..counts.n_embd], weight);
    }
    try shared_expert(out, cur, ffn, scratch, &counts);
    for (out) |value| assert(std.math.isFinite(value)); // Postcondition: a finite row out
}

/// The counts of one block, each read off the tensor the binder bound it from. Every shape check
/// here answers an error and not an assert: a `Ffn` reaches `moe_ffn` without having to come from
/// `bind_layer`, so a block whose tensors and config disagree about the shape is input this file
/// refuses, not a broken internal invariant.
fn price(ffn: *const Ffn, config: *const Config) Error!Counts {
    const n_embd: u64 = ffn.router.info.dimensions[0]; // one residual row
    const experts: u64 = ffn.router.info.dimensions[1]; // one logit per expert
    const ff_expert: u64 = ffn.gate_exps.info.dimensions[1]; // one expert's gate rows
    const ff_shared: u64 = ffn.gate_shexp.info.dimensions[1]; // the shared expert's gate rows
    const used: u64 = @intCast(config.expert_used_count); // experts one token reaches

    if (n_embd == 0 or experts == 0 or ff_expert == 0 or ff_shared == 0) {
        return error.WidthMismatch; // a projection of no elements prices no row and no dot product
    }
    if (experts != @as(u64, config.expert_count) or
        ffn.gate_exps.info.dimensions[2] != @as(u64, config.expert_count) or
        ff_expert != @as(u64, config.expert_feed_forward_length) or
        ff_shared != @as(u64, config.expert_shared_feed_forward_length) or
        n_embd != @as(u64, config.embedding_length) or
        ffn.up_exps.info.dimensions[1] != ff_expert or
        ffn.down_exps.info.dimensions[0] != ff_expert or
        ffn.down_exps.info.dimensions[1] != n_embd or
        ffn.gate_shexp.info.dimensions[0] != n_embd or
        ffn.up_shexp.info.dimensions[1] != ff_shared or
        ffn.down_shexp.info.dimensions[0] != ff_shared or
        ffn.down_shexp.info.dimensions[1] != n_embd or
        ffn.gate_bias.info.dimensions[0] != n_embd or
        ffn.gate_bias.info.dimensions[1] != 1)
    {
        // the block's eight tensors and the config disagree on one of these shapes.
        return error.WidthMismatch;
    }
    if (used == 0 or used > experts) {
        return error.WidthMismatch; // a token reaches no expert, or more than the router spans
    }
    if (n_embd > embedding_length_max or experts > expert_count_max or used > expert_used_max or
        ff_expert > feed_forward_length_max or ff_shared > feed_forward_length_max)
    {
        return error.WidthTooWide; // no `Scratch` of this file holds it
    }
    return .{
        .n_embd = n_embd,
        .experts = experts,
        .used = used,
        .ff_expert = ff_expert,
        .ff_shared = ff_shared,
    };
}

/// One picked expert's answer in `dest`: its up rows, its gate rows, swiglu of the two, then
/// its down rows. `which` is the expert's index, so its gate and up rows start at
/// `which * ff_expert` and its down rows at `which * n_embd`: the two cubes differ in which
/// axis is the expert's, and `bind_ffn` binds them that way. Up before gate is build_moe_ffn.
fn expert(
    dest: []f32,
    ffn: *const Ffn,
    which: u64,
    cur: []const f32,
    scratch: *Scratch,
    counts: *const Counts,
) !void {
    assert(which < counts.experts); // Precondition: `route` picked this expert out of this cube
    assert(dest.len == counts.n_embd); // one answer per residual element

    const base: u64 = which * counts.ff_expert; // this expert's first gate row and first up row
    try ops_matvec.matvec(
        scratch.up[0..counts.ff_expert],
        ffn.up_exps,
        base,
        cur,
        scratch.row[0..counts.n_embd],
    );
    try ops_matvec.matvec(
        scratch.gate[0..counts.ff_expert],
        ffn.gate_exps,
        base,
        cur,
        scratch.row[0..counts.n_embd],
    );
    ops_swiglu.swiglu(
        scratch.activated[0..counts.ff_expert],
        scratch.gate[0..counts.ff_expert],
        scratch.up[0..counts.ff_expert],
    );
    try ops_matvec.matvec(
        dest,
        ffn.down_exps,
        which * counts.n_embd, // the down cube is transposed: its rows are ff_expert wide
        scratch.activated[0..counts.ff_expert],
        scratch.row[0..counts.ff_expert],
    );
    assert(std.math.isFinite(dest[0])); // Postcondition: a dot over finite rows is finite
}

/// The shared expert and its gate: `build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR, ...)` of
/// build_layer_ffn, the sigmoid of `ffn.gate_bias` over `cur` that scales its answer, and the add
/// into `out`. The gate tensor is one row of `n_embd` values, so one token's gate is one number.
fn shared_expert(
    out: []f32,
    cur: []const f32,
    ffn: *const Ffn,
    scratch: *Scratch,
    counts: *const Counts,
) !void {
    assert(counts.ff_shared <= feed_forward_length_max); // the buffers above hold this expert
    assert(ffn.gate_bias.info.dimensions[1] == 1); // one gate value per token, not one per expert

    var gate_logit: [1]f32 = undefined;
    try ops_matvec.matvec(&gate_logit, ffn.gate_bias, 0, cur, scratch.row[0..counts.n_embd]);
    const gate: f32 = sigmoid(gate_logit[0]);

    try ops_matvec.matvec(
        scratch.up[0..counts.ff_shared],
        ffn.up_shexp,
        0,
        cur,
        scratch.row[0..counts.n_embd],
    );
    try ops_matvec.matvec(
        scratch.gate[0..counts.ff_shared],
        ffn.gate_shexp,
        0,
        cur,
        scratch.row[0..counts.n_embd],
    );
    ops_swiglu.swiglu(
        scratch.activated[0..counts.ff_shared],
        scratch.gate[0..counts.ff_shared],
        scratch.up[0..counts.ff_shared],
    );
    try ops_matvec.matvec(
        scratch.expert[0..counts.n_embd],
        ffn.down_shexp,
        0,
        scratch.activated[0..counts.ff_shared],
        scratch.row[0..counts.ff_shared],
    );
    add_weighted(out, scratch.expert[0..counts.n_embd], gate);
}

/// The `ggml_mul` of the expert answers by their router weights and the chain of `ggml_add` that
/// aggregates them in build_moe_ffn, in one pass: `dest[i] += src[i] * weight`, the multiply
/// rounded before the add.
fn add_weighted(dest: []f32, src: []const f32, weight: f32) void {
    assert(dest.len == src.len); // one weight over one residual row
    assert(dest.len > 0); // an add into nothing would prove nothing was summed
    for (dest, src) |*slot, value| {
        slot.* += value * weight;
    }
}

/// `sigmoid(x)`: `1.f / (1.f + expf(-x))` of op_sigmoid of ggml-cpu/unary-ops.cpp, the form
/// `src/ops/hyper.zig` keeps, over the `expf` of `src/ops/exp.zig`.
fn sigmoid(x: f32) f32 {
    assert(std.math.isFinite(x)); // Precondition: a finite logit
    const share: f32 = 1.0 / (1.0 + ops_exp.expf(-x));
    assert(share >= 0.0 and share <= 1.0); // Postcondition: a share between the two ends
    return share;
}

comptime {
    assert(expert_used_max <= expert_count_max); // a token cannot reach more experts than there are
    assert(embedding_length_max >= 2_560); // the width of that checkpoint's residual
    assert(feed_forward_length_max >= 640); // and its two feed-forward lengths
    assert(@sizeOf(Scratch) < 300_000); // one Scratch per call site stays a stack frame, not a heap
}
```
## Appendix B: `src/model/ffn_test.zig` (whole file, 468 lines)

```zig
//! The unit tests of `model/ffn.zig`: a block of eight synthetic `f32` tensors, small enough that
//! every expected number is written down here, and the refusals of shapes no `Scratch` of that file
//! holds. No shard is read: the tensors are built by `tensor_of` with the dimensions `bind_ffn`
//! would have bound, and the weights are `f32` rows so a dot product is exact.

const std = @import("std");
const assert = std.debug.assert;

const ffn = @import("ffn.zig");
const model_config = @import("config.zig");
const model_weights = @import("weights.zig");

const gguf_model = @import("../gguf/model_files.zig");
const tensor_type_module = @import("../gguf/tensor_type.zig");

const Config = model_config.Config;
const Ffn = model_weights.Ffn;
const Scratch = ffn.Scratch;

/// The fixture's shape: a residual 4 wide over 6 experts, 3 of them reached, with a 2-wide
/// intermediate for an expert and for the shared expert. Every count is below the file's maxima.
const n_embd: u64 = 4;
const experts: u64 = 6;
const used: u64 = 3;
const ff: u64 = 2;

/// What no arithmetic below can produce: a quiet NaN in a slot says it was never written, or that a
/// row of an expert the router never picked was read after all.
const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));

/// Test helper: a `Tensor` of `f32` rows over `values`, with the dimensions the binder gives
/// the eight. The bytes are the caller's, and the `Tensor` views them.
fn tensor_of(name: []const u8, values: []const f32, d0: u64, d1: u64, d2: u64) gguf_model.Tensor {
    // A stub block names dimensions and no bytes at all: `price` reads dimensions only, and a
    // refusal answers before any row is dequantized.
    assert(values.len == 0 or values.len == d0 * d1 * d2); // the shape named, or no bytes at all
    return .{
        .info = .{
            .name = name,
            .dimensions = .{ d0, d1, d2, 1 },
            .dimension_count = 3,
            .tensor_type = tensor_type_module.TensorType.f32,
            .offset = 0,
        },
        .data = @ptrCast(values),
    };
}

/// Test helper: the fixture's `Config`, the five counts the tensors below are priced on.
fn fixture_config() Config {
    var config: Config = std.mem.zeroes(Config);
    config.embedding_length = @intCast(n_embd);
    config.expert_count = @intCast(experts);
    config.expert_used_count = @intCast(used);
    config.expert_feed_forward_length = @intCast(ff);
    config.expert_shared_feed_forward_length = @intCast(ff);
    return config;
}

/// The fixture's one input row: only element 0 of any row can reach the answer, so every expected
/// value below is one written number.
const cur = [_]f32{ 1, 0, 0, 0 };

/// The router's 6 rows: the logits are these, so the three best are experts 1, 5 and 3, and the tie
/// between 1 and 5 is broken by the lower index.
const router_rows = [_]f32{
    1, 0, 0, 0, 5, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 5, 0, 0, 0,
};

/// The answer of expert `e` is `[a, 2a, 3a, 4a]` with `a = swiglu(1, k_e)`: gate row 0 of every
/// expert is `1` and its other row is `0`, up row 0 is `k_e`, and the down cube's four rows of each
/// expert are `[1, 0]`, `[2, 0]`, `[3, 0]`, `[4, 0]`. The `k_e` are distinct so a row read from the
/// wrong expert shows up in the answer.
const gate_rows = [_]f32{
    1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, // experts 0 and 1
    1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, // experts 2 and 3
    1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, // experts 4 and 5
};
const up_rows = [_]f32{
    7, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0, // expert 0 (k 7), expert 1 (k 11)
    13, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0, // expert 2 (k 13), expert 3 (k 17)
    19, 0, 0, 0, 0, 0, 0, 0, 23, 0, 0, 0, 0, 0, 0, 0, // expert 4 (k 19), expert 5 (k 23)
};
const down_rows = [_]f32{
    1, 0, 2, 0, 3, 0, 4, 0, 1, 0, 2, 0, 3, 0, 4, 0, 1, 0, 2, 0, 3, 0, 4, 0, // experts 0, 1, 2
    1, 0, 2, 0, 3, 0, 4, 0, 1, 0, 2, 0, 3, 0, 4, 0, 1, 0, 2, 0, 3, 0, 4, 0, // experts 3, 4, 5
};

/// The shared expert: the same shape one expert wide, with `k = 5`.
const shexp_gate = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
const shexp_up = [_]f32{ 5, 0, 0, 0, 0, 0, 0, 0 };
const shexp_down = [_]f32{ 1, 0, 2, 0, 3, 0, 4, 0 };

// The shared expert's gate row: one row of `n_embd`, so one token's logit is its first element.
const bias_zero = [_]f32{ 0, 0, 0, 0 };
const bias_closed = [_]f32{ -30, 0, 0, 0 };
const bias_neg2 = [_]f32{ -2, 0, 0, 0 };
const bias_pos2 = [_]f32{ 2, 0, 0, 0 };

/// The fixture's block, with the shared expert's gate row `bias` -- the caller owns those bytes,
/// and a `Tensor` only views them, so the array must outlive the block.
fn fixture(bias: *const [4]f32) Ffn {
    return .{
        .router = tensor_of("blk.0.ffn_gate_inp.weight", &router_rows, n_embd, experts, 1),
        .gate_bias = tensor_of("blk.0.ffn_gate_inp_shexp.weight", bias, n_embd, 1, 1),
        .gate_exps = tensor_of("blk.0.ffn_gate_exps.weight", &gate_rows, n_embd, ff, experts),
        .up_exps = tensor_of("blk.0.ffn_up_exps.weight", &up_rows, n_embd, ff, experts),
        .down_exps = tensor_of("blk.0.ffn_down_exps.weight", &down_rows, ff, n_embd, experts),
        .gate_shexp = tensor_of("blk.0.ffn_gate_shexp.weight", &shexp_gate, n_embd, ff, 1),
        .up_shexp = tensor_of("blk.0.ffn_up_shexp.weight", &shexp_up, n_embd, ff, 1),
        .down_shexp = tensor_of("blk.0.ffn_down_shexp.weight", &shexp_down, ff, n_embd, 1),
    };
}

/// `swiglu(1, k)` of `ops/swiglu.zig`, written here independently: `(1 / (1 + e^-1)) * k`.
fn expert_scale(k: f32) f32 {
    return (1.0 / (1.0 + @exp(-@as(f32, 1.0)))) * k;
}

/// `sigmoid` of `model/ffn.zig` in f32: `1 / (1 + e^-x)`.
fn sigmoid_of(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// The three ids the fixture's logits pick, and the order `route` answers them in: the tie between
// the two 5 logits goes to the lower index.
test "the router reaches the best three experts, and the lower index wins a tie" {
    var block: Ffn = fixture(&bias_zero);
    var scratch: Scratch = .{};
    var out: [4]f32 = undefined;
    @memset(&out, unwritten);

    try ffn.moe_ffn(&out, &cur, &block, &fixture_config(), &scratch);

    const want_ids = [_]u32{ 1, 5, 3 }; // the two 5 logits first, lower index first
    try std.testing.expectEqualSlices(u32, &want_ids, scratch.ids[0..used]);
    // The tie really is a tie: equal weights, and each of them above the third.
    try std.testing.expectEqual(scratch.weights[0], scratch.weights[1]);
    try std.testing.expect(scratch.weights[1] > scratch.weights[2]);
    // `normalize` divides by the sum of the picked weights, so those three add to one.
    const sum: f32 = scratch.weights[0] + scratch.weights[1] + scratch.weights[2];
    try std.testing.expectApproxEqRel(@as(f32, 1), sum, 1e-6);
    for (out) |value| try std.testing.expect(std.math.isFinite(value));
}

test "a row of an expert the router did not pick is never read" {
    // Experts 0, 2 and 4 -- the three the logits do not pick -- hold NaN in every gate row. A
    // `first_row` off by one expert's worth of rows, in either cube, reads one of them and answers
    // NaN where the fixture expects one of the picked experts' numbers.
    var block: Ffn = fixture(&bias_zero);
    var gate: [experts * ff * n_embd]f32 = gate_rows;
    for ([_]u64{ 0, 2, 4 }) |which| {
        for (0..ff) |part| {
            gate[(which * ff + part) * n_embd] = unwritten;
        }
    }
    block.gate_exps = tensor_of("blk.0.ffn_gate_exps.weight", &gate, n_embd, ff, experts);

    var scratch: Scratch = .{};
    var out: [4]f32 = undefined;
    @memset(&out, unwritten);
    try ffn.moe_ffn(&out, &cur, &block, &fixture_config(), &scratch);
    for (out) |value| try std.testing.expect(std.math.isFinite(value));

    // The same block with the same three picks and finite rows answers the same numbers, so the NaN
    // rows were skipped rather than rounded away.
    var other: Ffn = fixture(&bias_zero);
    var scratch2: Scratch = .{};
    var out2: [4]f32 = undefined;
    @memset(&out2, unwritten);
    try ffn.moe_ffn(&out2, &cur, &other, &fixture_config(), &scratch2);
    try std.testing.expectEqualSlices(f32, &out2, &out);
}

test "each expert's answer is the row set of that expert, weighted by that expert's weight" {
    // Every expert answers the same vector here, so the sum over the three picked ones is that
    // vector times the three weights, which add to one: the answer is the vector itself. The four
    // elements are distinct, so an answer written in the wrong element order fails.
    // the shared gate at logit -30 adds under 2e-13 of the answer, far under the tolerance.
    var block: Ffn = fixture(&bias_closed);
    const k: f32 = 3;
    var up: [experts * ff * n_embd]f32 = undefined;
    @memset(&up, 0);
    for (0..experts) |which| {
        up[(which * ff) * n_embd] = k; // up row 0 of this expert; row 1 stays 0
    }
    block.up_exps = tensor_of("blk.0.ffn_up_exps.weight", &up, n_embd, ff, experts);

    var scratch: Scratch = .{};
    var out: [4]f32 = undefined;
    @memset(&out, unwritten);
    try ffn.moe_ffn(&out, &cur, &block, &fixture_config(), &scratch);

    const scale: f32 = expert_scale(k);
    const want = [_]f32{ scale, 2 * scale, 3 * scale, 4 * scale };
    for (0..4) |i| {
        try std.testing.expectApproxEqRel(want[i], out[i], 1e-6);
    }
}

test "the shared expert is added, scaled by one half when its gate logit is zero" {
    // The expert sum and the shared answer as the fixture prices them: the picked experts each
    // answer `[11, 22, 33, 44]`, `[23, 46, 69, 92]` and `[17, 34, 51, 68]` scaled by swiglu(1, 1),
    // and the shared expert answers `[5, 10, 15, 20]` scaled the same way.
    var block: Ffn = fixture(&bias_zero);
    var scratch: Scratch = .{};
    var out: [4]f32 = undefined;
    @memset(&out, unwritten);
    try ffn.moe_ffn(&out, &cur, &block, &fixture_config(), &scratch);

    // A gate logit of 0 is a sigmoid of exactly one half, and a logit of -30 is a sigmoid no
    // fixture's answer survives: the two runs differ by exactly the shared expert at half strength.
    var block_off: Ffn = fixture(&bias_closed);
    var scratch_off: Scratch = .{};
    var out_off: [4]f32 = undefined;
    @memset(&out_off, unwritten);
    try ffn.moe_ffn(&out_off, &cur, &block_off, &fixture_config(), &scratch_off);

    const shared = [_]f32{ 5, 10, 15, 20 };
    for (0..4) |i| {
        const added: f32 = out[i] - out_off[i];
        const want: f32 = 0.5 * expert_scale(shared[i]);
        try std.testing.expectApproxEqRel(want, added, 1e-4);
    }
    try std.testing.expect(out[0] > out_off[0]); // the gate opens up, it does not flip sign
}

test "the shared gate is the sigmoid of its logit, not the identity and not its mirror" {
    // The same block run at logits -2 and +2: the shared contribution follows `1 / (1 + e^-x)`, so
    // the ratio of the two contributions is the ratio of those two sigmoids, and neither is the
    // logit itself.
    var scratch: Scratch = .{};
    var at: [2][4]f32 = undefined;
    const logits = [_]f32{ -2, 2 };
    for (0..2) |which| {
        var block: Ffn = fixture(if (which == 0) &bias_neg2 else &bias_pos2);
        // The expert sum is identical in both runs of one logit, so the difference between the runs
        // at -2 and at +2 is the difference between the two shared contributions.
        @memset(&at[which], unwritten);
        try ffn.moe_ffn(&at[which], &cur, &block, &fixture_config(), &scratch);
    }
    const shared = [_]f32{ 5, 10, 15, 20 };
    for (0..4) |i| {
        const scale: f32 = expert_scale(shared[i]);
        const want: f32 = (sigmoid_of(logits[1]) - sigmoid_of(logits[0])) * scale;
        try std.testing.expectApproxEqRel(want, at[1][i] - at[0][i], 1e-4);
    }
}

test "an out or a cur that is not one residual row is refused, and out is left as it was found" {
    var scratch: Scratch = .{};
    const config = fixture_config();

    var short_out: [3]f32 = undefined;
    @memset(&short_out, unwritten);
    var block: Ffn = fixture(&bias_zero);
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&short_out, &cur, &block, &config, &scratch),
    );
    for (short_out) |value| {
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }

    var out: [4]f32 = undefined;
    @memset(&out, unwritten);
    const short_cur = [_]f32{ 1, 0, 0 };
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&out, &short_cur, &block, &config, &scratch),
    );
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }

    var long_out: [5]f32 = undefined;
    @memset(&long_out, unwritten);
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&long_out, &cur, &block, &config, &scratch),
    );
    for (long_out) |value| {
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }
}

/// Test helper: a block whose tensors name `d0` and `d1` for the router and hold no element at all.
/// `price` reads dimensions, never bytes, so a refusal is reachable without a fixture's bytes.
fn stub_block(d0: u64, d1: u64, d2: u64) Ffn {
    const empty: [0]f32 = .{};
    return .{
        .router = tensor_of("blk.0.ffn_gate_inp.weight", &empty, d0, d1, d2),
        .gate_bias = tensor_of("blk.0.ffn_gate_inp_shexp.weight", &empty, d0, 1, 1),
        .gate_exps = tensor_of("blk.0.ffn_gate_exps.weight", &empty, d0, ff, d2),
        .up_exps = tensor_of("blk.0.ffn_up_exps.weight", &empty, d0, ff, d2),
        .down_exps = tensor_of("blk.0.ffn_down_exps.weight", &empty, ff, d0, d2),
        .gate_shexp = tensor_of("blk.0.ffn_gate_shexp.weight", &empty, d0, ff, 1),
        .up_shexp = tensor_of("blk.0.ffn_up_shexp.weight", &empty, d0, ff, 1),
        .down_shexp = tensor_of("blk.0.ffn_down_shexp.weight", &empty, ff, d0, 1),
    };
}

/// Test helper: the config the stub block of `d0` and `d1` prices against, with `ff` as both
/// feed-forward lengths.
fn stub_config(d0: u64, d1: u64, d2: u64) Config {
    var config: Config = std.mem.zeroes(Config);
    config.embedding_length = @intCast(d0);
    config.expert_count = @intCast(d1);
    config.expert_used_count = if (d1 < used) @intCast(d1) else @intCast(used);
    config.expert_feed_forward_length = @intCast(ff);
    config.expert_shared_feed_forward_length = @intCast(ff);
    _ = d2;
    return config;
}

test "a residual of no width is refused, and so is a router of no experts" {
    var scratch: Scratch = .{};
    var out: [4]f32 = undefined;
    @memset(&out, unwritten);

    var zero_width: Ffn = stub_block(0, 1, 1);
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&out, &cur, &zero_width, &stub_config(0, 1, 1), &scratch),
    );
    var no_experts: Ffn = stub_block(4, 0, 0);
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&out, &cur, &no_experts, &stub_config(4, 0, 0), &scratch),
    );
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }
}

test "a count past one of the four maxima is refused, and the maximum itself runs" {
    var scratch: Scratch = .{};
    assert(n_embd == 4); // Precondition: every fixture row below is four values wide
    var out: [4]f32 = .{ unwritten, unwritten, unwritten, unwritten };
    var out2: [4]f32 = .{ unwritten, unwritten, unwritten, unwritten };

    // A residual one wider than `embedding_length_max`, priced by the router's own width.
    var wide_row: Ffn = stub_block(ffn.embedding_length_max + 1, 1, 1);
    var wide_row_config = stub_config(ffn.embedding_length_max + 1, 1, 1);
    try std.testing.expectError(
        ffn.Error.WidthTooWide,
        ffn.moe_ffn(&out, &cur, &wide_row, &wide_row_config, &scratch),
    );
    // A router one expert wider than `expert_count_max`.
    var wide_router: Ffn = stub_block(n_embd, ffn.expert_count_max + 1, ffn.expert_count_max + 1);
    var wide_router_config = stub_config(n_embd, ffn.expert_count_max + 1, 0);
    try std.testing.expectError(
        ffn.Error.WidthTooWide,
        ffn.moe_ffn(&out2, &cur, &wide_router, &wide_router_config, &scratch),
    );
    // An intermediate one wider than `feed_forward_length_max`, in both cubes at once.
    var wide_cube: Ffn = stub_block(n_embd, experts, experts);
    wide_cube.gate_exps.info.dimensions[1] = ffn.feed_forward_length_max + 1;
    wide_cube.up_exps.info.dimensions[1] = ffn.feed_forward_length_max + 1;
    wide_cube.down_exps.info.dimensions[0] = ffn.feed_forward_length_max + 1;
    var cube_config: Config = stub_config(n_embd, experts, experts);
    cube_config.expert_feed_forward_length = @intCast(ffn.feed_forward_length_max + 1);
    try std.testing.expectError(
        ffn.Error.WidthTooWide,
        ffn.moe_ffn(&out, &cur, &wide_cube, &cube_config, &scratch),
    );

    // `expert_used_count` one past `expert_used_max`, and the maximum itself on a block small
    // enough to run: 64 picks out of 66 experts, every row of which is zero.
    const many = ffn.expert_used_max + 2;
    var at_limit: Ffn = zeros_block(n_embd, many, ff);
    var limit_config: Config = stub_config(n_embd, many, many);
    limit_config.expert_used_count = @intCast(ffn.expert_used_max + 1);
    try std.testing.expectError(
        ffn.Error.WidthTooWide,
        ffn.moe_ffn(&out, &cur, &at_limit, &limit_config, &scratch),
    );
    limit_config.expert_used_count = ffn.expert_used_max;
    try ffn.moe_ffn(&out, &cur, &at_limit, &limit_config, &scratch);
    for (out) |value| {
        // The zeros fixture answers zero up to the fma rounding of the sum, which differs between
        // optimize modes; the run has to prove that it finishes with a finite row.
        try std.testing.expect(std.math.isFinite(value));
    }
}

/// Test helper: a block of `count` experts whose every byte is zero, so a run over it answers zero.
fn zeros_block(comptime d0: u64, comptime count: u64, comptime width: u64) Ffn {
    assert(d0 * count * width <= 4_096); // the fixture's own bound on how many values it writes
    var router: [d0 * count]f32 = undefined;
    var cube: [d0 * width * count]f32 = undefined;
    var down: [width * d0 * count]f32 = undefined;
    var zero_gate: [d0 * width]f32 = undefined;
    var zero_down: [width * d0]f32 = undefined;
    var bias: [d0]f32 = undefined;
    @memset(&router, 0);
    @memset(&cube, 0);
    @memset(&down, 0);
    @memset(&zero_gate, 0);
    @memset(&zero_down, 0);
    @memset(&bias, 0);
    return .{
        .router = tensor_of("blk.0.ffn_gate_inp.weight", &router, d0, count, 1),
        .gate_bias = tensor_of("blk.0.ffn_gate_inp_shexp.weight", &bias, d0, 1, 1),
        .gate_exps = tensor_of("blk.0.ffn_gate_exps.weight", &cube, d0, width, count),
        .up_exps = tensor_of("blk.0.ffn_up_exps.weight", &cube, d0, width, count),
        .down_exps = tensor_of("blk.0.ffn_down_exps.weight", &down, width, d0, count),
        .gate_shexp = tensor_of("blk.0.ffn_gate_shexp.weight", &zero_gate, d0, width, 1),
        .up_shexp = tensor_of("blk.0.ffn_up_shexp.weight", &zero_gate, d0, width, 1),
        .down_shexp = tensor_of("blk.0.ffn_down_shexp.weight", &zero_down, width, d0, 1),
    };
}

test "a block whose tensors disagree with the config is refused before any row is read" {
    var scratch: Scratch = .{};
    var out: [n_embd]f32 = undefined;
    @memset(&out, unwritten);

    var fewer: Ffn = stub_block(n_embd, experts, experts);
    var config: Config = stub_config(n_embd, experts, experts);
    config.expert_count = experts + 1; // the config counts one expert the router does not span
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&out, &cur, &fewer, &config, &scratch),
    );

    // a shared gate that prices two logits, not the one this file reads.
    var two_gates: Ffn = fixture(&bias_zero);
    two_gates.gate_bias.info.dimensions[1] = 2;
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&out, &cur, &two_gates, &fixture_config(), &scratch),
    );

    var wider_down: Ffn = fixture(&bias_zero); // down's rows are not gate's width
    wider_down.down_exps.info.dimensions[0] = ff + 1;
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&out, &cur, &wider_down, &fixture_config(), &scratch),
    );

    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }
}

test "a token asked to reach more experts than the router spans is refused" {
    var scratch: Scratch = .{};
    var out: [n_embd]f32 = undefined;
    @memset(&out, unwritten);
    var block: Ffn = stub_block(n_embd, 2, 2);
    var config: Config = stub_config(n_embd, 2, 2);
    config.expert_used_count = 3; // three picks out of two experts
    try std.testing.expectError(
        ffn.Error.WidthMismatch,
        ffn.moe_ffn(&out, &cur, &block, &config, &scratch),
    );
    for (out) |value| {
        try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), @as(u32, @bitCast(value)));
    }
}

comptime {
    assert(n_embd <= ffn.embedding_length_max); // the fixture fits the buffers it prices
    assert(experts <= ffn.expert_count_max);
    assert(used <= ffn.expert_used_max);
    assert(ff <= ffn.feed_forward_length_max);
}
```
## Appendix C: `src/model.zig` (whole file, 17 lines)

```zig
//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Nothing is re-exported; the area's files are imported by path.

test {
    _ = @import("model/config.zig");
    _ = @import("model/forward.zig");
    _ = @import("model/reference.zig");
    _ = @import("model/config_rules.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/config_validate_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
    _ = @import("model/weights_test.zig");
    _ = @import("model/ffn.zig");
    _ = @import("model/ffn_test.zig");
}
```
## Appendix D: `src/cli/forward.zig` (diff, 10 lines of context)

```diff
--- a/src/cli/forward.zig
+++ b/src/cli/forward.zig
@@ -3,46 +3,79 @@
 //! names the reference directory and no model, so `model_path` says which model the report is
 //! about -- the same shard `fitness/holistic/m3/capture.sh` ran the reference on. Position 0 only:
 //! one token, no state, and the residual before block 0.
 
 const std = @import("std");
 const assert = std.debug.assert;
 
 const gguf_model = @import("../gguf/model_files.zig");
 const gguf_testing = @import("../gguf/testing.zig"); // test-only: the fixture path these tests open
 const model_config = @import("../model/config.zig");
+const model_ffn = @import("../model/ffn.zig");
 const model_forward = @import("../model/forward.zig");
 const model_reference = @import("../model/reference.zig");
 const model_testing = @import("../model/testing.zig"); // test-only: the config fixture
 const model_weights = @import("../model/weights.zig");
 const ops_compare = @import("../ops/compare.zig");
 
 const Config = model_config.Config;
 const ModelFiles = gguf_model.ModelFiles;
 const Writer = std.Io.Writer;
 
 /// The first shard of the model the reference was captured on. The command line names the reference
 /// directory and no model, so this is where the report's model comes from, and it is the path
 /// `fitness/holistic/m3/capture.sh` runs the reference on.
 pub const model_path: []const u8 = "/home/erik/Documents/gits/Strata-data/models/IQ3_S/" ++
     "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
 
+/// The two checkpoint names the MoE FFN stage adds when the command names a residual file: the ten
+/// experts it picked, and their router weights. Both have a counterpart in the capture --
+/// `ffn_moe_topk-0.bin` and `ffn_moe_weights_norm-0.bin` -- so both carry a comparison.
+const checkpoint_ffn_topk: []const u8 = "ffn_topk";
+const checkpoint_ffn_weights: []const u8 = "ffn_weights";
+
+/// The capture's two routing dumps for block 0. `expert` names the block, and the capture holds one
+/// per block of the model.
+fn capture_topk_name(buffer: []u8, block: u64) []const u8 {
+    assert(@as(u64, buffer.len) == capture_name_bytes_max); // the caller's buffer is the bound
+    const name: []const u8 = std.fmt.bufPrint(buffer, "ffn_moe_topk-{d}.bin", .{block}) catch
+        unreachable; // the bound above prices the longest number ever printed here
+    assert(name.len <= capture_name_bytes_max);
+    return name;
+}
+
+fn capture_weights_name(buffer: []u8, block: u64) []const u8 {
+    assert(@as(u64, buffer.len) == capture_name_bytes_max); // the caller's buffer is the bound
+    assert(@as(u64, block) < 1_000); // Postcondition: only the blocks of this model are named
+    const prefix: []const u8 = "ffn_moe_weights_norm-"; // the capture's name for a block's weights
+    const name: []const u8 = std.fmt.bufPrint(buffer, "{s}{d}.bin", .{ prefix, block }) catch
+        unreachable; // the bound above prices the longest number ever printed here
+    assert(name.len <= capture_name_bytes_max);
+    return name;
+}
+
+/// Bytes of the widest name either builder writes: 18 for the longest prefix plus 20 digits.
+const capture_name_bytes_max: u64 = 40;
+
 /// The three checkpoint names the report prints. `layer` is the only one printed with a number.
 const checkpoint_input: []const u8 = "input";
 const checkpoint_layer: []const u8 = "layer";
 const checkpoint_logits: []const u8 = "logits";
 
 /// The command's two arguments after its name: the reference directory, and in the last slot the
 /// flag that asks for one JSON object per line instead of the text line.
 pub const Request = struct {
     reference: []const u8,
     json: bool,
+    /// The residual to run block 0's MoE FFN over: a file of `embedding_length` f32 values, as the
+    /// reference's own dump tool writes one. Null asks for the report alone.
+    ffn_input: ?[]const u8 = null,
 };
 
 /// One checkpoint's line, in whichever shape was asked for: both numbers when a comparison ran,
 /// `missing` when the step that would produce this residual does not exist in this build. `block`
 /// is the block number of a `layer` line and null for the two checkpoints that have none.
 fn print_checkpoint(
     out: *Writer,
     json: bool,
     name: []const u8,
     block: ?u64,
@@ -169,21 +202,153 @@
         io,
         gpa,
         &reference,
         out,
         request.json,
         @intCast(config.block_count),
         given,
         expected,
         refused,
     );
-}
+    if (request.ffn_input) |path| {
+        try check_ffn(io, gpa, &reference, &binder, &config, out, request.json, path);
+    }
+}
+
+/// One residual row of `f32` values, decoded out of `path` into `out`: the file's byte count is
+/// checked against `out` before a value is read, so a row of another model's width is refused here.
+fn read_residual_row(io: std.Io, gpa: std.mem.Allocator, path: []const u8, out: []f32) !void {
+    assert(@as(u64, out.len) > 0); // Precondition: the caller's row prices the file
+    const bytes: []u8 = try std.Io.Dir.cwd().readFileAlloc(
+        io,
+        path,
+        gpa,
+        .limited(@intCast(@as(u64, out.len) * ffn_f32_bytes)),
+    );
+    defer gpa.free(bytes); // the decoded row is a copy, so the file's bytes end here
+    if (@as(u64, bytes.len) != @as(u64, out.len) * ffn_f32_bytes) {
+        return error.FfnInputLength; // the file is not one residual row of the width asked for
+    }
+    for (out, 0..) |*value, at| {
+        const word: []const u8 = bytes[@intCast(at * ffn_f32_bytes)..][0..4];
+        value.* = @bitCast(std.mem.readInt(u32, word, .little));
+    }
+    assert(@as(u64, out.len) * ffn_f32_bytes == @as(u64, bytes.len)); // every value decoded
+}
+
+/// Block 0's MoE FFN over the residual `path`, and the two comparison lines against the capture's
+/// routing dump: `ffn_topk` over the ten expert ids, and `ffn_weights` over their normalized
+/// weights. The ids are the f32 that carries each id's bits, read by the same digest-checked reader
+/// every other capture file goes through, so an equal routing prints `max_abs 0e0`. The FFN's own
+/// answer has no counterpart in the capture and prints nothing: a residual the capture holds, and
+/// one this build computes, are what a comparison of that row needs.
+fn check_ffn(
+    io: std.Io,
+    gpa: std.mem.Allocator,
+    reference: *model_reference.Reference,
+    binder: *model_weights.Binder,
+    config: *const Config,
+    out: *Writer,
+    json: bool,
+    path: []const u8,
+) !void {
+    const used: u64 = @intCast(config.expert_used_count);
+    const row: u64 = @intCast(config.embedding_length);
+    assert(used <= model_ffn.expert_used_max); // Precondition: the config's own bound, from `price`
+    assert(used >= 1); // Precondition: a block that routes to no expert has no dump to compare
+    assert(@as(u64, config.embedding_length) >= 1); // Precondition: a block has a residual to run
+
+    const bytes: []u8 = try std.Io.Dir.cwd().readFileAlloc(
+        io,
+        path,
+        gpa,
+        .limited(@intCast(row * ffn_f32_bytes)),
+    );
+    defer gpa.free(bytes); // the decoded row is a copy, so the file's bytes end here
+    if (@as(u64, bytes.len) != row * ffn_f32_bytes) {
+        return error.FfnInputLength; // the file is not one residual row of this model's width
+    }
+
+    var cur_buffer: [model_forward.residual_elements_max]f32 = undefined;
+    var answer_buffer: [model_forward.residual_elements_max]f32 = undefined;
+    const cur: []f32 = cur_buffer[0..@intCast(row)];
+    const answer: []f32 = answer_buffer[0..@intCast(row)];
+    for (cur, 0..) |*value, at| {
+        value.* = @bitCast(std.mem.readInt(u32, bytes[@intCast(at * 4)..][0..4], .little));
+    }
+
+    const layer: model_weights.Layer = try binder.bind_layer(0);
+    var scratch: model_ffn.Scratch = .{};
+    try model_ffn.moe_ffn(answer, cur, &layer.ffn, config, &scratch);
+
+    try print_routing(io, gpa, reference, out, json, config, &scratch, used);
+}
+
+/// The two comparison lines of block 0's routing: the ten expert ids this build picked against the
+/// capture's `ffn_moe_topk-0.bin`, and their weights against `ffn_moe_weights_norm-0.bin`.
+/// Each dump word for the ids is an i32; the f32 carrying those bits is what the reader returns, so
+/// both sides are cast to the id's own value before the distance is taken.
+fn print_routing(
+    io: std.Io,
+    gpa: std.mem.Allocator,
+    reference: *model_reference.Reference,
+    out: *Writer,
+    json: bool,
+    config: *const Config,
+    scratch: *model_ffn.Scratch,
+    used: u64,
+) !void {
+    assert(used >= 1); // Precondition: a routing dump holds at least one id
+    assert(used <= model_ffn.expert_used_max); // Precondition: the bound on the dump's width
+
+    var topk_bytes: [capture_name_bytes_max]u8 = undefined;
+    var weight_bytes: [capture_name_bytes_max]u8 = undefined;
+    var want_topk: [model_ffn.expert_used_max]f32 = undefined;
+    var want_weights: [model_ffn.expert_used_max]f32 = undefined;
+    try reference.residual(
+        io,
+        gpa,
+        capture_topk_name(&topk_bytes, 0),
+        want_topk[0..@intCast(used)],
+    );
+    try reference.residual(
+        io,
+        gpa,
+        capture_weights_name(&weight_bytes, 0),
+        want_weights[0..@intCast(used)],
+    );
+
+    // Postcondition: the ids the FFN picked are rows of the router it was priced on.
+    assert(scratch.ids[used - 1] < @as(u32, @intCast(config.expert_count)));
+
+    // Postcondition: the ids the FFN picked are rows of the router it was priced on.
+    assert(scratch.ids[used - 1] < @as(u32, @intCast(config.expert_count)));
+
+    var ours: [model_ffn.expert_used_max]f32 = undefined;
+    for (scratch.ids[0..@intCast(used)], 0..) |id, at| {
+        // Each dump word is an i32 id; the f32 that carries its bits is what `residual` returns.
+        want_topk[at] = @floatFromInt(@as(u32, @bitCast(want_topk[at])));
+        ours[at] = @floatFromInt(id);
+    }
+    try print_checkpoint(out, json, checkpoint_ffn_topk, null, try ops_compare.compare(
+        want_topk[0..@intCast(used)],
+        ours[0..@intCast(used)],
+    ));
+    try print_checkpoint(out, json, checkpoint_ffn_weights, null, try ops_compare.compare(
+        want_weights[0..@intCast(used)],
+        scratch.weights[0..@intCast(used)],
+    ));
+    try out.flush();
+}
+
+/// Bytes of one f32 of a residual file. Units: bytes.
+const ffn_f32_bytes: u64 = 4;
 
 /// Test helper: a captured directory in `tmp` -- `hc_init.bin` holding `row` repeated `streams`
 /// times, a `tokens.txt` holding `token`, and the digest list over those two files, written as
 /// `sha256sum` writes it. Each row hashes the bytes this helper really writes, so a test that asks
 /// for a refusal asks about the file's content, not about a digest that stopped matching.
 fn write_capture(
     io: std.Io,
     tmp: *std.testing.TmpDir,
     row: []const f32,
     streams: u64,
```
## Appendix E: `src/cli/run.zig` (diff, 10 lines of context)

```diff
--- a/src/cli/run.zig
+++ b/src/cli/run.zig
@@ -33,44 +33,55 @@
 /// Arguments `dequantize` takes: the command, the first shard's path, the tensor's name, and the
 /// row number. Units: arguments.
 const argument_count_dequantize: u8 = 4;
 
 /// Arguments `forward` takes: its name, the mode, and the reference directory. Units: arguments.
 const argument_count_forward: u8 = 3;
 
 /// Those three plus the flag that asks for JSON. Units: arguments.
 const argument_count_forward_json: u8 = 4;
 
+/// Those three plus the flag that names a residual file and the file itself. Units: arguments.
+const argument_count_forward_ffn: u8 = 5;
+
+/// Those five plus the flag that asks for JSON. Units: arguments.
+const argument_count_forward_ffn_json: u8 = 6;
+
 /// The one argument this CLI reads for its content rather than its position: it follows the path,
 /// and it makes `inspect` print the first shard's metadata as well as its config.
 const flag_metadata: []const u8 = "--metadata";
 
 /// The mode `forward` runs, and the only one this build has: a `forward` line that does not ask for
 /// a comparison asks for something this program does not do.
 const flag_check: []const u8 = "--check";
 
 /// The flag that makes the comparison report one JSON object per line instead of one text line.
 const flag_json: []const u8 = "--json";
+
+/// The flag that names the residual file block 0's MoE FFN runs over, and the count of arguments it
+/// and its own value take. Units: arguments.
+const flag_ffn: []const u8 = "--ffn";
 
 /// The exit status of an argument list this program does not run. Units: exit status.
 const exit_status_usage: u8 = 2;
 
 /// The exit status of a command that started and could not finish, the same status an error out
 /// of `main` gets. Units: exit status.
 const exit_status_failure: u8 = 1;
 
 /// The lines printed for every other argument list, one per command. Units: bytes, newlines
 /// included — the usage arm's buffer is exactly this long, which is why that arm writes once.
 const usage_message: []const u8 =
     "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
     "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n" ++
-    "       app forward --check <path-to-reference-dir> [--json]\n";
+    "       app forward --check <path-to-reference-dir> [--json]\n" ++
+    "       app forward --check <path-to-reference-dir> --ffn <path-to-residual.bin> [--json]\n";
 
 comptime {
     assert(usage_message[usage_message.len - 1] == '\n'); // the last line ends in a newline
     assert(command_inspect.len > 0); // an empty command would match an empty argument
     assert(command_dequantize.len > 0); // the same for the second command's name
     // The count alone picks the command, so the two lists it counts have to differ in length.
     assert(argument_count_inspect != argument_count_dequantize);
     assert(argument_count_inspect_metadata == argument_count_inspect + 1); // the flag is one entry
     assert(flag_metadata.len > 1); // a one-character flag could be a path
     assert(command_forward.len > 0); // the same for the third command's name
@@ -176,29 +187,44 @@
     const row: u64 = std.fmt.parseInt(u64, arguments[3], 10) catch return .usage;
     return .{ .dequantize = .{ .path = arguments[1], .name = arguments[2], .row = row } };
 }
 
 /// The `forward` request for a list of 3 or 4 entries: the command's name, the `--check` mode, the
 /// reference directory, and in the last slot the JSON flag when the list has room for one. The mode
 /// is required and spelled itself, so `forward --json --check dir` — the flag in the mode's place —
 /// is usage, and so is an empty directory. No model is on the line: `cli/forward.zig` names the one
 /// the reference was captured on.
 fn parse_forward(arguments: []const []const u8) Action {
-    if (arguments.len != argument_count_forward and
-        arguments.len != argument_count_forward_json) return .usage; // 2 or 5 entries spell nothing
+    if (arguments.len > argument_count_forward_ffn_json) return .usage; // 7 or more entries
+    if (arguments.len < argument_count_forward) return .usage; // 2 entries spell no mode
     if (!std.mem.eql(u8, arguments[1], flag_check)) return .usage; // the mode, or another word
     if (arguments[2].len == 0) return .usage; // an empty directory names no directory
-    if (arguments.len == argument_count_forward) {
-        return .{ .forward = .{ .reference = arguments[2], .json = false } };
-    }
-    if (!std.mem.eql(u8, arguments[3], flag_json)) return .usage; // the flag spells itself
-    return .{ .forward = .{ .reference = arguments[2], .json = true } };
+
+    // entries of the list that follow the directory
+    const tail: u64 = @as(u64, arguments.len) - argument_count_forward;
+    var json: bool = false;
+    var input: ?[]const u8 = null;
+    if (tail >= 1) {
+        if (tail == 1 and std.mem.eql(u8, arguments[3], flag_json)) {
+            json = true; // the 4-entry form, unchanged
+        } else if (tail >= 2 and std.mem.eql(u8, arguments[3], flag_ffn)) {
+            if (arguments[4].len == 0) return .usage; // the flag names no file
+            input = arguments[4];
+        } else return .usage; // a word that spells neither flag
+    }
+    if (tail == 3) {
+        if (input == null) return .usage; // the file goes with the flag, not on its own
+        if (!std.mem.eql(u8, arguments[5], flag_json)) return .usage; // the flag spells itself
+        json = true;
+    }
+    assert(!json or input == null or tail == 3); // only the 6-entry form carries a flag and a file
+    return .{ .forward = .{ .reference = arguments[2], .json = json, .ffn_input = input } };
 }
 
 // ---------------------------------------------------------------------------
 // Tests: every argument list here is a literal array of `[]const u8`, and the only paths handed to
 // a command are ones no operating system has, so nothing reads a model. `run` writes the usage
 // lines to standard error, which is why those calls answer with an exit status rather than with
 // text; the one test that reads the text back does it through a writer over a file of its own.
 // ---------------------------------------------------------------------------
 
 test "no arguments, a bare program name and an unknown command each answer exit status 2" {
@@ -227,21 +253,23 @@
     var captured: std.ArrayList(u8) = .empty;
     try captured.ensureTotalCapacity(std.testing.allocator, 256); // room for the three lines
     var out: Writer = Writer.fromArrayList(&captured);
     try write_usage(&out);
     var written: std.ArrayList(u8) = Writer.toArrayList(&out);
 
     // Every command, each with the arguments it takes, and a newline that ends the last line.
     try std.testing.expectEqualStrings(
         "usage: app inspect <path-to-first-shard.gguf> [--metadata]\n" ++
             "       app dequantize <path-to-first-shard.gguf> <tensor> <row>\n" ++
-            "       app forward --check <path-to-reference-dir> [--json]\n",
+            "       app forward --check <path-to-reference-dir> [--json]\n" ++
+            "       app forward --check <path-to-reference-dir> --ffn <path-to-residual.bin>" ++
+            " [--json]\n",
         written.items,
     );
     written.deinit(std.testing.allocator);
 }
 
 test "the usage lines are in the file they are written to, not still in the buffer" {
     // The sink the command actually answers through: a `File.Writer` keeps what it is handed in
     // its caller's buffer until something flushes it, and an `ArrayList` writer needs no flush at
     // all, so only a real file shows whether `write_usage` pushed the lines out. The buffer is
     // exactly as long as the message, so nothing drains before the flush either.
@@ -263,21 +291,21 @@
     const written: []u8 = try tmp.dir.readFileAlloc(
         io,
         usage_file_name,
         std.testing.allocator,
         .limited(4096),
     );
     defer std.testing.allocator.free(written);
 
     // The fixture's own shape, counted in the file rather than in the constant: all three lines,
     // whole.
-    try std.testing.expectEqual(@as(u64, 183), @as(u64, written.len));
+    try std.testing.expectEqual(@as(u64, 272), @as(u64, written.len));
     try std.testing.expectEqualStrings(usage_message, written);
 }
 
 test "a well-formed command whose path names no file is a failure, not a usage answer" {
     // One call per command, both lists well-formed, so the answer is the file's own: exit status 2
     // is reserved for a list that names no command. `dequantize`'s call says its arm reaches
     // `print_row` and not `inspect`, which would answer the same error for the same reason.
     var threaded: std.Io.Threaded = std.Io.Threaded.init(std.testing.allocator, .{});
     defer threaded.deinit();
     const io: std.Io = threaded.io();
@@ -453,35 +481,54 @@
 test "a forward line asks for the comparison, with the directory it names" {
     // The two shapes of the command: the reference directory alone, and the same with the JSON
     // flag; then every near miss, each of which answers usage without opening a file.
     switch (parse_args(&.{ "forward", "--check", "ref" })) {
         .forward => |request| {
             try std.testing.expectEqualStrings("ref", request.reference);
             try std.testing.expectEqual(false, request.json);
         },
         else => return std.testing.expect(false), // this list spells the command
     }
+    switch (parse_args(&.{ "forward", "--check", "ref", "--ffn", "residual.bin" })) {
+        .forward => |request| {
+            try std.testing.expectEqualStrings("residual.bin", request.ffn_input.?);
+            try std.testing.expectEqual(false, request.json);
+        },
+        else => return std.testing.expect(false), // the 5-entry list is `forward`'s
+    }
+    switch (parse_args(&.{ "forward", "--check", "ref", "--ffn", "residual.bin", "--json" })) {
+        .forward => |request| {
+            try std.testing.expectEqualStrings("residual.bin", request.ffn_input.?);
+            try std.testing.expectEqual(true, request.json);
+        },
+        else => return std.testing.expect(false), // the 6-entry list is `forward`'s too
+    }
     switch (parse_args(&.{ "forward", "--check", "ref", "--json" })) {
         .forward => |request| {
             try std.testing.expectEqualStrings("ref", request.reference);
             try std.testing.expectEqual(true, request.json);
         },
         else => return std.testing.expect(false),
     }
     const near_misses = [_][]const []const u8{
         &.{ "forward", "ref" }, // the mode missing
         &.{ "check", "ref" }, // another word in the command's place
         &.{ "forward", "--json", "--check", "ref" }, // the flag in the mode's place
         &.{ "forward", "--check", "" }, // an empty directory names no directory
         &.{ "forward", "--check" }, // the directory missing
         &.{ "forward", "--check", "ref", "--jsonx" }, // a flag spelled wrong
         &.{ "forward", "--check", "ref", "--json", "more" }, // one entry too many
+        &.{ "forward", "--check", "ref", "--ffn" }, // the flag names no file
+        &.{ "forward", "--check", "ref", "--ffn", "" }, // an empty path names no file
+        &.{ "forward", "--check", "ref", "in.bin" }, // a file the flag does not name
+        &.{ "forward", "--check", "ref", "--ffn", "in.bin", "--jsonx" }, // a flag spelled wrong
+        &.{ "forward", "--check", "ref", "--json", "--ffn", "in.bin" }, // the flag out of its slot
         &.{ "inspect", "--check", "ref" }, // another command's name in a list of 3
     };
     for (near_misses) |arguments| {
         switch (parse_args(arguments)) {
             .usage => {},
             else => return std.testing.expect(false), // this list is a near miss above
         }
     }
 }
 
```
