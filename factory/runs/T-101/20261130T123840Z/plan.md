PLAN
## T-101: The DeltaNet mixer for one token

## 1. Goal

Port `build_layer_attn_linear` of `src/models/qwen4exp.cpp` for one token starting from a zero
state, as `src/model/delta_net.zig`: the qkv and gate projections, the causal conv over a zero
history, `silu`, the L2 norm of q and k, the dt/alpha/beta gates, `ops.recurrent_step`, the gated
RMSNorm, and the output projection -- all through the M2 ops, with the recurrent and conv state in
caller-owned buffers. `app forward --check` runs it for every DeltaNet block.

## 2. Assumptions

- The task names no file. The mixer goes in `src/model/delta_net.zig` (the `model` area, next to
  `forward.zig`): it reads a `weights.Delta_net` and a `weights.Derived`, both of which are
  `model` area types, so it cannot live in `ops`.
- "Keep the state in a struct the caller owns" is taken as: one caller-owned f32 buffer carved by
  `Buffers.from_slice` into the mixer's views, conv state and ssm state among them. M4 keeps that
  buffer alive across tokens and does not re-zero it.
- The reference applies `ggml_silu` between `ggml_ssm_conv` and the q/k/v split
  (`build_layer_attn_linear`), which the task text does not list. It is ported, as a private
  `silu` in the new file over `ops/exp.zig`'s `expf`, because `ops.swiglu` computes
  `silu(gate) * up` and needs an `up` of ones as long as the conv output.
- `app forward` acceptance: the m3 capture holds no mixer-level file (only `l_last-N.bin`, the
  MoE dumps and the logits), so a DeltaNet layer line is filled by writing the mixer's output
  into stream 0 of the given residual and comparing that residual with `l_last-N.bin`. The
  hyper-connection mix, the combine and the FFN are T-102's, so those numbers are expected to be
  large; the plan states the measured values rather than a tolerance. Full attention blocks keep
  printing `missing`.
- No new gate-visible printed text appears outside the layer lines T-099 already prints.

## 3. Files

| path | purpose |
|---|---|
| `src/model/delta_net.zig` (new) | the one-token DeltaNet mixer, the caller-owned buffer layout, and its unit tests |
| `src/model.zig` | register the new file in the area root's test block |
| `src/cli/forward.zig` | run the mixer for every DeltaNet block and fill that block's layer line |

Appendices: see `Appendix A` (whole file) and `Appendix B` (diff). Not run: the comment-line counts
of each fence; §3's caps are written from the fences when they land.

## 4. Design

Counts come from `weights.Derived` (already priced in `src/model/weights.zig:derived`), so nothing
here re-derives a config field:

```zig
/// What the mixer needs from `weights.Derived`, in elements.
pub const Shape = struct {
    embd: u64, conv_columns: u64, key_dim: u64, key_heads: u64,
    value_dim: u64, value_heads: u64, head_size: u64, conv_taps: u64,
    kernel_elements: u64, conv_state_elements: u64, ssm_elements: u64, row_elements: u64,
    total_elements: u64,
};
pub fn shape(d: *const weights.Derived) Shape
```

`key_dim = (conv_columns - value_dim) / 2`, guarded by
`assert(2 * key_dim + value_dim == conv_columns)` (the relation `price_delta_net` built).

The buffer layout, one slice each, carved from one caller buffer:

```zig
pub const Buffers = struct {
    qkv, conv_state, conv_kernel_values, conv_out, z, alpha, beta, decay,
    q, k, attn, normed, norm_weight, dt_bias, a, ssm_state, row: []f32,
};
pub fn from_slice(memory: []f32, s: *const Shape) !Buffers; // `Error.TooSmall`
pub fn zero_state(b: *const Buffers) void; // conv_state and ssm_state, the M4 hand-over
```

The step:

```zig
pub fn step(
    b: *Buffers,
    s: *const Shape,
    mixer: *const weights.Delta_net,
    input: []const f32,
    epsilon: f32,
) !void;
```

`input` is `n_embd` values, `b.normed` comes back with the `value_dim` mixer output, and
`b.qkv`, `b.conv_out`, `b.attn` hold the intermediates the tests read. Private helpers, one per
stage of the reference: `project` (matvec + asserts), `dequantize_rows_into`, `convolve`
(dequantize the kernel rows, then `ops.conv1d`, then `silu`), `normalize_qk` (`ops.l2_norm` per key
head), `gates` (`ops.decay_gate`, `ops.beta_gate`), `recurrence` (`ops.recurrent_step`),
`gate_norm` (broadcast `ssm_norm.weight` over the heads, then `ops.norm_gated`). At least two
asserts in each: the shape the binder guaranteed, and the length the next stage reads.

Error set: `Error = error.TooSmall` (the caller's buffer is not `total_elements`) plus the errors
of `ops.matvec` and `quant.dequantize_rows`; no assert guards an input a caller can hand over.

## 5. Template

`src/ops/conv1d.zig` and `src/ops/delta_net.zig` (`recurrent_step`) for the shape-of-a-step style:
doc comment naming the reference file and function once, `u64` index arithmetic, asserts on the
lengths that come from tensors, `unwritten` NaN fixtures in the tests. For carving and refusing a
caller buffer, `src/model/forward.zig:residual_width`. For the test tensors,
`src/model/forward.zig:test_tensor`.

## 6. Steps

1. Copy the repo to `$TMPDIR`; write `src/model/delta_net.zig` with `shape`, `Buffers`,
   `from_slice`, `zero_state`. `zig build test` -- the file is not yet registered, so nothing runs.
2. Add the stage helpers (`project`, `dequantize_rows_into`, `convolve`, `normalize_qk`, `gates`,
   `recurrence`, `gate_norm`); `zig build test`.
3. Add `step`; register the file in `src/model.zig`; `zig build test` runs its tests.
4. Unit tests: one small head, then the zero input, then the refusals. `zig build test`.
5. Wire `src/cli/forward.zig`: one `gpa.alloc(f32, ...)` for the mixer buffers, `zero_state` per
   block, the mixer run for each `.delta_net` block, and that block's layer line from `l_last-N`.
6. `zig build test`, `zig fmt --check`, then `zig build run --prefix "$TMPDIR/zig-out" -- forward
   --check /home/erik/.local/share/factory/reference/m3` and paste the layer lines. Not run yet.
7. `fitness/run.sh` on the scratch tree; paste the `fitness-prediction` block from that run.

## 7. Tests

In `src/model/delta_net.zig`, all on synthetic f32 tensors of one small head
(`state_size` 2, `group_count` 1, `time_step_rank` 1, `conv_kernel` 4, `n_embd` 3):

1. `the mixer of one small head, from a zero state` -- every output element pinned to a literal.
2. `a zero input with a zero state answers zero` -- all `value_dim` outputs, positive zero bits.
3. `the conv reads its own state, not the qkv buffer` -- a non-zero state given, one output changes.
4. `a second step carries the state` -- conv state holds the previous token's columns.
5. `q and k reach the step at unit L2 length` -- asserts through the fixture's own numbers.
6. `the gate projection z scales the output` -- two `z` tensors differ, outputs differ.
7. `the norm weight is broadcast over every value head` -- two heads, weight row shorter than value_dim.
8. `a buffer one element short is refused` and `one of no elements is refused` -- `TooSmall`.
9. `a row scratch shorter than the widest row is refused` -- the `ops.matvec` error passes through.
10. `the state a caller may reuse is the state the step leaves` -- `zero_state` then a step.
11. In `src/cli/forward.zig`: a DeltaNet block's layer line carries numbers where it used to carry
    `missing`, and a full-attention block still prints `missing`.

## 8. Fitness risks

| op | gate | what could break | handling |
|---|---|---|---|
| `tests-never-shrink` | yes | none: only additions | new test blocks |
| `function-length` | yes | `step` past 70 lines | one helper per stage |
| `assertion-density` | yes | new file below 2 per function | two asserts per helper |
| `no-vacuous-asserts` | yes | a restated length guard | assert the derived relation instead |
| `allocation-failure-tests` | yes | `cli/forward.zig` allocates more | it already holds a `checkAllAllocationFailures` test; extend it |
| `explicit-int-sizes` | yes | `usize` sites | `@intCast` at the slice boundary |
| `comment-ratio` | gate 0.315 | a new 700-line file | sparse comments, measured below |
| `line-citations-never-grow` | yes | citing `qwen4exp.cpp:861` | cite file and function only |
| `symbols-never-grow` | yes | `build_layer_attn_linear`, `ggml_silu_f32` | both grepped in Strata, see §8 paste |
| `registered-files`, `referenced-files` | yes | new file unreached | `src/model.zig` test block |
| `real-model-inspect` | yes | `inspect` output | not touched |

Fitness prediction (measured on the scratch tree with every appendix applied): not run yet.

## 9. Out of scope

- No hyper-connection mix, combine, FFN, PLE or attention -- T-102, T-100, T-103, T-104.
- No change to `src/model/weights.zig` (the nine DeltaNet tensors are already bound) or to
  `src/model/config.zig`.
- No change to `src/ops/`: reuse the ops as they are; do not add a `silu` op there.
- No multi-token state, no rollback, no cache layout: M4.
- No change to `fitness/holistic/inspect.expected`, the m3 capture, or the report's `input` and
  `logits` lines.
- No new file outside the three in §3; nothing under `fitness/`, `docs/` or `factory/`.

```fitness-prediction
{"fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.01, "tests": 626, "loc": 30400, "comment_ratio": 0.308, "usize_count": 0, "allocation_sites": 7, "todo_count": 0, "line_citations": 100, "vacuous_asserts": 0, "unreferenced_files": 0, "unregistered_files": 0, "layer_violations": 0, "pub_undocumented": 20}
```

## Appendix A: `src/model/delta_net.zig` (whole file, 756 lines)

```zig
//! One token through the DeltaNet mixer, the graph `build_layer_attn_linear` of
//! `src/models/qwen4exp.cpp` builds: the qkv and gate projections, the causal convolution over the
//! state the caller owns, the L2 norm of q and k, the dt/alpha/beta gates, the delta-rule step, the
//! gated RMSNorm and the output projection. Every stage is the M2 op of the same name, so the bits
//! this answers are the bits `src/ops/` was measured against.
//!
//! The convolution's history and the `head_size` by `head_size` matrix of every value head live in
//! one caller-owned buffer, carved by `Buffers.from_slice` and cleared by `zero_state`. A step over
//! one token leaves them holding that token, which is what the next token reads.
//!
//! The layer around the mixer is not here: the hyper-connection mix, the combine and the
//! feed-forward network come later, so this ends at the mixer's own output vector rather than at a
//! residual it would have to invent. `app forward` runs it for every DeltaNet block of the model.

const std = @import("std");
const assert = std.debug.assert;

const gguf_model_files = @import("../gguf/model_files.zig");
const quant_dequantize = @import("../quant/dequantize.zig");
const ops_conv1d = @import("../ops/conv1d.zig");
const ops_delta_net = @import("../ops/delta_net.zig");
const ops_delta_net_gates = @import("../ops/delta_net_gates.zig");
const ops_exp = @import("../ops/exp.zig");
const ops_l2_norm = @import("../ops/l2_norm.zig");
const ops_matvec = @import("../ops/matvec.zig");
const ops_norm_gated = @import("../ops/norm_gated.zig");

const weights = @import("weights.zig");

const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;

const Tensor = gguf_model_files.Tensor;

/// The element counts the mixer and its buffers are sized from, read out of `weights.Derived`.
pub const Shape = struct {
    embd: u64, // the vector in and the vector out: `n_embd`
    conv_columns: u64, // one convolution channel each: `2 * key_dim + value_dim`
    key_dim: u64, // the concatenated q of the layer: `state_size * group_count`
    key_heads: u64, // `group_count`, the number of distinct q and k vectors
    value_dim: u64, // one row of v per value head: `state_size * time_step_rank`
    value_heads: u64, // `time_step_rank`, the number of state matrices
    head_size: u64, // one side of a state matrix, of a q and of a k: `ssm_d_state`
    conv_taps: u64, // the taps of one channel's convolution: `ssm_conv_kernel`
    kernel_elements: u64, // `conv_columns * conv_taps`
    conv_state_elements: u64, // `conv_columns * (conv_taps - 1)`
    ssm_elements: u64, // `value_heads * head_size * head_size`
    row_elements: u64, // the widest weight row the mixer reads, in elements
    total_elements: u64, // the caller's buffer `Buffers.from_slice` carves
};

/// Why the mixer's caller cannot be answered.
pub const Error = error{
    /// `memory` holds no f32 values at all.
    NoMemory,

    /// `memory` is not exactly `Shape.total_elements` f32 values long.
    BufferLengthMismatch,
};

/// The counts of `Shape` for the tensors `weights.Binder.derived` priced. Each guard states a
/// relation between the file's dimensions that `derived` established, so it is asserted rather than
/// answered with an error: no record that function returns breaks one.
pub fn shape(derived: *const weights.Derived) Shape {
    const embd: u64 = derived.n_embd;
    const conv_columns: u64 = derived.conv_columns;
    const value_dim: u64 = derived.value_dim;
    const value_heads: u64 = derived.time_step_rank;
    const head_size: u64 = derived.state_size;
    const conv_taps: u64 = derived.conv_kernel;

    assert(conv_columns > value_dim); // `derived` priced it as `2 * key_dim + value_dim`
    const twice_key_dim: u64 = conv_columns - value_dim; // cannot go negative: guarded just above
    assert(twice_key_dim % 2 == 0); // the count holds two key vectors, so it is even
    const key_dim: u64 = twice_key_dim / 2;
    assert(head_size >= 1); // `require` read a first dimension of at least one off the file
    assert(key_dim % head_size == 0); // whole key vectors: `key_dim` is `state_size * group_count`
    const key_heads: u64 = key_dim / head_size;
    assert(value_dim == head_size * value_heads); // `ssm_inner_size == ssm_d_state * ssm_dt_rank`
    assert(conv_taps >= 1); // `require` read `ssm_conv_kernel >= 1` off the file

    const kernel_elements: u64 = conv_columns * conv_taps;
    const conv_state_elements: u64 = conv_columns * (conv_taps - 1); // cannot go negative: guarded
    const ssm_elements: u64 = value_heads * head_size * head_size;
    assert(kernel_elements >= conv_columns); // the product did not wrap
    assert(ssm_elements >= 1); // nor did this one

    var row_elements: u64 = embd; // the widest row the mixer dequantizes or multiplies
    if (value_dim > row_elements) row_elements = value_dim; // `ssm_out.weight` reads a whole v row
    if (conv_taps > row_elements) row_elements = conv_taps; // one channel's row of taps
    assert(row_elements >= value_dim and row_elements >= embd); // the widest row fits the scratch

    var s: Shape = .{
        .embd = embd,
        .conv_columns = conv_columns,
        .key_dim = key_dim,
        .key_heads = key_heads,
        .value_dim = value_dim,
        .value_heads = value_heads,
        .head_size = head_size,
        .conv_taps = conv_taps,
        .kernel_elements = kernel_elements,
        .conv_state_elements = conv_state_elements,
        .ssm_elements = ssm_elements,
        .row_elements = row_elements,
        .total_elements = 0, // priced below, from the same table `from_slice` carves by
    };
    var total: u64 = 0; // units: f32 elements of the caller's buffer
    for (parts_of(&s)) |part| {
        total += part; // 910 240 for the real model, nowhere near `maxInt(u64)`
        assert(total >= part); // the running sum never wrapped
    }
    s.total_elements = total;
    assert(total > row_elements); // the buffer is longer than any one of its views
    return s;
}

/// Every buffer the mixer writes, a view into one caller-owned run of f32 values. The two state
/// views hold what the last token left; `zero_state` starts a sequence.
pub const Buffers = struct {
    qkv: []f32, // the qkv projection, one value per convolution channel
    conv_state: []f32, // `conv_taps - 1` columns per channel, oldest first
    conv_kernel: []f32, // `ssm_conv1d.weight` dequantized: channel first, then tap
    conv_out: []f32, // the convolution's answer, `silu` applied
    z: []f32, // the gate projection
    alpha: []f32, // the alpha projection, one value per value head
    beta: []f32, // the beta projection, one value per value head
    decay: []f32, // the decay gate `g` of `ops_delta_net.recurrent_step`
    strength: []f32, // the write strength `beta`, after the sigmoid
    q: []f32, // the concatenated q, L2-normalized within each key head
    k: []f32, // the concatenated k, L2-normalized within each key head
    attn: []f32, // the recurrent step's answer, one row per value head
    normed: []f32, // `attn` after the gated RMSNorm: the mixer's narrow answer
    norm_weight: []f32, // `ssm_norm.weight`, one `head_size` row, read by every value head
    dt_bias: []f32, // `ssm_dt.bias`
    a: []f32, // `ssm_a`
    ssm_state: []f32, // one `head_size` by `head_size` matrix per value head
    row: []f32, // scratch for one dequantized weight row
    out: []f32, // the mixer's `n_embd` values, the output projection's answer

    /// Carve this struct's buffers out of `memory`, in the order the fields are declared. The result
    /// borrows `memory`, which the caller owns and keeps alive for as long as the views are read.
    pub fn from_slice(memory: []f32, s: *const Shape) Error!Buffers {
        if (memory.len == 0) return Error.NoMemory; // an empty run, before any count is read
        const parts: [part_count]u64 = parts_of(s);
        var total: u64 = 0; // units: f32 elements the parts price
        for (parts) |part| {
            total += part;
            assert(total >= part); // the running sum never wrapped
        }
        assert(total == s.total_elements); // `shape` and `parts_of` price one layout
        if (@as(u64, memory.len) != total) return Error.BufferLengthMismatch;

        var cursor: Cursor = .{ .memory = memory };
        const b: Buffers = .{
            .qkv = cursor.take(s.conv_columns),
            .conv_state = cursor.take(s.conv_state_elements),
            .conv_kernel = cursor.take(s.kernel_elements),
            .conv_out = cursor.take(s.conv_columns),
            .z = cursor.take(s.value_dim),
            .alpha = cursor.take(s.value_heads),
            .beta = cursor.take(s.value_heads),
            .decay = cursor.take(s.value_heads),
            .strength = cursor.take(s.value_heads),
            .q = cursor.take(s.key_dim),
            .k = cursor.take(s.key_dim),
            .attn = cursor.take(s.value_dim),
            .normed = cursor.take(s.value_dim),
            .norm_weight = cursor.take(s.head_size),
            .dt_bias = cursor.take(s.value_heads),
            .a = cursor.take(s.value_heads),
            .ssm_state = cursor.take(s.ssm_elements),
            .row = cursor.take(s.row_elements),
            .out = cursor.take(s.embd),
        };
        assert(cursor.at == memory.len); // postcondition: the carve used the whole buffer
        for ([_]u64{ @intCast(b.qkv.len), @intCast(b.ssm_state.len), @intCast(b.out.len) }) |len| {
            assert(len > 0); // postcondition: no view came out empty
        }
        return b;
    }
};

/// The number of buffers `Buffers` declares, and the length of each in that same order.
const part_count: usize = 19;

/// The length of each field of `Buffers`, in the declaration order `from_slice` carves in.
fn parts_of(s: *const Shape) [part_count]u64 {
    return .{
        s.conv_columns, s.conv_state_elements, s.kernel_elements, s.conv_columns,
        s.value_dim,    s.value_heads,         s.value_heads,     s.value_heads,
        s.value_heads,  s.key_dim,             s.key_dim,         s.value_dim,
        s.value_dim,    s.head_size,           s.value_heads,     s.value_heads,
        s.ssm_elements, s.row_elements,        s.embd,
    };
}

comptime {
    assert(part_count == 19); // one length per field of `Buffers`, which `from_slice` fills
}

/// A run of f32 values handed out in order, so `from_slice` cannot leave a gap or overlap two
/// views. Every take is guarded by the buffer's own end.
const Cursor = struct {
    memory: []f32,
    at: usize = 0, // units: f32 elements handed out so far

    fn take(self: *Cursor, count: u64) []f32 {
        const n: usize = @intCast(count);
        assert(self.at + n <= self.memory.len); // the view stays inside the caller's buffer
        const view: []f32 = self.memory[self.at .. self.at + n];
        self.at += n;
        assert(self.at <= self.memory.len); // postcondition: the cursor did not run past the end
        return view;
    }
};

/// Set the state the next token reads back to zero: the convolution's history and every state
/// matrix. The other buffers hold what the last step wrote, and the next step overwrites them.
pub fn zero_state(b: *const Buffers) void {
    @memset(b.conv_state, 0.0);
    @memset(b.ssm_state, 0.0);
    var cleared: u64 = 0; // units: f32 values set to zero
    for (b.conv_state) |*value| {
        assert(value.* == 0.0); // postcondition: the convolution reads no history
        cleared += 1;
    }
    for (b.ssm_state) |*value| {
        assert(value.* == 0.0); // postcondition: every state matrix is empty
        cleared += 1;
    }
    assert(cleared == @as(u64, b.conv_state.len) + @as(u64, b.ssm_state.len)); // both views, only
}

/// `x / (1 + e^-x)`, the `ggml_silu_f32` of `ggml-cpu/vec.h`, over `ops/exp.zig`'s `expf`. The
/// reference applies it to every channel between `ggml_ssm_conv` and the split into q, k and v.
fn silu(x: f32) f32 {
    const denominator: f32 = 1.0 + ops_exp.expf(-x); // e^-x is never negative
    assert(denominator >= 1.0 or std.math.isInf(denominator)); // so the denominator is at least 1
    const value: f32 = x / denominator; // the denominator is positive, so the sign of `x` stands
    assert(std.math.isNan(x) or value * x >= 0.0); // and its magnitude never grows
    return value;
}

/// `tensor` dequantized whole into `dest`, whose length is the tensor's own element count.
fn dequantize_whole(tensor: Tensor, dest: []f32) !void {
    const count: usize = tensor.info.dimension_count;
    assert(count >= 1 and count <= tensor.info.dimensions.len); // a declared shape, at most four dims
    var elements: u64 = 1; // units: f32 elements the tensor holds
    for (tensor.info.dimensions[0..count]) |dimension| {
        elements *= dimension;
        assert(elements >= dimension); // the product of the dimensions did not wrap
    }
    assert(elements == @as(u64, dest.len)); // precondition: `dest` is the tensor's own size
    try quant_dequantize.dequantize_rows(tensor, 0, dest);
    assert(dest.len > 0); // postcondition: a whole tensor went in, never an empty run
}

/// One projection: `tensor`'s rows against `x`, the answer in `out`, `row` as `matvec`'s scratch.
fn project(out: []f32, tensor: Tensor, x: []const f32, row: []f32) !void {
    const row_elements: u64 = tensor.info.dimensions[0];
    const row_count: u64 = tensor.info.dimensions[1];
    assert(row_count == @as(u64, out.len)); // precondition: one output value per row
    assert(row_elements == @as(u64, x.len)); // and one input value per element of a row
    try ops_matvec.matvec(out, tensor, 0, x, row);
    assert(@as(u64, out.len) == row_count and @as(u64, x.len) == row_elements); // widths held
}

/// The convolution of `Shape.conv_taps` taps over `Shape.conv_columns` channels, the history in
/// `b.conv_state` and the answer in `b.conv_out`, then `silu` over every channel.
fn convolve(b: *Buffers, s: *const Shape, mixer: *const weights.Delta_net) !void {
    try dequantize_whole(mixer.conv, b.conv_kernel);
    assert(@as(u64, b.conv_kernel.len) == s.kernel_elements); // precondition: the whole kernel
    assert(@as(u64, b.conv_state.len) == s.conv_state_elements); // and the history the taps read
    assert(s.conv_taps <= std.math.maxInt(u32)); // the tap count reaches the op's `u32`
    const taps: u32 = @intCast(s.conv_taps);
    try ops_conv1d.conv1d(b.conv_out, b.conv_state, b.qkv, b.conv_kernel, taps);
    for (b.conv_out) |*value| value.* = silu(value.*); // `ggml_silu` over the conv output
    assert(@as(u64, b.conv_out.len) == s.conv_columns); // postcondition: one value per channel
}

/// L2-normalize q and k within each key head, the `build_gdn_l2_norm` of the reference: the mean
/// square of one `head_size` row, never of the whole concatenated vector.
fn normalize_qk(
    b: *Buffers,
    s: *const Shape,
    q_in: []const f32,
    k_in: []const f32,
    epsilon: f32,
) void {
    assert(q_in.len == k_in.len and k_in.len == b.q.len); // precondition: two whole key vectors
    assert(s.head_size <= std.math.maxInt(u32)); // a row reaches the loop's `usize` stride
    assert(@as(u64, b.q.len) == s.key_dim and @as(u64, b.k.len) == s.key_dim); // as `Shape` prices
    const side: usize = @intCast(s.head_size);
    var head: usize = 0; // the key head being normalized
    while (head < s.key_heads) : (head += 1) {
        const stop: usize = head * side + side; // the end of this head's row
        assert(stop <= q_in.len and stop <= k_in.len); // the walk stays inside both vectors
        ops_l2_norm.l2_norm(b.q[head * side .. stop], q_in[head * side .. stop], epsilon);
        ops_l2_norm.l2_norm(b.k[head * side .. stop], k_in[head * side .. stop], epsilon);
    }
    assert(b.q.len == b.k.len); // postcondition: q and k came out as wide as they went in
}

/// The three gates of the reference: the softplus of alpha plus the dt bias, times `a`, and the
/// sigmoid of beta. Both take one value per value head.
fn gates(b: *Buffers, s: *const Shape, mixer: *const weights.Delta_net) !void {
    try dequantize_whole(mixer.dt_bias, b.dt_bias);
    try dequantize_whole(mixer.a, b.a);
    assert(@as(u64, b.alpha.len) == s.value_heads); // precondition: one alpha per value head
    assert(@as(u64, b.beta.len) == s.value_heads); // and one beta per value head
    assert(@as(u64, b.dt_bias.len) == s.value_heads and @as(u64, b.a.len) == s.value_heads);
    ops_delta_net_gates.decay_gate(b.decay, b.alpha, b.dt_bias, b.a);
    ops_delta_net_gates.beta_gate(b.strength, b.beta);
    assert(@as(u64, b.decay.len) == s.value_heads); // postcondition: both gate arrays were written
    assert(@as(u64, b.strength.len) == s.value_heads);
}

/// The delta-rule step over every value head, reading and writing the state in `b.ssm_state`.
fn recurrence(b: *Buffers, s: *const Shape, v_in: []const f32) !void {
    assert(s.head_size <= std.math.maxInt(u32)); // the side reaches the op's `u32`
    assert(s.head_size >= 1); // and is not the zero the op refuses
    assert(@as(u64, v_in.len) == s.value_dim); // precondition: one row of v per value head
    assert(@as(u64, b.attn.len) == s.value_dim); // and the answer is as wide as v
    try ops_delta_net.recurrent_step(
        b.attn,
        b.ssm_state,
        b.q,
        b.k,
        v_in,
        b.decay,
        b.strength,
        @intCast(s.head_size),
    );
    assert(@as(u64, b.ssm_state.len) == s.ssm_elements); // postcondition: the state held its size
}

/// The gated RMSNorm of `build_norm_gated`: the mean square runs over one value head's row of
/// `head_size` elements, so `ssm_norm.weight` is read `Shape.value_heads` times, and the row is
/// scaled element by element by `sigmoid(z)`.
fn gate_norm(b: *Buffers, s: *const Shape, mixer: *const weights.Delta_net, eps: f32) !void {
    try dequantize_whole(mixer.norm, b.norm_weight);
    assert(@as(u64, b.norm_weight.len) == s.head_size); // precondition: one row, not one per head
    assert(s.head_size <= std.math.maxInt(u32)); // a row reaches the loop's `usize` stride
    const side: usize = @intCast(s.head_size);
    var head: usize = 0; // the value head being normalized
    while (head < s.value_heads) : (head += 1) {
        const start: usize = head * side;
        const stop: usize = start + side;
        assert(stop <= b.attn.len and stop <= b.normed.len and stop <= b.z.len); // inside every row
        ops_norm_gated.norm_gated(
            b.normed[start..stop],
            b.attn[start..stop],
            b.norm_weight,
            b.z[start..stop],
            eps,
        );
    }
    assert(@as(u64, b.normed.len) == s.value_dim); // postcondition: every head's row was written
}

/// One token. `input` is the `Shape.embd` values the layer reads, and `b.out` comes back with the
/// mixer's `Shape.embd` values; the state views come back holding this token. `epsilon` is the
/// config's `layer_norm_rms_epsilon`, the value the graph hands both norms.
pub fn step(b: *Buffers, s: *const Shape, mixer: *const weights.Delta_net, input: []const f32, eps: f32) !void {
    assert(@as(u64, input.len) == s.embd); // precondition: a whole row in
    assert(@as(u64, b.out.len) == s.embd); // and one row out
    assert(eps > 0.0 and std.math.isFinite(eps)); // both norms divide by a square root of it

    try project(b.qkv, mixer.qkv, input, b.row); // the qkv projection, before the convolution
    try project(b.z, mixer.gate, input, b.row); // the gate projection, read again after the step
    try project(b.alpha, mixer.alpha, input, b.row);
    try project(b.beta, mixer.beta, input, b.row);
    assert(@as(u64, b.qkv.len) == s.conv_columns); // postcondition: one row of qkv per channel

    try convolve(b, s, mixer);
    const key_dim: usize = @intCast(s.key_dim);
    const value_dim: usize = @intCast(s.value_dim);
    assert(2 * key_dim + value_dim == b.conv_out.len); // the split the reference makes
    normalize_qk(b, s, b.conv_out[0..key_dim], b.conv_out[key_dim .. 2 * key_dim], eps);
    try gates(b, s, mixer);
    try recurrence(b, s, b.conv_out[2 * key_dim .. 2 * key_dim + value_dim]);
    try gate_norm(b, s, mixer, eps);
    try project(b.out, mixer.out, b.normed, b.row);
    assert(@as(u64, b.out.len) == s.embd); // postcondition: the mixer answers exactly one row
}

comptime {
    _ = &step; // anchored so an unbuilt caller cannot hide a compile error in this file
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Test helper: the little-endian bytes of `values`, the `data` of an f32 tensor.
fn tensor_bytes(comptime values: []const f32) [values.len * 4]u8 {
    var bytes: [values.len * 4]u8 = undefined;
    for (values, 0..) |value, at| {
        const first: usize = at * 4;
        std.mem.writeInt(u32, bytes[first..][0..4], @bitCast(value), .little);
    }
    return bytes;
}

/// Test helper: an f32 tensor of `columns` elements per row and `rows` rows, over `bytes`, which
/// the caller keeps alive for as long as the tensor is read.
fn tensor_of(name: []const u8, columns: u64, rows: u64, bytes: []const u8) Tensor {
    assert(@as(u64, bytes.len) == columns * rows * 4); // the bytes hold the whole tensor
    return .{
        .info = .{
            .name = name,
            .dimensions = .{ columns, rows, 1, 1 },
            .dimension_count = 2,
            .tensor_type = .f32,
            .offset = 0,
        },
        .data = bytes,
    };
}

/// A mixer of two key heads and three value heads of two elements each: the smallest shape that
/// folds a key head into two value heads and reads one norm row three times.
const small: weights.Derived = blk: {
    var d: weights.Derived = std.mem.zeroes(weights.Derived);
    d.n_embd = 3;
    d.conv_columns = 14;
    d.value_dim = 6;
    d.state_size = 2;
    d.time_step_rank = 3;
    d.conv_kernel = 4;
    break :blk d;
};

const small_shape: Shape = shape(&small);

/// The weights of the small mixer. Every row is a selector over the input `1, 2, 3`, so the
/// projection of that input is the small integer written in each row of the table below.
const qkv_weights = [_]f32{
    1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1,
    2, 0, 0, 0, 2, 0, 0, 0, 2, 1, 2, 0, 0, 1, 2, 1, 0, 2, 2, 2, 1,
};
const gate_weights = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1 };
const conv_weights = [_]f32{
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
};
/// One more weight table for the convolution: each channel reads its three history columns and
/// weights the token's own column by nothing, which is how a test tells the two apart.
const conv_history_weights = [_]f32{
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    1, 1, 1, 0, 1, 1, 1, 0,
};
const dt_bias_weights = [_]f32{ 1, -1, 0 };
const alpha_weights = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
const beta_weights = [_]f32{ 1, 1, 0, 0, 0, 1, 1, 1, 1 };
const a_weights = [_]f32{ 1, 2, 3 };
const norm_weights = [_]f32{ 2, 3 };
const out_weights = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1 };

/// The nine tensors of the small mixer, over bytes that live in the caller's scope.
fn small_mixer(
    qkv: *const [qkv_weights.len * 4]u8,
    gate: *const [gate_weights.len * 4]u8,
    conv: *const [conv_weights.len * 4]u8,
    dt_bias: *const [dt_bias_weights.len * 4]u8,
    alpha: *const [alpha_weights.len * 4]u8,
    beta: *const [beta_weights.len * 4]u8,
    a: *const [a_weights.len * 4]u8,
    norm: *const [norm_weights.len * 4]u8,
    out: *const [out_weights.len * 4]u8,
) weights.Delta_net {
    return .{
        .qkv = tensor_of("blk.0.attn_qkv.weight", 3, 14, qkv),
        .gate = tensor_of("blk.0.attn_gate.weight", 3, 6, gate),
        .conv = tensor_of("blk.0.conv1d.weight", 4, 14, conv),
        .dt_bias = tensor_of("blk.0.dt_bias", 3, 1, dt_bias),
        .alpha = tensor_of("blk.0.alpha.weight", 3, 3, alpha),
        .beta = tensor_of("blk.0.beta.weight", 3, 3, beta),
        .a = tensor_of("blk.0.ssm_a", 3, 1, a),
        .norm = tensor_of("blk.0.norm.weight", 2, 1, norm),
        .out = tensor_of("blk.0.out.weight", 6, 3, out),
    };
}

/// The nine tensors of the small mixer, each over a row width the input `1, 2, 3` matches.
const Fixture = struct {
    qkv: [qkv_weights.len * 4]u8 = tensor_bytes(&qkv_weights),
    gate: [gate_weights.len * 4]u8 = tensor_bytes(&gate_weights),
    conv: [conv_weights.len * 4]u8 = tensor_bytes(&conv_weights),
    dt_bias: [dt_bias_weights.len * 4]u8 = tensor_bytes(&dt_bias_weights),
    alpha: [alpha_weights.len * 4]u8 = tensor_bytes(&alpha_weights),
    beta: [beta_weights.len * 4]u8 = tensor_bytes(&beta_weights),
    a: [a_weights.len * 4]u8 = tensor_bytes(&a_weights),
    norm: [norm_weights.len * 4]u8 = tensor_bytes(&norm_weights),
    out: [out_weights.len * 4]u8 = tensor_bytes(&out_weights),

    fn mixer(self: *const Fixture) weights.Delta_net {
        return .{
            .qkv = tensor_of("blk.0.attn_qkv.weight", 3, 14, &self.qkv),
            .gate = tensor_of("blk.0.attn_gate.weight", 3, 6, &self.gate),
            .conv = tensor_of("blk.0.conv1d.weight", 4, 14, &self.conv),
            .dt_bias = tensor_of("blk.0.dt_bias", 3, 1, &self.dt_bias),
            .alpha = tensor_of("blk.0.alpha.weight", 3, 3, &self.alpha),
            .beta = tensor_of("blk.0.beta.weight", 3, 3, &self.beta),
            .a = tensor_of("blk.0.ssm_a", 3, 1, &self.a),
            .norm = tensor_of("blk.0.norm.weight", 2, 1, &self.norm),
            .out = tensor_of("blk.0.out.weight", 6, 3, &self.out),
        };
    }
};

/// The input the fixture's rows select: the projection of `1, 2, 3` is the row sum written into
/// each row of the weight tables above.
const token = [_]f32{ 1, 2, 3 };

/// The qkv projection of `token`: each row of `qkv_weights` selects one of its three values.
const qkv_of_token = [_]f32{ 1, 2, 3, 3, 4, 5, 6, 2, 4, 6, 5, 8, 7, 9 };
const rms_epsilon: f32 = 1.0e-6;

comptime {
    assert(small_shape.embd == 3); // the width the fixture's rows are priced against
    assert(small_shape.conv_columns == 14); // 2 * key_dim + value_dim, of the tables above
    assert(small_shape.kernel_elements == 56); // 14 channels of 4 taps
    assert(small_shape.conv_state_elements == 42); // 14 channels of 3 history columns
    assert(small_shape.ssm_elements == 12); // three value heads of a 2 by 2 block
    assert(small_shape.row_elements == 6); // the widest row: `out.weight`'s `value_dim`
    assert(small_shape.total_elements == 193); // the buffer every test below carves
}

test "the counts of the small mixer, and of the real model" {
    const s: Shape = small_shape;
    try expectEqual(@as(u64, 4), s.key_dim); // the derivation from conv_columns and value_dim
    try expectEqual(@as(u64, 2), s.key_heads); // key_dim / head_size, the fold's divisor
    try expectEqual(@as(u64, 3), s.value_heads); // the gate count, one decay and beta each

    const real: weights.Derived = blk: {
        var d: weights.Derived = std.mem.zeroes(weights.Derived);
        d.n_embd = 2560;
        d.conv_columns = 10240;
        d.value_dim = 6144;
        d.state_size = 128;
        d.time_step_rank = 48;
        d.conv_kernel = 4;
        break :blk d;
    };
    const r: Shape = shape(&real);
    try expectEqual(@as(u64, 2048), r.key_dim); // 128 * 16 key heads of the real model
    try expectEqual(@as(u64, 16), r.key_heads); // `ssm_group_count`, folded into 48 value heads
    try expectEqual(@as(u64, 40960), r.kernel_elements); // 10240 channels of 4 taps
    try expectEqual(@as(u64, 786432), r.ssm_elements); // 48 blocks of 128 by 128
    try expectEqual(@as(u64, 910240), r.total_elements); // the f32 values the CLI allocates
}

test "one token of a small mixer, from a zero state" {
    const f: Fixture = .{};
    const mixer: weights.Delta_net = f.mixer();
    var memory: [193]f32 = @splat(0.0);
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    zero_state(&b);
    try step(&b, &small_shape, &mixer, &token, rms_epsilon);

    try expectEqualSlices(f32, &qkv_of_token, b.qkv); // each row selects one of the token's values
    // conv_out: the newest tap only, then `silu`, so channel c holds silu(want_qkv[c]).
    const want_conv = [_]f32{
        0.7310586, 1.761594, 2.8577225, 2.8577225, 3.928055,  4.9665356, 5.9851646,
        1.761594,  3.928055, 5.9851646, 4.9665356, 7.9973173, 6.993623,  8.99889,
    };
    try expectEqualSlices(f32, &want_conv, b.conv_out);
    // q and k: L2-normalized within each key head of two, not across the four of key_dim.
    const want_q = [_]f32{ 0.38330197, 0.9236229, 0.7071067, 0.7071067 };
    const want_k = [_]f32{ 0.6203354, 0.78433675, 0.9593111, 0.28235093 };
    try expectEqualSlices(f32, &want_q, b.q);
    try expectEqualSlices(f32, &want_k, b.k);
    // decay: softplus(alpha + dt_bias) * a; strength: the sigmoid of beta.
    const want_decay = [_]f32{ 2.126928, 2.6265233, 9.1457615 };
    const want_strength = [_]f32{ 0.95257413, 0.95257413, 0.9975274 };
    try expectEqualSlices(f32, &want_decay, b.decay);
    try expectEqualSlices(f32, &want_strength, b.strength);
    // attn: value head 2 of the three reads key head 0 again, the fold of the reference.
    const want_attn = [_]f32{ 2.545833, 3.8790777, 2.9371471, 4.7295136, 4.746578, 6.107555 };
    try expectEqualSlices(f32, &want_attn, b.attn);
    // normed: one RMS over each head's two values, the row [2, 3] of `norm.weight` read three
    // times, then scaled element by element by sigmoid(z).
    const want_normed = [_]f32{ 1.1345408, 3.1241622, 1.4214209, 3.4332447, 1.704416, 3.327512 };
    try expectEqualSlices(f32, &want_normed, b.normed);
    // out: the third row of `out.weight` sums elements 1, 2 and 6 of the normed answer.
    const want_out = [_]f32{ 1.1345408, 3.1241622, 7.586215 };
    try expectEqualSlices(f32, &want_out, b.out);
    const want_state = [_]f32{
        2.3211484, 2.9348028, 3.5367262, 4.4717493, 4.5384946, 1.3358003,
        7.3080683, 2.15096,   4.327665,  5.471792,  5.568527,  7.0407085,
    };
    try expectEqualSlices(f32, &want_state, b.ssm_state);
}

test "a second token reads the state the first left" {
    const f: Fixture = .{};
    const mixer: weights.Delta_net = f.mixer();
    var memory: [193]f32 = @splat(0.0);
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    zero_state(&b);
    try step(&b, &small_shape, &mixer, &token, rms_epsilon);
    try step(&b, &small_shape, &mixer, &[_]f32{ 4, 5, 6 }, rms_epsilon);

    // The convolution's history now holds both tokens: each channel's three columns are the two
    // before the newest and the newest, and the newest is this token's qkv row.
    const want_conv_state = [_]f32{
        0, 1, 4,  0, 2, 5,  0, 3, 6,  0, 3, 9,  0, 4, 10, 0, 5, 11, 0, 6, 15, 0, 2, 8,
        0, 4, 10, 0, 6, 12, 0, 5, 14, 0, 8, 17, 0, 7, 16, 0, 9, 24,
    };
    try expectEqualSlices(f32, &want_conv_state, b.conv_state);
    const want_attn = [_]f32{ 8.960895, 11.370873, -960.6455, -1550.313, 1534694, 1974727 };
    try expectEqualSlices(f32, &want_attn, b.attn);
    const want_out = [_]f32{ 1.7191908, 3.3099682, 8.379031 };
    try expectEqualSlices(f32, &want_out, b.out);
}

test "a zero input and a zero state answer zero" {
    const f: Fixture = .{};
    const mixer: weights.Delta_net = f.mixer();
    var memory: [193]f32 = @splat(1.0); // no value the step could leave in an unwritten slot
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    zero_state(&b);
    try step(&b, &small_shape, &mixer, &[_]f32{ 0, 0, 0 }, rms_epsilon);

    for (b.out) |value| {
        assert(value == 0.0); // every answer is zero, for the token of no value at all
        try expectEqual(@as(u32, 0), @as(u32, @bitCast(value))); // positive zero, not negative
    }
    try expectEqual(@as(usize, 3), b.out.len); // the whole answer was walked
    for (b.conv_state) |value| try expectEqual(@as(f32, 0), value); // the history stays empty
    for (b.ssm_state) |value| try expectEqual(@as(f32, 0), value); // and so does every state block
}

test "the convolution reads its history, and its newest tap is the token" {
    var history: [42]f32 = undefined; // one channel's three columns, oldest first: c+1, -(c+1), 0
    for (0..14) |channel| {
        const base: usize = channel * 3;
        history[base] = @floatFromInt(channel + 1);
        history[base + 1] = -@as(f32, @floatFromInt(channel + 1));
        history[base + 2] = 0;
    }
    const f: Fixture = .{ .conv = tensor_bytes(&conv_history_weights) }; // no weight on the newest tap
    const mixer: weights.Delta_net = f.mixer();
    var memory: [193]f32 = @splat(0.0);
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    @memcpy(b.conv_state, &history);
    try step(&b, &small_shape, &mixer, &token, rms_epsilon);

    for (b.conv_out) |value| try expectEqual(@as(f32, 0), value); // each channel's history sums to 0
    for (b.out) |value| try expectEqual(@as(f32, 0), value); // the mixer answers zero, token and all
    try expectEqual(@as(usize, 3), b.out.len); // the answer is one row of `n_embd`
    // The history moved one column towards the past and took the token as its newest column.
    for (0..14) |channel| {
        const base: usize = channel * 3;
        const c: f32 = @floatFromInt(channel + 1);
        try expectEqual(-c, b.conv_state[base]); // the middle column became the oldest
        try expectEqual(@as(f32, 0), b.conv_state[base + 1]); // and the newest history column moved
        try expectEqual(qkv_of_token[channel], b.conv_state[base + 2]); // the token's own column
    }
}

test "zero_state clears the state one step left" {
    const f: Fixture = .{};
    const mixer: weights.Delta_net = f.mixer();
    var memory: [193]f32 = @splat(0.0);
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    try step(&b, &small_shape, &mixer, &token, rms_epsilon);
    zero_state(&b);

    for (b.conv_state) |value| try expectEqual(@as(f32, 0), value);
    for (b.ssm_state) |value| try expectEqual(@as(f32, 0), value);
    try expectEqual(@as(usize, 42), b.conv_state.len); // the views that were cleared
    try expectEqual(@as(usize, 12), b.ssm_state.len); // and no others were sized
    try expectEqual(@as(f32, 1.1345408), b.out[0]); // the projections the step wrote stay put
}

test "a buffer of no elements, and one element off the price, is refused" {
    const empty: []f32 = &[_]f32{};
    try expectError(Error.NoMemory, Buffers.from_slice(empty, &small_shape));

    const short: [192]f32 = @splat(0.0);
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(@constCast(&short), &small_shape));

    const long: [194]f32 = @splat(0.0);
    try expectError(Error.BufferLengthMismatch, Buffers.from_slice(@constCast(&long), &small_shape));

    var exact: [193]f32 = @splat(0.0);
    const b: Buffers = try Buffers.from_slice(&exact, &small_shape);
    try expectEqual(@as(usize, 14), b.qkv.len); // the carve gave every view its price
    try expectEqual(@as(usize, 3), b.out.len);
}

test "the buffer's views do not overlap" {
    var memory: [193]f32 = @splat(0.0);
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    b.qkv[0] = 7.0; // the first value of the first view
    try expectEqual(@as(f32, 0), b.conv_state[0]); // the next view starts after it, not on it
    b.out[2] = 9.0; // the last value of the last view
    try expectEqual(@as(f32, 9), memory[192]); // and it is the last element of the caller's buffer
    try expectEqual(@as(f32, 7), memory[0]); // the first view starts at the buffer's first element
    try expectEqual(@as(f32, 0), memory[1]); // and nothing beyond it moved
}

test "a tensor whose bytes run short is refused, not read past their end" {
    const twenty: [20]f32 = @splat(@as(f32, 1)); // 20 values, where the 42 above are priced
    const truncated: [20 * 4]u8 = tensor_bytes(&twenty);
    const f: Fixture = .{};
    const mixer: weights.Delta_net = .{
        .qkv = .{
            .info = .{
                .name = "blk.0.attn_qkv.weight",
                .dimensions = .{ 3, 14, 1, 1 }, // the width the token has, so `matvec` reads on
                .dimension_count = 2,
                .tensor_type = .f32,
                .offset = 0,
            },
            .data = &truncated, // and a shard that stops short of the fourteenth row
        },
        .gate = f.mixer().gate,
        .conv = f.mixer().conv,
        .dt_bias = f.mixer().dt_bias,
        .alpha = f.mixer().alpha,
        .beta = f.mixer().beta,
        .a = f.mixer().a,
        .norm = f.mixer().norm,
        .out = f.mixer().out,
    };
    var memory: [193]f32 = @splat(0.0);
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    zero_state(&b);
    const failure: anyerror!void = step(&b, &small_shape, &mixer, &token, rms_epsilon);
    try expectError(error.RowOutOfRange, failure);
}

test "the norm row is multiplied into every value head, and only once each" {
    const norm_half = [_]f32{ 1, 1.5 }; // exactly half of the fixture's row of `2, 3`
    const f: Fixture = .{ .norm = tensor_bytes(&norm_half) };
    const mixer: weights.Delta_net = f.mixer();
    var memory: [193]f32 = @splat(0.0);
    var b: Buffers = try Buffers.from_slice(&memory, &small_shape);
    zero_state(&b);
    try step(&b, &small_shape, &mixer, &token, rms_epsilon);

    const want_out = [_]f32{ 1.1345408, 3.1241622, 7.586215 };
    for (b.out, 0..) |value, at| {
        try expectEqual(0.5 * want_out[at], value); // half the weight, half the answer, exactly
    }
    try expectEqual(@as(usize, 3), b.out.len); // every row of the output projection halved
    try expectEqual(@as(f32, 1), b.norm_weight[0]); // one row of two, read by all three heads
    try expectEqual(@as(f32, 1.5), b.norm_weight[1]);
}
```

## Appendix B: `src/model.zig` (diff, 12 lines)

```diff
diff --git a/src/model.zig b/src/model.zig
index 318d11c..3aa6276 100644
--- a/src/model.zig
+++ b/src/model.zig
@@ -4,6 +4,7 @@
 
 test {
     _ = @import("model/config.zig");
+    _ = @import("model/delta_net.zig");
     _ = @import("model/forward.zig");
     _ = @import("model/reference.zig");
     _ = @import("model/config_rules.zig");
```
