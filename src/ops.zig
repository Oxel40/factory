//! The module root at `src/` for a test module that lives outside this directory. Zig resolves a
//! module's relative `@import` inside the directory of that module's root file, so a test rooted
//! in `tests/golden/` cannot name `src/ops/rms_norm.zig` as a path; it imports this root instead.
//! Only names are re-exported here: `main.zig` names this root in its test block, and the product
//! reaches an op by path from the file that calls it; nothing re-declares a type or a table.
//! It is
//! also the area root of `src/ops/`: the block at the end names every file of the area, so a
//! file no other file imports still reaches the build and its tests run. The area sits above
//! `quant`
//! and below `model`, the order `fitness/analyzer/src/layers.zig` lists: an op knows the slices
//! its caller hands it and nothing of the model that calls it, so a value the model reads out of
//! the GGUF metadata arrives as an argument.

const gguf_model = @import("gguf/model_files.zig"); // the tensor pair an op is handed
// The size table prices the rows an op reads.
const tensor_type_module = @import("gguf/tensor_type.zig");

pub const Tensor = gguf_model.Tensor;
pub const TensorType = tensor_type_module.TensorType;
pub const row_bytes = tensor_type_module.row_bytes;
pub const from_u32 = tensor_type_module.from_u32;

// The dequantizer, its lookup tables and the `first_difference` helper, all read by
// `tests/golden/dequantize_test.zig`. `build.zig` hands this one module to every golden test
// module, under the two names `ops` and `quant` the golden test files import, because this module
// already reaches files of the area below and Zig keeps one file in one module: no second module
// rooted at `src/quant.zig` can join a golden test module alongside it.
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
// The hyper-connection stages, reached one after the other around the projections of a block.
pub const grouped_norm = hyper_module.grouped_norm; // one RMSNorm per stream
pub const low_rank_activation = hyper_module.low_rank_activation; // silu of lo over hc
pub const gate_and_mean = hyper_module.gate_and_mean; // gated mean of the streams
pub const combine = hyper_module.combine; // a block's output back into every stream
pub const ple_token_rows = ple_rows_module.token_rows; // one token's n-gram rows
pub const PleParameters = ple_rows_module.Parameters; // the counts and arrays it hashes with
// The glue of the layer: the norms and gates that sit between the ops above.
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
