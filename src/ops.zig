//! The module root a test module outside `src/ops/` imports: Zig resolves a relative `@import`
//! inside the directory of the importing module's root file, so a test rooted in `tests/golden/`
//! cannot name a file under `src/ops/`. Only names are re-exported: the product reaches an op by
//! path from the file that calls it. The test block at the end registers every file of the area.

const gguf_model = @import("gguf/model_files.zig"); // the tensor pair an op is handed
const tensor_type_module = @import("gguf/tensor_type.zig"); // row_bytes prices a row

pub const Tensor = gguf_model.Tensor;
pub const TensorType = tensor_type_module.TensorType;
pub const row_bytes = tensor_type_module.row_bytes;
pub const from_u32 = tensor_type_module.from_u32;

// The golden tests import this one module under both the names `ops` and `quant`: a file lives in
// one module, so a second module rooted at `src/quant.zig` could not join one.
const dequantize_module = @import("quant/dequantize.zig");
const iq_tables_module = @import("quant/iq_tables.zig");
const q8_0_module = @import("quant/q8_0.zig"); // quantize_q8_0, the input vector of a Q8_0 dot
const q8_k_module = @import("quant/q8_k.zig"); // quantize_q8_k, the input vector of a K-quant dot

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
const ple_score_module = @import("ops/ple_score.zig");
const exp_module = @import("ops/exp.zig");
const vec_dot_float_module = @import("ops/vec_dot_float.zig");
const vec_dot_q8_0_module = @import("ops/vec_dot_q8_0.zig");
const vec_dot_k_quants_module = @import("ops/vec_dot_k_quants.zig");
const vec_dot_iq_module = @import("ops/vec_dot_iq.zig");

pub const rms_norm = rms_norm_module.rms_norm;
pub const swiglu = swiglu_module.swiglu;

pub const matvec = matvec_module.matvec;
pub const matvec_input_row_bytes = matvec_module.input_row_bytes; // one quantized input row's price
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
pub const ple_score = ple_score_module.score; // the per-stream key-query score, scaled
pub const expf = exp_module.expf; // the reference expf, bit for bit
// The dot products of ggml's `vec_dot_type` input, per weight format.
pub const dot_f32 = vec_dot_float_module.dot_f32;
pub const dot_f16 = vec_dot_float_module.dot_f16;
pub const dot_bf16 = vec_dot_float_module.dot_bf16;
pub const dot_q8_0 = vec_dot_q8_0_module.dot_q8_0;
pub const dot_q2_0 = vec_dot_q8_0_module.dot_q2_0;
pub const dot_q4_k = vec_dot_k_quants_module.dot_q4_k;
pub const dot_q5_k = vec_dot_k_quants_module.dot_q5_k;
pub const dot_q6_k = vec_dot_k_quants_module.dot_q6_k;
pub const dot_iq4_nl_q8_0 = vec_dot_iq_module.dot_iq4_nl_q8_0;
pub const dot_iq4_xs_q8_K = vec_dot_iq_module.dot_iq4_xs_q8_K;
pub const dot_iq3_xxs_q8_K = vec_dot_iq_module.dot_iq3_xxs_q8_K;
pub const dot_iq3_s_q8_K = vec_dot_iq_module.dot_iq3_s_q8_K;
pub const dot_iq2_s_q8_K = vec_dot_iq_module.dot_iq2_s_q8_K;

pub const dequantize = dequantize_module.dequantize;
pub const quantize_q8_0 = q8_0_module.quantize_q8_0; // the row a Q8_0 dot multiplies
pub const quantize_q8_k = q8_k_module.quantize_q8_k; // the row a K-quant dot multiplies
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
    _ = @import("ops/ple_score.zig");
    _ = @import("ops/exp.zig");
    _ = @import("ops/vec_dot_float.zig");
    _ = @import("ops/vec_dot_q8_0.zig");
    _ = @import("ops/vec_dot_k_quants.zig");
    _ = @import("ops/vec_dot_iq.zig");
    _ = @import("ops/compare.zig");
}
