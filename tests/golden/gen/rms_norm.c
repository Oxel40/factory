/* Golden RMSNorm output: tests/golden/ops/rms_norm.bin, its one case, and its row of the README's
 * case table. The op is `ggml_rms_norm` times `ggml_mul`; the case table, the framing, the model
 * reads and the ggml run live in `ops_common.h`.
 *
 * Usage: rms_norm OUT_DIR SHARD... */

#include "ops_common.h"

/* RMSNorm: ggml's `ggml_rms_norm` (ggml.h, GGML_OP_RMS_NORM, computed by `row_norm` of
 * ggml/src/ggml-cpu/ops.cpp) with the model's epsilon, then `ggml_mul` (GGML_OP_MUL,
 * `ggml_compute_forward_mul` of ggml-cpu/ops.cpp) by the norm weight. Operand a is the weight and
 * operand b the vector to normalize, so the graph is what a transformer block does: the normalized
 * input vector scaled by the weight. The vector that is normalized is the one drawn around 1e3,
 * which is what makes ggml's f32 sum of squares the accumulation the golden measures. */
static struct ggml_tensor * graph_rms_norm(struct ggml_context * ctx, struct ggml_tensor * a,
                                           struct ggml_tensor * b, float eps) {
    struct ggml_tensor * normed = ggml_rms_norm(ctx, b, eps);
    return ggml_mul(ctx, normed, a);
}


static const struct case_spec cases[] = {
    { OP_RMS_NORM, "rms_norm", "blk.0.hc_attn_norm.weight",   GGML_TYPE_F32,    hidden_size,  1u, 0u, rms_norm_vector_stream },
};

/* The cases this program writes, in the order of the README's case table. Each row's
 * `vector_stream` is the stream its operand b - the vector RMSNorm normalizes - is drawn from;
 * its operand a is read from the model. */
#define rms_norm_case_count ((uint32_t) (sizeof(cases) / sizeof((cases)[0])))

int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    assert(rms_norm_case_count == 1u); // the one case this program's table holds
    int failed = run_first_framing(&model, cases, rms_norm_case_count, 1, NULL, graph_rms_norm) != 0;
    model_close(&model);
    return failed;
}
