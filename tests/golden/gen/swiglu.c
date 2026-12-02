/* Golden SwiGLU output: tests/golden/ops/swiglu.bin, its one case, and its row of the README's
 * case table. The op is `ggml_swiglu_split`, whose 640 output words all come from the `__m128`
 * `ggml_v_expf` of `ggml-cpu/vec.h` that the pinned flags of `run.sh` select. Its gate vector is
 * written here rather than read from the model, which is why its `tensor` is NULL. The case table,
 * the framing, the model reads and the ggml run live in `ops_common.h`.
 *
 * Usage: swiglu OUT_DIR SHARD... */

#include "ops_common.h"

/* SwiGLU: ggml's `ggml_swiglu_split` (ggml.h, GGML_OP_GLU with GGML_GLU_OP_SWIGLU, computed by
 * `ggml_compute_forward_glu` of ggml/src/ggml-cpu/ops.cpp) on two vectors of one length. Its
 * result is `silu(a) * b`, so operand a is the gate vector and operand b the up vector. The fourth
 * parameter is the one the `graph_fn` type of `ops_common.h` gives every op; this op takes no
 * epsilon. */
static struct ggml_tensor * graph_swiglu(struct ggml_context * ctx, struct ggml_tensor * a,
                                         struct ggml_tensor * b, float epsilon) {
    (void) epsilon;
    return ggml_swiglu_split(ctx, a, b);
}

static const struct case_spec cases[] = {
    { OP_SWIGLU,   "swiglu",   NULL,                          GGML_TYPE_F32,    expert_size,  1u, 6u, swiglu_vector_stream },
};

/* The cases this program writes, in the order of the README's case table. Each row's
 * `case_index` and `vector_stream` are the two streams its two operands are drawn from: this is
 * the one first-framing case that writes its operand a instead of reading one from the model. */
#define swiglu_case_count ((uint32_t) (sizeof(cases) / sizeof((cases)[0])))

int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    assert(swiglu_case_count == 1u); // the one case this program's table holds
    int failed = run_first_framing(&model, cases, swiglu_case_count, 1, NULL, graph_swiglu) != 0;
    model_close(&model);
    return failed;
}
