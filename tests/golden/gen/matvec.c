/* Golden matvec output: tests/golden/ops/matvec.bin, its thirteen cases, the thirteen rows of the
 * README's case table, the README's metadata block and its Matvec accuracy table. The op is
 * `ggml_mul_mat`; the exact dot products of each case's second output array are the one thing here that ggml did
 * not compute, and the difference between the two arrays is what sets M2's matvec tolerance. The
 * case table, the framing, the model reads and the ggml run live in `ops_common.h`.
 *
 * Usage: matvec [--accuracy] OUT_DIR SHARD...
 *
 * `--accuracy` prints the metadata block and the accuracy table instead of the case rows. That run
 * recomputes the same cases from the same streams and writes no .bin at all, which is how the
 * differences it reports and the bytes the case framing holds come from one binary without a
 * second write of the file the first run wrote. */

#include "ops_common.h"

/* The `graph_fn` the framing driver of `ops_common.h` calls: the node builder of the same name
 * that lives there (the router program calls it too), with the epsilon parameter of `graph_fn`
 * dropped, because `ggml_mul_mat` takes none. */
static struct ggml_tensor * graph_matvec_case(struct ggml_context * ctx, struct ggml_tensor * a,
                                              struct ggml_tensor * b, float epsilon) {
    (void) epsilon;
    return graph_matvec(ctx, a, b);
}

/* The thirteen cases of `matvec.bin`, one per format of the model's tensors, in the order of the
 * README's case table. Each reads the first `vector_elements * row_count` elements of the named
 * tensor, framed as `row_count` rows of `vector_elements`, and every row shares one
 * `vector_stream`, so the 13 formats are all dotted with the same input vector. */
static const struct case_spec cases[] = {
    { OP_MATVEC,   "matvec",   "blk.0.attn_gate.weight",      GGML_TYPE_Q4_K,   hidden_size, 16u,  1u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.0.attn_qkv.weight",       GGML_TYPE_Q6_K,   hidden_size, 16u,  2u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.17.ffn_gate_exps.weight", GGML_TYPE_IQ3_S,  hidden_size, 16u,  3u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.0.ffn_up_shexp.weight",   GGML_TYPE_IQ4_XS, hidden_size, 16u,  4u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.0.ffn_gate_inp.weight",   GGML_TYPE_BF16,   hidden_size, 16u,  5u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.0.ffn_down_shexp.weight", GGML_TYPE_IQ4_NL, hidden_size, 16u,  6u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.0.ffn_gate_exps.weight",  GGML_TYPE_IQ3_XXS, hidden_size, 16u, 7u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.1.ffn_gate_exps.weight",  GGML_TYPE_IQ2_S,  hidden_size, 16u,  8u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.1.ffn_down_exps.weight",  GGML_TYPE_Q2_0,   hidden_size, 16u,  9u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.4.ffn_up_shexp.weight",   GGML_TYPE_Q5_K,   hidden_size, 16u, 10u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.47.ffn_down_shexp.weight", GGML_TYPE_Q8_0,  hidden_size, 16u, 11u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.1.ple_conv1d.weight",     GGML_TYPE_F16,    hidden_size, 16u, 12u, matvec_vector_stream },
    { OP_MATVEC,   "matvec",   "blk.0.ssm_conv1d.weight",     GGML_TYPE_F32,    hidden_size, 16u, 13u, matvec_vector_stream },
};
/* Cases, and the formats the accuracy table reports a difference for: one row per format. */
#define matvec_case_count ((uint32_t) (sizeof(cases) / sizeof((cases)[0])))

int main(int argc, char ** argv) {
    int accuracy = 0;
    if (argc > 1 && strcmp(argv[1], "--accuracy") == 0) {
        accuracy = 1;
        --argc;
        ++argv;
    }
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    assert(matvec_case_count == matvec_format_count); // one accuracy row per case of the table
    double difference[matvec_case_count];
    int failed = run_first_framing(&model, cases, matvec_case_count, accuracy ? 0 : 1, difference,
                                   graph_matvec_case) != 0;
    if (!failed && accuracy) {
        print_model_metadata(&model);
        for (uint32_t slot = 0; slot < matvec_case_count; ++slot) {
            if (difference[slot] < 0.0) {
                continue;
            }
            const struct case_spec * spec = &cases[slot];
            const enum ggml_type vec_dot = ggml_get_type_traits_cpu(spec->type)->vec_dot_type;
            printf("| %s.bin | %s | `%" PRIu32 "` | `%" PRIu32 "` | %s | `%.6g` |\n", spec->stem,
                   ggml_type_name(spec->type), spec->row_count, spec->vector_elements,
                   ggml_type_name(vec_dot), difference[slot]);
        }
    }
    model_close(&model);
    return failed;
}
