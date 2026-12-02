/* Golden mRoPE output: tests/golden/ops/mrope.bin, the first case kind of the second framing, and
 * the README section that records the rope metadata read from the model and the two positions it
 * drew. The op is `ggml_rope_multi`, run by `ggml_graph_compute`; the model reads, the ggml run and
 * the pinned flags live in `ops_common.h` and `run.sh`.
 *
 * Usage: mrope OUT_DIR SHARD... */

#include "ops_common.h"


/* The mRoPE case, in the second op framing: the operands are the query and the key tensors of one
 * attention layer, and the parameters are the nine the rope call of this model is given. Each
 * value is read from the model's own metadata or from the llama.cpp default named in its line, and
 * every line of that provenance is printed for the README. */
#define rope_mrope_op_id            0u  /* the only case kind of the second framing */
#define rope_head_elements        256u  /* qwen4exp.attention.key_length */
#define rope_query_heads           24u  /* qwen4exp.attention.head_count */
#define rope_key_heads              2u  /* qwen4exp.attention.head_count_kv */
#define rope_token_count            4u  /* the tokens of one ubatch */
#define rope_scale_count GGML_MROPE_SECTIONS /* four positions per token, ggml.h:256 */
#define rope_rot_dimensions        64u  /* qwen4exp.rope.dimension_count */
#define rope_original_context  262144u  /* qwen4exp.context_length, llama-context.cpp:136-138 */
#define rope_position_count (rope_token_count * rope_scale_count) /* 16 int32, ggml.c:4289 */
#define rope_stream_base   (2u * first_framing_case_count) /* the rng streams after the first framing's case table */

/* The token positions of the case. llama.cpp's own graph builder repeats one position in the first
 * three mRoPE dimensions and writes 0 in the fourth for a text-only batch.
 * src/llama-graph.cpp:131-141 */
static const int32_t rope_positions[rope_position_count] = {
    0, 1, 4096, 131071,   /* the first mRoPE dimension, one value per token */
    0, 1, 4096, 131071,   /* the second */
    0, 1, 4096, 131071,   /* the third */
    0, 0, 0, 0,           /* the fourth, which a text batch leaves at zero */
};

/* The parameters of ggml_rope_multi, in the order of that call (ggml/src/ggml.c:4336). The
 * comments give the file:line of the value this generator uses. */
struct rope_parameters {
    uint32_t n_rot;          /* qwen4exp.rope.dimension_count; src/llama-model.cpp:1380 */
    int32_t  sections[rope_scale_count]; /* qwen4exp.rope.dimension_sections; qwen4exp.cpp:31 */
    int      mode;           /* src/llama-model.cpp:3070, ggml/include/ggml.h:254 */
    float    freq_base;      /* qwen4exp.rope.freq_base; src/llama-model.cpp:1347 */
    uint32_t n_ctx_orig;     /* qwen4exp.context_length; src/llama-context.cpp:136-138 */
    float    freq_scale;     /* src/llama-model.cpp:1361 */
    float    ext_factor;     /* src/llama-context.cpp:173 */
    float    attn_factor;    /* src/llama-hparams.h:160 */
    float    beta_fast;      /* src/llama-hparams.h:161 */
    float    beta_slow;      /* src/llama-hparams.h:162 */
    /* The three shape values of the model that size the two operands. */
    uint32_t head_elements;  /* qwen4exp.attention.key_length */
    uint32_t query_heads;    /* qwen4exp.attention.head_count */
    uint32_t key_heads;      /* qwen4exp.attention.head_count_kv */
};


/* The rope parameters of the model, read from the metadata of the shard named by `architecture`,
 * plus the five the GGUF file does not carry. Returns 1 when a key is absent or a value is not the
 * one every array of this file is sized for, which is a model this generator must not write a rope
 * case for. */
static int read_rope_parameters(const struct gguf_context * ctx, const char * architecture,
                                struct rope_parameters * rope) {
    char key[128];
    snprintf(key, sizeof key, "%s.rope.dimension_count", architecture);
    if (!meta_u32(ctx, key, &rope->n_rot)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.rope.dimension_sections", architecture);
    if (!meta_i32_array(ctx, key, rope->sections, rope_scale_count)) {
        fprintf(stderr, "the metadata of the shard has no four-int32 array `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.rope.freq_base", architecture);
    if (!meta_f32(ctx, key, &rope->freq_base)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.context_length", architecture);
    if (!meta_u32(ctx, key, &rope->n_ctx_orig)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.attention.head_count", architecture);
    if (!meta_u32(ctx, key, &rope->query_heads)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.attention.head_count_kv", architecture);
    if (!meta_u32(ctx, key, &rope->key_heads)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.attention.key_length", architecture);
    if (!meta_u32(ctx, key, &rope->head_elements)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    /* The metadata sizes every array of this file: a model of another width would write a case
     * whose header declares a shape the buffers here cannot hold. */
    assert(rope->n_rot == rope_rot_dimensions);
    assert(rope->head_elements == rope_head_elements);
    assert(rope->query_heads == rope_query_heads);
    assert(rope->key_heads == rope_key_heads);
    assert(rope->n_ctx_orig == rope_original_context);
    int32_t section_sum = 0;
    for (uint32_t index = 0; index < rope_scale_count; ++index) {
        section_sum += rope->sections[index];
    }
    /* The four sections add up to half the rotation: `ggml_mrope_cache_init` sums them into
     * `sect_dims` (`ggml-cpu/ops.cpp:6000`) and cycles a dimension pair's sector through that sum
     * (`:6008`), so 11 + 11 + 10 + 0 = 32 gives each of the 32 pairs the rotation of a 64-dimension
     * head exactly one sector. A shard whose sections do not add up that way would make these
     * bytes mean something else, so it is refused here before a byte is written. */
    assert((uint32_t) section_sum * 2u == rope_rot_dimensions);
    /* The five values no GGUF key carries, and the ones llama.cpp ends up passing for this
     * architecture: the four YaRN knobs of `llama_hparams`, and the rope type that
     * `llama_model_rope_type` answers for `LLM_ARCH_QWEN4EXP`. */
    rope->mode = GGML_ROPE_TYPE_IMROPE; // ggml/include/ggml.h:254, src/llama-model.cpp:3070
    rope->freq_scale = 1.0f;            // src/llama-model.cpp:1361, this file has no rope.scale
    rope->ext_factor = 0.0f;            // src/llama-context.cpp:173, the scaling type is not YaRN
    rope->attn_factor = 1.0f;           // src/llama-hparams.h:160
    rope->beta_fast = 32.0f;            // src/llama-hparams.h:161
    rope->beta_slow = 1.0f;             // src/llama-hparams.h:162
    return 0;
}

/* The README lines that record where each rope parameter came from. The whole README of
 * `tests/golden/ops/` is this generator's stdout, so the citations are output of this run. */
static void print_mrope_readme(const struct rope_parameters * rope, const char * architecture) {
    printf("\n## mRoPE (the second op framing)\n\n"
           "The rope case of `mrope.bin` is the query and the key of one attention layer of `%s`, "
           "the two\n`ggml_rope_multi` calls of the model's own graph builder. The nine parameters "
           "of that call, in\nits order, as this run read them:\n\n", architecture);
    printf("n_rot: `%" PRIu32 "`, `%s.rope.dimension_count` (src/llama-model.cpp:1380, passed at "
           "src/models/qwen4exp.cpp:824)\n", rope->n_rot, architecture);
    printf("sections: `%" PRId32 ", %" PRId32 ", %" PRId32 ", %" PRId32 "`, "
           "`%s.rope.dimension_sections` (src/models/qwen4exp.cpp:31)\n", rope->sections[0],
           rope->sections[1], rope->sections[2], rope->sections[3], architecture);
    printf("mode: `%d`, `GGML_ROPE_TYPE_IMROPE` (ggml/include/ggml.h:254), the rope type of this "
           "architecture at src/llama-model.cpp:3070\n", rope->mode);
    printf("freq_base: `%.9g`, `%s.rope.freq_base` (src/llama-model.cpp:1347)\n",
           (double) rope->freq_base, architecture);
    printf("n_ctx_orig: `%" PRIu32 "`, `%s.context_length` (src/llama-context.cpp:136-138)\n",
           rope->n_ctx_orig, architecture);
    printf("freq_scale: `%.9g` (src/llama-model.cpp:1361, src/llama-context.cpp:134)\n",
           (double) rope->freq_scale);
    printf("ext_factor: `%.9g` (src/llama-context.cpp:173)\n", (double) rope->ext_factor);
    printf("attn_factor: `%.9g` (src/llama-hparams.h:160)\n", (double) rope->attn_factor);
    printf("beta_fast: `%.9g`, beta_slow: `%.9g` (src/llama-hparams.h:161-162)\n",
           (double) rope->beta_fast, (double) rope->beta_slow);
    printf("\nThe three widths the two cases are built from, read the same way: "
           "`%s.attention.head_count` `%" PRIu32 "` query heads (src/llama-model.cpp:1328), "
           "`%s.attention.head_count_kv` `%" PRIu32 "` key heads (src/llama-model.cpp:1336), "
           "`%s.attention.key_length` `%" PRIu32 "` elements per head, the width the rope node is "
           "built over (src/llama-model.cpp:1372).\n",
           architecture, rope->query_heads, architecture, rope->key_heads, architecture,
           rope->head_elements);
    printf("\n| file | op | heads | tokens | elements per head | positions | operand type | "
           "ggml call |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
}

/* The ggml tensor of one rope operand: `elements` f32 per head of `heads` heads of `tokens` tokens,
 * so that `4 * ne[2]` is the position count the second operand holds, which is the shape ggml's
 * rope node asserts (ggml/src/ggml.c:4289). The element order in memory is the order the rope
 * kernel walks it: head element fastest, then head, then token (ggml-cpu/ops.cpp:6177-6179). */
static struct ggml_tensor * tensor_of_floats_3d(struct ggml_context * ctx, uint32_t elements,
                                                uint32_t heads, uint32_t tokens) {
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) elements,
                                                (int64_t) heads, (int64_t) tokens);
    assert((uint64_t) ggml_nelements(a) == (uint64_t) elements * heads * tokens);
    assert((uint64_t) a->ne[2] * rope_scale_count == rope_position_count);
    return a;
}

/* The second operand: the positions, `rope_position_count` `int32_t` in ggml's own order, four
 * blocks of `rope_token_count` values, one block per mRoPE dimension. The token index is the one
 * that varies fastest, and the dimension index strides by the token count: that is how the kernel
 * reads them (`p_t = pos[i2]`, `p_h = pos[i2 + ne2]`, `ggml-cpu/ops.cpp:6190-6193`) and how
 * llama.cpp's graph builder fills them for a text batch (`pos_data[n_tokens + i]`,
 * src/llama-graph.cpp:135-138). */
static struct ggml_tensor * tensor_of_positions(struct ggml_context * ctx) {
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) rope_position_count);
    assert((uint64_t) ggml_nelements(b) == rope_position_count);
    return b;
}

/* The rope node, with the parameters in the order of `ggml_rope_multi` (ggml/src/ggml.c:4336) as
 * src/models/qwen4exp.cpp:822-825 calls it: no frequency factors, so the third operand is NULL. */
static struct ggml_tensor * graph_mrope(struct ggml_context * ctx, struct ggml_tensor * a,
                                        struct ggml_tensor * positions,
                                        const struct rope_parameters * rope) {
    int sections[GGML_MROPE_SECTIONS]; /* the call takes `int`, the metadata holds `int32_t` */
    for (int index = 0; index < GGML_MROPE_SECTIONS; ++index) {
        sections[index] = rope->sections[index];
    }
    return ggml_rope_multi(ctx, a, positions, NULL, (int) rope->n_rot, sections, rope->mode,
                           (int) rope->n_ctx_orig, rope->freq_base, rope->freq_scale,
                           rope->ext_factor, rope->attn_factor, rope->beta_fast,
                           rope->beta_slow);
}

static float rope_in[rope_head_elements * rope_query_heads * rope_token_count];
static float rope_out[rope_head_elements * rope_query_heads * rope_token_count];

/* One rope case: the operand drawn from `stream`, ggml's output, and the three sections of the case
 * written to `out`. Returns 1 when the run or the write failed. */
static int write_mrope_case(FILE * out, const struct rope_parameters * rope, uint32_t heads,
                            uint32_t stream, uint8_t * work, size_t work_capacity) {
    const uint32_t elements = rope_head_elements * heads * rope_token_count;
    rng_seed_stream(rng_seed + stream);
    rng_fill(rope_in, elements, scale_unit);

    static uint8_t rope_context_buffer[context_bytes];
    const struct ggml_init_params params = {
        .mem_buffer = rope_context_buffer,
        .mem_size = sizeof rope_context_buffer,
        .no_alloc = false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init failed for the rope case\n");
        return 1;
    }
    struct ggml_tensor * a = tensor_of_floats_3d(ctx, rope_head_elements, heads, rope_token_count);
    struct ggml_tensor * positions = tensor_of_positions(ctx);
    memcpy(a->data, rope_in, (size_t) elements * sizeof(float));
    memcpy(positions->data, rope_positions, sizeof rope_positions);
    struct ggml_tensor * result = graph_mrope(ctx, a, positions, rope);
    float * values = NULL;
    if (result == NULL || compute_graph(ctx, result, work, work_capacity, &values)) {
        ggml_free(ctx);
        return 1;
    }
    assert((uint64_t) ggml_nelements(result) == elements); // the op writes its operand's shape
    memcpy(rope_out, values, (size_t) elements * sizeof(float));
    ggml_free(ctx);

    for (uint32_t index = 0; index < elements; ++index) {
        if (!isfinite(rope_out[index])) {
            fprintf(stderr, "the rope case of %u heads wrote a non-finite output value\n", heads);
            return 1;
        }
    }
    if (write_u32(out, rope_mrope_op_id) || write_u32(out, elements) ||
        write_u32(out, rope_position_count) || write_u32(out, elements) ||
        fwrite(rope_in, sizeof(float), elements, out) != elements ||
        fwrite(rope_positions, sizeof(int32_t), rope_position_count, out) != rope_position_count ||
        fwrite(rope_out, sizeof(float), elements, out) != elements) {
        fprintf(stderr, "writing the rope case of %u heads failed\n", heads);
        return 1;
    }
    printf("| mrope.bin | mRoPE | `%" PRIu32 "` | `%" PRIu32 "` | `%" PRIu32 "` | `%" PRIu32 "` | "
           "`f32` | `ggml_rope_multi (ggml/src/ggml.c:4336), src/models/qwen4exp.cpp:822-825` |\n",
           heads, rope_token_count, rope_head_elements, rope_position_count);
    return 0;
}

/* The rope file: the two cases of one attention layer, the query and the key, both drawn here and
 * both run through ggml. Its parameters come from the shard that carries them, so a model without
 * rope metadata writes no rope file. */
static int write_mrope_file(const char * out_dir, struct gguf_context * const * contexts,
                            uint32_t shard_count, const char * architecture, uint8_t * work,
                            size_t work_capacity) {
    struct rope_parameters rope;
    int found = 0;
    for (uint32_t index = 0; index < shard_count && !found; ++index) {
        found = read_rope_parameters(contexts[index], architecture, &rope) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the rope metadata of the architecture `%s`\n",
                architecture);
        return 1;
    }
    char file_name[512];
    if (snprintf(file_name, sizeof file_name, "%s/mrope.bin", out_dir) >= (int) sizeof file_name) {
        fprintf(stderr, "output path for mrope.bin is too long\n");
        return 1;
    }
    FILE * out = fopen(file_name, "wb");
    if (out == NULL) {
        fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
        return 1;
    }
    print_mrope_readme(&rope, architecture);
    int failed = write_mrope_case(out, &rope, rope_query_heads, rope_stream_base, work,
                                  work_capacity);
    if (!failed) {
        failed = write_mrope_case(out, &rope, rope_key_heads, rope_stream_base + 1u, work,
                                  work_capacity);
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
        failed = 1;
    }
    return failed;
}


int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    int failed = write_mrope_file(model.out_dir, model.gguf, model.shard_count, model.architecture,
                                  work_buffer, sizeof work_buffer) != 0;
    model_close(&model);
    return failed;
}
