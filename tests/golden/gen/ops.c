/* Golden op outputs for the first CPU reference ops of milestone M2: RMSNorm, matvec, SwiGLU.
 *
 * Every f32 value this file writes comes out of ggml. Each case is built as a small ggml graph
 * and computed on one thread by `ggml_graph_plan` and `ggml_graph_compute` (ggml-cpu.h), which
 * run ggml's own CPU implementations of the ops (ggml/src/ggml-cpu/ops.cpp). The graph is built
 * with the op builders of ggml.h and run by `ggml_build_forward_expand` (ggml.h), so the arithmetic
 * is ggml's, compiled with the same flags as the dequantizers of `dequant.c`.
 *
 * The one value not made by ggml is a matvec case's second output array: each row is dequantized
 * with `ggml_get_type_traits(type)->to_float` (ggml-quants.c) and then dotted with the input
 * vector in `double`. That `double` accumulation is the only arithmetic in this file behind a
 * value it writes; everything else it computes is offsets and byte counts, and those come from
 * ggml too (`ggml_row_size`, `ggml_blck_size`, `ggml_nelements`). The pair is what sets M2's
 * matvec tolerance: ggml's own matvec quantizes the input vector to the format's `vec_dot_type`
 * first, so it is not the exact dot product, and the README prints the largest relative
 * difference between the two arrays for every format.
 *
 * Usage: ops OUT_DIR SHARD...
 *
 * One output file per op, `<op>.bin`, holding its cases back to back, little-endian, no padding:
 *
 *   u32 type_id          the ggml/GGUF type id of operand a (0, F32, for RMSNorm and SwiGLU)
 *   u32 vector_elements  elements of operand b, and of one row of operand a
 *   u32 row_count        rows of operand a (1 for RMSNorm and SwiGLU, 16 for a matvec case)
 *   u32 output_values    f32 values in the output section
 *   operand a             `ggml_row_size(type_id, vector_elements * row_count)` bytes: for a
 *                         matvec case the model's own block bytes of `row_count` rows starting at
 *                         element 0 of the named tensor; for RMSNorm the norm weight, for SwiGLU
 *                         the gate vector, both f32
 *   operand b             `vector_elements` f32: the vector RMSNorm normalizes, the input vector
 *                         of a matvec case, and the up vector of the SwiGLU case, all f32
 *   output               `output_values` f32: ggml's result, and for a matvec case a second
 *                         array of `row_count` exact dot products after ggml's `row_count`
 *
 * A README table (cases, the epsilon the RMSNorm case used, and per matvec format the
 * `vec_dot_type` and the largest relative difference) goes to stdout.
 */

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

/* The headers are written with fwrite of host integers and the values with fwrite of the float
 * arrays, so the host has to be little-endian for the output files to be little-endian. */
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "this generator writes little-endian files and this host is not little-endian"
#endif

#define hidden_size        2560u /* embedding_length of the model: RMSNorm and matvec rows */
#define expert_size         640u /* expert_feed_forward_length: the SwiGLU vectors */
#define matvec_rows          16u /* rows of one tensor per matvec case */
#define matvec_format_count   5u /* the formats of the matvec cases */
#define shard_count_max       4u /* shards one run may read */
#define context_bytes   (4u << 20) /* bytes of the ggml context: tensors, data and the graph */
#define work_bytes      (1u << 20) /* bytes of the graph compute work buffer */

/* The seed of the input generator, printed into the README so a run is reproducible from it. */
#define rng_seed 0x4C6165644F664C65ull

/* The metadata key the epsilon of the model's RMSNorm comes from, the same key as
 * `qwen4exp.attention.layer_norm_rms_epsilon` of `src/model/config.zig`. */
static const char * epsilon_key = "qwen4exp.attention.layer_norm_rms_epsilon";

/* The keys that say how wide the model is. `general.architecture` names the prefix of the two
 * length keys and `general.name` names the model, and the README records all four: a golden file
 * whose vector widths do not match the model that made it is a file the ops of M2 would be
 * measured against the wrong shape. */
static const char * architecture_key = "general.architecture";
static const char * model_name_key = "general.name";

/* The scale each operand is drawn at, stated in the README next to the vectors it names. */
#define scale_large  1e3 /* the RMSNorm pair and the SwiGLU pair: values around a thousand */
#define scale_unit   1.0 /* the matvec input vector */

enum op {
    OP_RMS_NORM = 1,
    OP_MATVEC   = 2,
    OP_SWIGLU   = 3,
};

/* One case: the op it runs, the file its bytes go into, the model tensor operand a comes from
 * (NULL when this case writes operand a itself), and the two shapes the header stores. The type
 * here is checked against the type the shard reports for that tensor, so a model that renames or
 * requantizes a tensor fails the run instead of writing a case whose operand a is some other
 * format's bytes. */
struct case_spec {
    enum op          op;
    const char *     stem;
    const char *     tensor;    /* NULL when operand a is written here, not read from the model */
    enum ggml_type   type;
    uint32_t         vector_elements;
    uint32_t         row_count;
};

static const struct case_spec cases[] = {
    { OP_RMS_NORM, "rms_norm", "blk.0.hc_attn_norm.weight",   GGML_TYPE_F32,    hidden_size,  1u  },
    { OP_MATVEC,   "matvec",   "blk.0.attn_gate.weight",      GGML_TYPE_Q4_K,   hidden_size,  16u },
    { OP_MATVEC,   "matvec",   "blk.0.attn_qkv.weight",       GGML_TYPE_Q6_K,   hidden_size,  16u },
    { OP_MATVEC,   "matvec",   "blk.17.ffn_gate_exps.weight", GGML_TYPE_IQ3_S,  hidden_size,  16u },
    { OP_MATVEC,   "matvec",   "blk.0.ffn_up_shexp.weight",   GGML_TYPE_IQ4_XS, hidden_size,  16u },
    { OP_MATVEC,   "matvec",   "blk.0.ffn_gate_inp.weight",   GGML_TYPE_BF16,   hidden_size,  16u },
    { OP_SWIGLU,   "swiglu",   NULL,                          GGML_TYPE_F32,    expert_size,  1u  },
};
#define case_count ((uint32_t) (sizeof(cases) / sizeof((cases)[0])))

/* The largest operand a of any case: 16 rows of 2560 BF16 elements is 81 920 bytes, and a whole
 * BF16 tensor row of 2560 elements dequantizes to 10 240 bytes. The bounds are here so the reads
 * and the dequantization below have somewhere to go before they are asked for. */
#define operand_a_bytes_max (128u << 10)  /* bytes */
#define operand_elements_max (hidden_size * matvec_rows) /* elements of operand a of one case */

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
#define rope_stream_base   (2u * case_count) /* the rng streams after the case table's 0..13 */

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

/* splitmix64: the generator every input of this file comes from. It is written here rather than
 * read from the model so the cases are fixed without carrying a model's activations around, and
 * it is integer arithmetic only, so the f32 values it makes do not depend on the host's FPU. */
static uint64_t rng_state;

static void rng_seed_stream(uint64_t seed) {
    rng_state = seed;
}

static uint64_t rng_u64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* A value in [0, 1): the top 53 bits of a splitmix64 draw, scaled by 2^-53. The scaling is a
 * power of two, so the double is exact and the f32 below is the same value rounded once. */
static double rng_unit(void) {
    return (double) (rng_u64() >> 11) * 0x1p-53;
}

/* `elements` values uniform in (-scale, scale), in draw order. Every case's operands are drawn
 * from a stream of its own, seeded from the seed in the README, so a case's bytes do not depend
 * on the order the other cases were run in. */
static void rng_fill(float * elements, uint32_t count, double scale) {
    assert(scale > 0.0);
    double largest = 0.0;
    for (uint32_t index = 0; index < count; ++index) {
        const float value = (float) ((rng_unit() * 2.0 - 1.0) * scale);
        elements[index] = value;
        const double magnitude = value < 0.0f ? -(double) value : (double) value;
        if (magnitude > largest) {
            largest = magnitude;
        }
    }
    /* The largest magnitude drawn is a claim about the input the op is measured on: a case whose
     * draw happens to be small measures nothing, and the README says the vectors hold values of
     * this size. Two thirds of the draws of a uniform (-scale, scale) vector are above half the
     * scale, so 640 or 2560 draws always clears a tenth of it. */
    assert(largest > 0.1 * scale);
}

/* A tensor found in one of the shards, by shard and tensor-info index within that shard. */
struct tensor_ref {
    uint32_t shard_index;
    int64_t  tensor_id;
    int      found;
};

/* The shard and tensor-info index of `name`, refusing a tensor whose type is not the one the case
 * table expects. Refusing here is what keeps a renamed or requantized tensor from turning a case
 * into bytes of a format its header does not name. */
static int find_tensor(const struct gguf_context * ctx, const char * name, enum ggml_type type,
                       struct tensor_ref * ref) {
    const int64_t tensor_count = gguf_get_n_tensors(ctx);
    assert(tensor_count >= 0);
    for (int64_t tensor_id = 0; tensor_id < tensor_count; ++tensor_id) {
        if (strcmp(gguf_get_tensor_name(ctx, tensor_id), name) != 0) {
            continue;
        }
        const enum ggml_type found = gguf_get_tensor_type(ctx, tensor_id);
        if (found != type) {
            fprintf(stderr, "tensor '%s' is %s, the case table expects %s\n", name,
                    ggml_type_name(found), ggml_type_name(type));
            return 1;
        }
        const int64_t * ne = gguf_get_tensor_ne(ctx, tensor_id);
        for (uint32_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
            if (ne[dim] < 1) {
                fprintf(stderr, "tensor '%s' has dimension %d of %" PRId64 "\n", name, (int) dim,
                        ne[dim]);
                return 1;
            }
        }
        ref->shard_index = 0; /* the caller sets it: it knows which shard it is passing */
        ref->tensor_id = tensor_id;
        ref->found = 1;
        return 0;
    }
    return 0;
}

/* One `u32` metadata value of `key`, as this shard's metadata stores it. Returns 0 when the key is
 * absent or is not an integer the width fits. */
static int meta_u32(const struct gguf_context * ctx, const char * key, uint32_t * out) {
    const int64_t key_id = gguf_find_key(ctx, key);
    if (key_id < 0) {
        return 0;
    }
    switch (gguf_get_kv_type(ctx, key_id)) {
    case GGUF_TYPE_UINT32:
        *out = gguf_get_val_u32(ctx, key_id);
        return 1;
    case GGUF_TYPE_INT32:
        *out = (uint32_t) gguf_get_val_i32(ctx, key_id);
        return 1;
    default:
        return 0;
    }
}

/* The model's two vector widths, from the keys the architecture it names prefixes: the widths the
 * case headers declare, and the sizes every array of this file is built from. Returns 0 when the
 * shard carries no architecture name, no length under that prefix, or a length that is not the one
 * this generator writes, which is a shard this generator must not write goldens for. */
static int read_widths(const struct gguf_context * ctx, char * architecture,
                       size_t architecture_size, uint32_t * embedding, uint32_t * expert) {
    const int64_t arch_id = gguf_find_key(ctx, architecture_key);
    if (arch_id < 0 || gguf_get_kv_type(ctx, arch_id) != GGUF_TYPE_STRING) {
        return 0;
    }
    const char * arch = gguf_get_val_str(ctx, arch_id);
    char embedding_key[128];
    char expert_key[128];
    snprintf(embedding_key, sizeof embedding_key, "%s.embedding_length", arch);
    snprintf(expert_key, sizeof expert_key, "%s.expert_feed_forward_length", arch);
    if (!meta_u32(ctx, embedding_key, embedding) || !meta_u32(ctx, expert_key, expert)) {
        return 0;
    }
    if (*embedding != hidden_size || *expert != expert_size) {
        fprintf(stderr, "%s is %u and %s is %u, but this generator writes %u and %u\n",
                embedding_key, *embedding, expert_key, *expert, hidden_size, expert_size);
        return 0;
    }
    snprintf(architecture, architecture_size, "%s", arch);
    return 1;
}

static int write_u32(FILE * file, uint32_t value) {
    return fwrite(&value, sizeof value, 1, file) == 1 ? 0 : 1;
}

/* The ggml tensor of operand a: `type` and `vector_elements * row_count` elements, whose bytes
 * the caller copies in afterwards. The element count is a whole number of blocks of every format
 * in the case table, which the assertion below checks: ggml's own CPU matvec kernels need it. */
static struct ggml_tensor * tensor_of_blocks(struct ggml_context * ctx, enum ggml_type type,
                                             uint32_t vector_elements, uint32_t row_count) {
    const uint64_t elements = (uint64_t) vector_elements * row_count;
    const uint64_t blocks_of_type = ggml_blck_size(type);
    assert(blocks_of_type >= 1); // every ggml type has a block, even the unquantized ones
    assert(elements % blocks_of_type == 0);
    assert(ggml_row_size(type, (int64_t) elements) <= operand_a_bytes_max);
    if (row_count == 1u) {
        return ggml_new_tensor_1d(ctx, type, (int64_t) elements);
    }
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, type, (int64_t) vector_elements,
                                                (int64_t) row_count);
    assert((uint64_t) ggml_nelements(a) == elements);
    return a;
}

/* The ggml tensor of operand b: `elements` f32, whose values the caller copies in afterwards. */
static struct ggml_tensor * tensor_of_floats(struct ggml_context * ctx, uint32_t elements) {
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) elements);
    assert((uint64_t) ggml_nelements(b) == elements);
    return b;
}

/* One ggml graph, computed on one thread: `graph` is filled with the nodes the op needs and
 * `result` is the tensor whose data holds the op's output. The work buffer is the caller's. */
static int compute_graph(struct ggml_context * ctx, struct ggml_tensor * result, uint8_t * work,
                         size_t work_capacity, float ** values_out) {
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const struct ggml_cplan plan_size = ggml_graph_plan(graph, 1, NULL); // one thread, no pool
    if (plan_size.work_size > work_capacity) {
        fprintf(stderr, "graph needs %zu work bytes, the buffer holds %zu\n", plan_size.work_size,
                work_capacity);
        return 1;
    }
    struct ggml_cplan plan = plan_size;
    plan.work_data = work;
    const enum ggml_status status = ggml_graph_compute(graph, &plan);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ggml_graph_compute answered %d\n", (int) status);
        return 1;
    }
    assert(ggml_is_contiguous(result) && result->type == GGML_TYPE_F32);
    *values_out = (float *) result->data;
    return 0;
}

/* A `f32` metadata value of `key`. Returns 0 when the key is absent or holds no float: the rope
 * base of this model is stored as a float32, and a shard that stores it another way is refused. */
static int meta_f32(const struct gguf_context * ctx, const char * key, float * out) {
    const int64_t key_id = gguf_find_key(ctx, key);
    if (key_id < 0) {
        return 0;
    }
    switch (gguf_get_kv_type(ctx, key_id)) {
        case GGUF_TYPE_FLOAT32:
            *out = gguf_get_val_f32(ctx, key_id);
            return 1;
        case GGUF_TYPE_FLOAT64:
            *out = (float) gguf_get_val_f64(ctx, key_id);
            return 1;
        default:
            return 0;
    }
}

/* The `count` `int32_t` values held by the array metadata of `key`. Returns 0 when the key is
 * absent, is not an array, or is an array of another element type or length: the four rope
 * sections of this model are exactly a four-element int32 array, and no other shape fits the
 * `sections` array that `ggml_rope_multi` is given (ggml/src/ggml.c:4342). */
static int meta_i32_array(const struct gguf_context * ctx, const char * key, int32_t * out,
                          uint32_t count) {
    const int64_t key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, key_id) != GGUF_TYPE_INT32 ||
        gguf_get_arr_n(ctx, key_id) != count) {
        return 0;
    }
    const int32_t * values = (const int32_t *) gguf_get_arr_data(ctx, key_id);
    for (uint32_t index = 0; index < count; ++index) {
        out[index] = values[index];
    }
    return 1;
}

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

static const char * op_name(enum op op) {
    if (op == OP_RMS_NORM) {
        return "rms_norm";
    }
    if (op == OP_MATVEC) {
        return "matvec";
    }
    return "swiglu";
}

/* The ggml function that made each case's output, named in the README next to the case. */
static const char * ggml_call(enum op op) {
    if (op == OP_RMS_NORM) {
        return "ggml_rms_norm, ggml_mul";
    }
    if (op == OP_MATVEC) {
        return "ggml_mul_mat";
    }
    return "ggml_swiglu_split";
}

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

/* Matvec: ggml's `ggml_mul_mat` (ggml.h, GGML_OP_MUL_MAT, computed by
 * `ggml_compute_forward_mul_mat` of ggml/src/ggml-cpu/ggml-cpu.c, which reaches the format's
 * `ggml_vec_dot_*` through `ggml_get_type_traits_cpu(type)->vec_dot`). Operand a is the weight of
 * `row_count` rows and operand b the f32 input vector. */
static struct ggml_tensor * graph_matvec(struct ggml_context * ctx, struct ggml_tensor * a,
                                         struct ggml_tensor * b) {
    return ggml_mul_mat(ctx, a, b);
}

/* SwiGLU: ggml's `ggml_swiglu_split` (ggml.h, GGML_OP_GLU with GGML_GLU_OP_SWIGLU, computed by
 * `ggml_compute_forward_glu` of ggml/src/ggml-cpu/ops.cpp) on two vectors of one length. Its
 * result is `silu(a) * b`, so operand a is the gate vector and operand b the up vector. */
static struct ggml_tensor * graph_swiglu(struct ggml_context * ctx, struct ggml_tensor * a,
                                         struct ggml_tensor * b) {
    return ggml_swiglu_split(ctx, a, b);
}

/* The second matvec output: each row dequantized with ggml's own `to_float` and dotted with the
 * input in `double`. This is the only arithmetic in this file behind a value it writes; see the
 * note at the top. `scratch` holds one row of dequantized f32, `blocks` the case's operand a. */
static void exact_dots(const uint8_t * blocks, enum ggml_type type, uint32_t rows,
                       uint32_t vector_elements, const float * x, float * out, float * scratch) {
    assert(rows >= 1);
    assert(vector_elements >= 1);
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    /* Every matvec format in the case table has a `to_float`; F32, the format with none, is not a
     * matvec case, so there is no byte-copy fallback to take here. */
    assert(traits->to_float != NULL);
    const size_t row_bytes = ggml_row_size(type, (int64_t) vector_elements);
    for (uint32_t row = 0; row < rows; ++row) {
        traits->to_float(blocks + (size_t) row * row_bytes, scratch, (int64_t) vector_elements);
        double sum = 0.0;
        for (uint32_t element = 0; element < vector_elements; ++element) {
            sum += (double) scratch[element] * (double) x[element];
        }
        out[row] = (float) sum;
    }
}

/* The largest relative difference between ggml's array and the exact one, over the rows whose
 * exact value is not zero. The pair is written for one format, so this is the number the README
 * reports for that format and M2's matvec tolerance is set from. */
static double largest_relative_difference(const float * got, const float * exact, uint32_t rows) {
    assert(rows >= 1);
    double largest = 0.0;
    uint32_t compared = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const double want = (double) exact[row];
        if (want == 0.0) {
            continue; // a zero exact value has no relative difference to state
        }
        const double difference = fabs(((double) got[row] - want) / want);
        if (difference > largest) {
            largest = difference;
        }
        ++compared;
    }
    assert(compared >= 1); // 16 rows of real weights never all dot to zero
    return largest;
}

/* The MoE router golden: the top-k gating of `build_moe_ffn` (src/llama-graph.cpp) for one token of
 * `qwen4exp`'s MoE, starting from the expert logits. The router's own weight tensor,
 * `blk.0.ffn_gate_inp.weight`, is 512 x 2560 bf16 = 2 621 440 bytes, more than twice the
 * 1 048 576-byte budget the op golden files share (`op_file_bytes_max` of
 * tests/golden/ops_test.zig), so the file records the logits and the gating's two outputs and
 * not the weights that made the logits. Case 0's logits are ggml's `ggml_mul_mat` of that tensor
 * and a drawn hidden vector; case 1's are a crafted ladder with one exact tie at the boundary
 * of the top ten. */

/* The two counts the gating works with, as the model's metadata gives them: the expert count it
 * spreads its softmax over and the number of experts it keeps. `qwen4exp.expert_count` and
 * `qwen4exp.expert_used_count` are read at src/llama-model.cpp:1263 and :1265, held by the graph at
 * src/llama-graph.cpp:1471-1472, and passed at src/models/qwen4exp.cpp:998.
 * `read_router_parameters` refuses a model whose metadata says anything else, so these are the
 * counts every array and every section of the two cases is built from. Units: experts. */
#define router_expert_count  512u
#define router_experts_used   10u
/* The case kind of the second framing that these two cases declare. The rope file declares 0. */
#define router_op_id             1u
/* Elements of the hidden vector the router reads, which is also the element count of one row of its
 * weight tensor. Units: elements. */
#define router_hidden hidden_size
/* Bytes of `blk.0.ffn_gate_inp.weight` in full: bf16 stores two bytes per element and its ggml block
 * is one element wide, so `ggml_row_size(bf16, 2560) * 512`. Units: bytes. */
#define router_gate_bytes (2u * router_hidden * router_expert_count)
/* `src/llama-graph.cpp:2141` clamps the sum the weights are divided by to this minimum, a literal of
 * that line (2^-14). The division at :2144 is the last op whose result the golden records. Units:
 * raw f32. */
#define router_sum_minimum (6.103515625e-5f)
/* The hidden vector of the first router case: the rng stream its values come from. The rope case
 * takes the two streams below this one. Units: rng draws. */
#define router_stream (2u * case_count + 2u)
/* The scale the hidden vector of the first case is drawn at: the same as a matvec input vector's,
 * which is what makes the logits the dot of a unit-scale vector and the model's own weights. Units:
 * raw f32. */
#define router_scale scale_unit
/* The second case's logits are a ladder with one rung shared: `router_crafted_above` experts step
 * down from `router_crafted_top` by `router_crafted_step` each, the pair of experts at the boundary
 * of the top ten both hold `router_crafted_tied` (written from one expression, so their bit patterns
 * cannot differ), and the experts below step down from `router_crafted_low` by
 * `router_crafted_tail_step` each. The tail stays below the tie, and
 * `check_router_case` counts the experts whose softmax probability equals the tie's and
 * refuses any count but the two of it. Units: raw f32, and experts for the count. */
#define router_crafted_top        (10.0f)
#define router_crafted_step        (0.25f)
#define router_crafted_above          9u
#define router_crafted_tied        (7.75f)
#define router_crafted_low          (7.5f)
#define router_crafted_tail_step   (0.01f)

/* The router's parameters, as the metadata of the shard that carries them gives them. */
struct router_parameters {
    uint32_t expert_count;  /* qwen4exp.expert_count */
    uint32_t expert_used;   /* qwen4exp.expert_used_count */
    uint32_t expert_groups; /* qwen4exp.expert_group_count, 0 when the key is absent */
    int      scale_present; /* whether qwen4exp.expert_weights_scale is in the metadata at all */
    float    scale;         /* that key's f32 value, 0.0f when the key is absent */
};

/* What the gating wrote for one case: the probabilities over all 512 logits, which are what the ids
 * index into, the ids themselves, and the weight of each id. */
struct router_outputs {
    float probs[router_expert_count];
    int32_t ids[router_experts_used];
    float weights[router_experts_used];
};

/* The router parameters of the model. The two counts are refused when no shard carries them or when
 * an integer neither fits, as `read_rope_parameters` refuses the widths it sizes arrays for; the
 * group count and the weights scale are optional keys in llama.cpp's own loaders
 * (src/llama-model.cpp:1266 reads the group count and src/models/glm4-moe.cpp:11 the weights
 * scale, each with the `false` that lets an absent key stand), so an absent one is recorded
 * rather than refused. */
static int read_router_parameters(const struct gguf_context * ctx, const char * architecture,
                                  struct router_parameters * router) {
    char key[128];
    snprintf(key, sizeof key, "%s.expert_count", architecture);
    if (!meta_u32(ctx, key, &router->expert_count)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.expert_used_count", architecture);
    if (!meta_u32(ctx, key, &router->expert_used)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    router->expert_groups = 0;
    snprintf(key, sizeof key, "%s.expert_group_count", architecture);
    (void) meta_u32(ctx, key, &router->expert_groups);
    router->scale = 0.0f;
    snprintf(key, sizeof key, "%s.expert_weights_scale", architecture);
    router->scale_present = meta_f32(ctx, key, &router->scale);
    /* `expert_groups <= 1` is what keeps the group path of `build_moe_ffn`
     * (src/llama-graph.cpp:2083-2104) out of these bytes: the gating goes straight from the softmax
     * to the argsort. */
    assert(router->expert_count == router_expert_count);
    assert(router->expert_used == router_experts_used);
    assert(router->expert_groups <= 1u);
    return 0;
}

/* The ladder of the second case: one f32 per expert, the two experts at the boundary of the top ten
 * written from one expression so their bit patterns cannot differ. */
static void router_crafted_logits(float * logits) {
    for (uint32_t expert = 0; expert < router_expert_count; ++expert) {
        if (expert < router_crafted_above) {
            logits[expert] = router_crafted_top - router_crafted_step * (float) expert;
        } else if (expert < router_crafted_above + 2u) {
            logits[expert] = router_crafted_tied;
        } else {
            logits[expert] = router_crafted_low -
                             router_crafted_tail_step * (float) (expert - router_crafted_above - 2u);
        }
    }
}

/* The gating of `build_moe_ffn` for one token, in the order of that function: the softmax of the
 * logits (:2043, the branch of the gating type the model passes at src/models/qwen4exp.cpp:1001),
 * the i32 ids of the `expert_used` largest of them (:2109), the weights those ids pick out of the
 * softmax (:2123), and the norm_w block the model asks for at src/models/qwen4exp.cpp:999: the sum
 * of the kept weights (:2137), its clamp (:2141), and the division of each weight by it (:2144).
 * The scale at :2149-2151 runs only when `w_scale` is neither 0 nor 1, the condition of that line.
 * `*ids_out` is the argsort view: its bytes are the i32 ids the golden records. */
static struct ggml_tensor * graph_router(struct ggml_context * ctx, struct ggml_tensor * logits,
                                         uint32_t expert_used, float w_scale,
                                         struct ggml_tensor ** ids_out,
                                         struct ggml_tensor ** probs_out) {
    struct ggml_tensor * probs = ggml_soft_max(ctx, logits);
    *probs_out = probs;
    struct ggml_tensor * ids = ggml_argsort_top_k(ctx, probs, (int) expert_used);
    *ids_out = ids;
    struct ggml_tensor * rows = ggml_reshape_3d(ctx, probs, 1, (int64_t) router_expert_count, 1);
    struct ggml_tensor * weights = ggml_get_rows(ctx, rows, ids);
    weights = ggml_reshape_2d(ctx, weights, (int64_t) expert_used, 1);
    struct ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights);
    weights_sum = ggml_clamp(ctx, weights_sum, router_sum_minimum, INFINITY);
    weights = ggml_div(ctx, weights, weights_sum);
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, w_scale);
    }
    return ggml_reshape_3d(ctx, weights, 1, (int64_t) expert_used, 1);
}

/* The properties every router case has, checked against the bytes ggml wrote. The ids are distinct
 * experts below the expert count; the probabilities they name are in non-increasing order, because
 * `ggml_argsort_top_k` (ggml/src/ggml.c:5441) is a descending argsort seen through a view of its
 * first `k` (ggml/src/ggml-cpu/ops.cpp:8521); the weights follow that same order, because
 * `ggml_get_rows` copies the probability of each id into the id's own slot; every weight lies
 * between 0 and 1; and the kept weights sum to one, because `norm_w` divided them by their own sum
 * and that sum was far above the clamp's minimum. The crafted case adds the tie: exactly two
 * probabilities hold the tied value, the nine experts above it are all kept in ladder order, and of
 * the tied pair exactly one is among the ids - the kept one in `*tie_kept_out`, the dropped one in
 * `*tie_dropped_out`. */
static int check_router_case(const struct router_outputs * got, int crafted, int32_t * tie_kept_out,
                             int32_t * tie_dropped_out) {
    double total = 0.0;
    for (uint32_t slot = 0; slot < router_experts_used; ++slot) {
        const int32_t id = got->ids[slot];
        if (id < 0 || (uint32_t) id >= router_expert_count) {
            fprintf(stderr, "the gating chose expert %" PRId32 " of %" PRIu32 "\n", id,
                    router_expert_count);
            return 1;
        }
        for (uint32_t before = 0; before < slot; ++before) {
            /* Distinct ids: a repeated id would price one expert twice and drop another. */
            assert(got->ids[before] != id);
            assert(got->probs[got->ids[before]] >= got->probs[id]); /* the argsort's order */
            assert(got->weights[before] >= got->weights[slot]);     /* the same order, divided once */
        }
        assert(got->weights[slot] > 0.0f);
        assert(got->weights[slot] <= 1.0f);
        total += (double) got->weights[slot];
    }
    /* The division ran and the clamp left the sum alone: a golden whose weights summed to 2 or to
     * 0.5 would be a golden the reference op could not be measured against. */
    assert(total > 0.999 && total < 1.001);
    if (!crafted) {
        return 0;
    }
    uint32_t tied = 0;
    for (uint32_t expert = 0; expert < router_expert_count; ++expert) {
        tied += got->probs[expert] == got->probs[router_crafted_above] ? 1u : 0u;
    }
    assert(tied == 2u); /* the pair and nothing else: `router_crafted_logits` */
    assert(got->probs[router_crafted_above] == got->probs[router_crafted_above + 1u]);
    for (uint32_t slot = 0; slot < router_crafted_above; ++slot) {
        assert((uint32_t) got->ids[slot] == slot); /* the nine above the tie, kept in ladder order */
    }
    const int32_t kept = got->ids[router_crafted_above];
    const int32_t other = kept == (int32_t) (router_crafted_above + 1u) ? (int32_t) router_crafted_above
                                                                       : (int32_t) (router_crafted_above + 1u);
    for (uint32_t slot = 0; slot < router_experts_used; ++slot) {
        assert(got->ids[slot] != other); /* one of the pair is kept, the other dropped */
    }
    *tie_kept_out = kept;
    *tie_dropped_out = other;
    return 0;
}

/* One router case: the `logits` this file made, the gating's two outputs, and the three sections of
 * the case written to `out`. The operand section holds the logits themselves: for the first case the
 * bytes `ggml_mul_mat` wrote, for the second the crafted ladder ggml was handed. */
static int write_router_case(FILE * out, const struct router_parameters * router,
                             const float * logits, int crafted, struct router_outputs * got,
                             int32_t * tie_kept_out, int32_t * tie_dropped_out,
                             uint8_t * work, size_t work_capacity) {
    static uint8_t router_context_buffer[context_bytes];
    const struct ggml_init_params params = {
        .mem_buffer = router_context_buffer,
        .mem_size = sizeof router_context_buffer,
        .no_alloc = false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init failed for the router case\n");
        return 1;
    }
    struct ggml_tensor * operand = tensor_of_floats(ctx, router_expert_count);
    memcpy(operand->data, logits, sizeof got->probs);
    struct ggml_tensor * ids_tensor = NULL;
    struct ggml_tensor * probs_tensor = NULL;
    struct ggml_tensor * root = graph_router(ctx, operand, router->expert_used, router->scale,
                                             &ids_tensor, &probs_tensor);
    float * values = NULL;
    int failed = root == NULL || compute_graph(ctx, root, work, work_capacity, &values);
    if (!failed) {
        assert(ggml_nelements(operand) == (long long) router_expert_count);
        assert((uint64_t) ggml_nelements(root) == router_experts_used);
        assert(ggml_is_contiguous(ids_tensor));
        assert(ggml_is_contiguous(probs_tensor));
        memcpy(got->probs, probs_tensor->data, sizeof got->probs);
        memcpy(got->ids, ids_tensor->data, sizeof got->ids);
        memcpy(got->weights, values, sizeof got->weights);
    }
    ggml_free(ctx);
    if (failed) {
        return 1;
    }
    int32_t tie_kept = -1;
    int32_t tie_dropped = -1;
    if (check_router_case(got, crafted, &tie_kept, &tie_dropped)) {
        return 1;
    }
    /* The three sections, in the order the framing names them: the logits this file made, the i32
     * ids ggml's argsort put first, and the weights of its division. */
    if (write_u32(out, router_op_id) || write_u32(out, router_expert_count) ||
        write_u32(out, router_experts_used) || write_u32(out, router_experts_used) ||
        fwrite(logits, sizeof(float), router_expert_count, out) != router_expert_count ||
        fwrite(got->ids, sizeof(int32_t), router_experts_used, out) != router_experts_used ||
        fwrite(got->weights, sizeof(float), router_experts_used, out) != router_experts_used) {
        fprintf(stderr, "writing the router case failed\n");
        return 1;
    }
    printf("| router.bin | MoE router | %s | [0, %" PRIu32 ") | `%" PRIu32 "` | `%" PRIu32 "` | "
           "`f32` | `ggml_soft_max, ggml_argsort_top_k, ggml_get_rows, ggml_sum_rows, ggml_clamp, "
           "ggml_div (src/llama-graph.cpp:2043-2144)` |\n",
           crafted ? "the crafted ladder of `router_crafted_logits`"
                   : "`ggml_mul_mat` of `blk.0.ffn_gate_inp.weight`",
           router_expert_count, router_expert_count, router_experts_used);
    if (crafted) {
        *tie_kept_out = tie_kept;   /* the caller prints the tie's README lines after the table */
        *tie_dropped_out = tie_dropped;
    }
    return 0;
}

/* The README lines that list what a case chose: one line per kept expert, the probability the
 * softmax gave it and the weight the division gave it, in the order the gating puts them. */
static void print_router_outputs(uint32_t case_index, const struct router_outputs * got) {
    double total = 0.0;
    for (uint32_t slot = 0; slot < router_experts_used; ++slot) {
        total += (double) got->weights[slot];
    }
    printf("\nRouter case %" PRIu32 " (the bytes of the case above, in the order the gating puts "
           "them): the ten\nkept experts, the probability `ggml_soft_max` gave each, and the weight "
           "`ggml_div` gave\neach. Their weights sum to `%.9g`.\n\n",
           case_index, total);
    for (uint32_t slot = 0; slot < router_experts_used; ++slot) {
        printf("  slot %" PRIu32 ": expert `%" PRId32 "`, probability `%.9g`, weight `%.9g`\n", slot,
               got->ids[slot], (double) got->probs[got->ids[slot]], (double) got->weights[slot]);
    }
}

/* The README lines of the router section: what the gating is, and every parameter it is given, in
 * the form the mRoPE section records its nine. */
static void print_router_readme(const struct router_parameters * router, const char * architecture) {
    printf("\n## MoE router gating (the second op of the second framing)\n\n"
           "`router.bin` holds the top-k gating of `build_moe_ffn` (src/llama-graph.cpp) for one "
           "token,\nstarting from the expert logits rather than from the hidden vector. The "
           "router's weight\ntensor, `blk.0.ffn_gate_inp.weight`, is 512 rows x 2560 bf16 elements "
           "= 2 621 440\nbytes, more than twice the 1 048 576-byte budget the op golden files "
           "share (`op_file_bytes_max` of tests/golden/ops_test.zig), so the file "
           "records the\n512 logits and the two outputs of the gating and not those weights. The "
           "first case's\nlogits are `ggml_mul_mat` of that whole tensor and a drawn hidden vector; "
           "the second\ncase's logits are the crafted ladder described below. The gating is the "
           "softmax branch of\n`build_moe_ffn` with `norm_w` true and no expert bias, as "
           "src/models/qwen4exp.cpp:992-1005\ncalls it for this model. Both cases are written in the "
           "second framing: 512 f32 logits,\nthen the 10 i32 expert ids in the order the gating puts "
           "them, then the 10 f32\nweights of those ids.\n\n");
    printf("expert_count: `%" PRIu32 "`, `%s.expert_count` (src/llama-model.cpp:1263, held by the "
           "graph at src/llama-graph.cpp:1471, passed at src/models/qwen4exp.cpp:998)\n",
           router->expert_count, architecture);
    printf("expert_used_count: `%" PRIu32 "`, `%s.expert_used_count` (src/llama-model.cpp:1265, held "
           "by the graph at src/llama-graph.cpp:1472, passed at src/models/qwen4exp.cpp:998)\n",
           router->expert_used, architecture);
    printf("gating function: `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX` "
           "(src/models/qwen4exp.cpp:1001), `ggml_soft_max` over all %" PRIu32 " logits "
           "(src/llama-graph.cpp:2043)\n", router->expert_count);
    printf("selection: `ggml_argsort_top_k` (src/llama-graph.cpp:2109, ggml/src/ggml.c:5441) then "
           "`ggml_get_rows` of the softmax by those ids (src/llama-graph.cpp:2123)\n");
    printf("normalization: `norm_w` true (src/models/qwen4exp.cpp:999): `ggml_sum_rows` "
           "(src/llama-graph.cpp:2137), `ggml_clamp` of that sum to a minimum of `%.9g` (:2141), "
           "`ggml_div` of each weight by it (:2144)\n", (double) router_sum_minimum);
    printf("scale: expert_weights_scale %s, and `qwen4exp` passes `hparams.expert_weights_scale` "
           "(src/models/qwen4exp.cpp:1000) from no metadata key at all, so it keeps the default `0` "
           "of src/llama-hparams.h:124, the `w_scale != 0.0f && w_scale != 1.0f` of "
           "src/llama-graph.cpp:2149 is false, and no `ggml_scale` step applies\n",
           router->scale_present ? "is held by the metadata key" : "is held by no metadata key");
    printf("expert_group_count: `%" PRIu32 "` (%s); `build_moe_ffn` runs its group path only above 1 "
           "(src/llama-graph.cpp:2083), so these bytes go from the softmax straight to the "
           "argsort\n", router->expert_groups,
           router->expert_groups == 0u ? "no metadata key, read as 0" : "the metadata key's value");
    printf("\nThe first case reads the whole of `blk.0.ffn_gate_inp.weight`: %" PRIu32 " rows of "
           "%" PRIu32 "\nbf16 elements, and a hidden vector of %" PRIu32 " f32 drawn from the "
           "splitmix64 stream\n`rng_seed + %" PRIu32 "` at the scale %g, the scale of a matvec input "
           "vector. The second\ncase's logits are the ladder `router_crafted_logits` builds: experts "
           "0..%" PRIu32 " step\ndown from %g by %g each, experts %" PRIu32 " and %" PRIu32 " both "
           "hold %g, and experts %" PRIu32 "\nand above step down from %g by %g.\n\n",
           router_expert_count, router_hidden, router_hidden, router_stream, (double) router_scale,
           router_crafted_above - 1u, (double) router_crafted_top, (double) router_crafted_step,
           router_crafted_above, router_crafted_above + 1u, (double) router_crafted_tied,
           router_crafted_above + 2u, (double) router_crafted_low, (double) router_crafted_tail_step);
    printf("| file | op | logits from | element range | logits | experts kept | operand type | "
           "ggml calls |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
}

/* The README lines about the tie of the second case, printed after the table both cases' rows go
 * into. `ggml_argsort_top_k` sorts the row with `std::sort` and a strict `>`
 * (ggml/src/ggml-cpu/ops.cpp:8478-8521), which is not a stable sort: which of two tied experts
 * lands in the last kept slot is that sort's choice on this input, and this run's answer is one of
 * the two values printed below. The two probabilities are equal, so the ten weights are the same
 * bytes either way and only one id byte records the choice. */
static void print_router_tie(int32_t tie_kept, int32_t tie_dropped) {
    printf("\nThe tie of the second case: experts `%" PRIu32 "` and `%" PRIu32 "` both hold the "
           "logit\n`%.9g`, so `ggml_soft_max` gives them the same probability and the top-%" PRIu32
           "\nboundary falls between them. `ggml_argsort_top_k` reaches that boundary through\n"
           "`std::sort`, which is not stable, so the choice between the two is the sort's, not the\n"
           "gating's: this run kept expert `%" PRId32 "` in the last slot and dropped expert `%" PRId32
           "`.\nThe weights of the case do not depend on which of the two it keeps, because their\n"
           "probabilities are equal; only the id byte of that slot records the choice.\n",
           router_crafted_above, router_crafted_above + 1u, (double) router_crafted_tied,
           router_experts_used, (int32_t) tie_kept, (int32_t) tie_dropped);
}

/* The router file: the model's own logits and the crafted ladder, both gated by the same graph. */
static int write_router_file(const char * out_dir, struct gguf_context * const * contexts,
                             FILE * const * shards, uint32_t shard_count, const char * architecture,
                             uint8_t * work, size_t work_capacity) {
    struct router_parameters router;
    int found = 0;
    for (uint32_t index = 0; index < shard_count && !found; ++index) {
        found = read_router_parameters(contexts[index], architecture, &router) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the router metadata of the architecture `%s`\n",
                architecture);
        return 1;
    }
    /* The router's own weight tensor, in full. The case table reads 16 rows of it for one matvec
     * case; the gating needs every row, so the shape the shard reports is checked against the two
     * counts the metadata gave before a byte is copied. */
    struct tensor_ref ref;
    memset(&ref, 0, sizeof ref);
    uint32_t shard_index = 0;
    for (uint32_t index = 0; index < shard_count && !ref.found; ++index) {
        if (find_tensor(contexts[index], "blk.0.ffn_gate_inp.weight", GGML_TYPE_BF16, &ref)) {
            return 1;
        }
        if (ref.found) {
            shard_index = index;
        }
    }
    if (!ref.found) {
        fprintf(stderr, "no tensor named 'blk.0.ffn_gate_inp.weight' in the shards given\n");
        return 1;
    }
    const struct gguf_context * gguf = contexts[shard_index];
    const int64_t * ne = gguf_get_tensor_ne(gguf, ref.tensor_id);
    assert((uint64_t) ne[0] == router_hidden);
    assert((uint64_t) ne[1] == router_expert_count);
    assert(gguf_get_tensor_size(gguf, ref.tensor_id) == router_gate_bytes);
    const off_t file_offset = (off_t)(gguf_get_data_offset(gguf) +
                                      gguf_get_tensor_offset(gguf, ref.tensor_id));
    static uint8_t gate[router_gate_bytes];
    if (fseeko(shards[shard_index], file_offset, SEEK_SET) != 0 ||
        fread(gate, sizeof gate, 1, shards[shard_index]) != 1) {
        fprintf(stderr, "reading the whole of 'blk.0.ffn_gate_inp.weight' failed\n");
        return 1;
    }

    char file_name[512];
    if (snprintf(file_name, sizeof file_name, "%s/router.bin", out_dir) >= (int) sizeof file_name) {
        fprintf(stderr, "output path for router.bin is too long\n");
        return 1;
    }
    FILE * out = fopen(file_name, "wb");
    if (out == NULL) {
        fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
        return 1;
    }
    print_router_readme(&router, architecture);

    static float logits[router_expert_count];
    static float hidden[router_hidden];
    struct router_outputs got[2];
    int32_t tie_kept = -1;
    int32_t tie_dropped = -1;
    int failed = 0;

    /* The logits of the first case: ggml's own `ggml_mul_mat` of the model's router weights and a
     * drawn hidden vector, on one thread like every other graph here. */
    rng_seed_stream(rng_seed + router_stream);
    rng_fill(hidden, router_hidden, router_scale);
    {
        static uint8_t logits_context_buffer[context_bytes];
        const struct ggml_init_params params = {
            .mem_buffer = logits_context_buffer,
            .mem_size = sizeof logits_context_buffer,
            .no_alloc = false,
        };
        struct ggml_context * ctx = ggml_init(params);
        if (ctx == NULL) {
            fprintf(stderr, "ggml_init failed for the router logits\n");
            failed = 1;
        }
        struct ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16,
                                                          (int64_t) router_hidden,
                                                          (int64_t) router_expert_count);
        struct ggml_tensor * b = tensor_of_floats(ctx, router_hidden);
        memcpy(weights->data, gate, sizeof gate);
        memcpy(b->data, hidden, sizeof hidden);
        struct ggml_tensor * made = graph_matvec(ctx, weights, b);
        float * values = NULL;
        if (failed || compute_graph(ctx, made, work, work_capacity, &values)) {
            failed = 1;
        } else {
            assert((uint64_t) ggml_nelements(made) == router_expert_count);
            memcpy(logits, values, sizeof logits);
        }
        ggml_free(ctx);
    }
    if (!failed && write_router_case(out, &router, logits, 0, &got[0], &tie_kept,
                                     &tie_dropped, work, work_capacity)) {
        failed = 1;
    }
    /* The second case: the crafted ladder, tied at the boundary of the top ten. */
    if (!failed) {
        router_crafted_logits(logits);
        if (write_router_case(out, &router, logits, 1, &got[1], &tie_kept, &tie_dropped,
                              work, work_capacity)) {
            failed = 1;
        }
    }
    for (uint32_t case_index = 0; case_index < 2u && !failed; ++case_index) {
        print_router_outputs(case_index, &got[case_index]);
    }
    if (!failed) {
        print_router_tie(tie_kept, tie_dropped);
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
        failed = 1;
    }
    return failed;
}

static int same_values(const float * left, const float * right, uint32_t count) {
    return memcmp(left, right, (size_t) count * sizeof(float)) == 0;
}

/* --------------------------------------------------------------------------- *
 * The sixth op golden: the causal conv1d of the DeltaNet recurrent path, the third kind of case of
 * the second framing. `build_conv_state_at` (src/models/qwen4exp.cpp:1131-1183) lays the state's
 * `conv_kernel_size - 1` columns and the new token's column next to each other with
 * `ggml_concat(ctx, state, ggml_transpose(ctx, x), 0)` (:1157), and `ggml_ssm_conv` (called at :920,
 * node built at ggml/src/ggml.c:5659-5683) reads a window of `d_conv` of those columns for every
 * token: `n_t = sx->ne[0] - d_conv + 1` (:5668) is one for a window of four columns holding three
 * state columns and one token. The window's columns run oldest to newest, so the token is the last
 * column of its own window and no column written after it enters its output: that is what makes the
 * op causal, and the tests of tests/golden/conv1d_test.zig read that fact off these bytes.
 *
 * The conv of this model runs over 10 240 channels (src/models/qwen4exp.cpp:911). Its whole window
 * for one token would be 10 240 x 4 f32 = 163 840 bytes, its kernel 163 840 bytes again and its
 * output 40 960 bytes: three sections of that size are 368 640 bytes per case, and two cases do not
 * fit the 1 048 576 bytes the op golden files share (`op_file_bytes_max` of
 * tests/golden/ops_test.zig). The conv is depthwise - channel j of the window is dotted with row j
 * of the kernel, `s[i0 + i1 * ncs] * c[i0 + i1 * nc]` at ggml/src/ggml-cpu/ops.cpp:9748 - so the
 * channels do not mix, and the file records the first 128 of them: one head, the width
 * `qwen4exp.ssm.state_size` gives.
 * --------------------------------------------------------------------------- */

/* The third case kind the second framing's `op_id` field holds. Units: the id, not a count. */
#define conv_op_id             2u
/* `qwen4exp.ssm.conv_kernel`, the `d_conv` of the conv node and ne[0] of the kernel tensor.
 * Units: taps. */
#define conv_kernel_taps       4u
/* The columns one state row holds, `conv_kernel_size - 1` as src/models/qwen4exp.cpp:913 passes
 * them. Units: columns. */
#define conv_state_columns     3u
/* The channels of one head, `qwen4exp.ssm.state_size`. Units: channels. */
#define conv_head_channels   128u
/* The channels the conv runs over: `head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads` at
 * src/models/qwen4exp.cpp:911. Units: channels. */
#define conv_channels_full 10240u
/* One case's input section: the window, four columns of 128 channels. Units: f32 values. */
#define conv_window_elements  (conv_head_channels * conv_kernel_taps)
/* One state row: three columns of 128 channels. Units: f32 values. */
#define conv_state_elements   (conv_head_channels * conv_state_columns)
/* Bytes of the whole kernel tensor, 4 x 10 240 f32. Units: bytes. */
#define conv_kernel_bytes     (conv_channels_full * conv_kernel_taps * 4u)
/* The two rng streams of the two cases, after the case table's, the rope pair's and the router's.
 * Units: rng streams. */
#define conv_stream_base  (2u * case_count + 3u)
/* The scale the drawn state and token values are drawn at: the scale of a matvec input vector, so
 * the window holds values of the size a residual-stream value of this model has. Units: raw f32. */
#define conv_scale         scale_unit
/* The conv kernel of the first recurrent layer: LLM_TENSOR_SSM_CONV1D of src/llama-arch.cpp:488,
 * built with ne {ssm_d_conv, conv_dim} at src/models/qwen4exp.cpp:232. */
#define conv_kernel_tensor "blk.0.ssm_conv1d.weight"

/* The conv parameters, as this run read them. The five metadata values are read where the
 * architecture loads them (src/models/qwen4exp.cpp:33-37); the channel count is the arithmetic of
 * the same file's head widths (:198-201) and the graph's own sum (:911). */
struct conv_parameters {
    uint32_t kernel_taps;    /* qwen4exp.ssm.conv_kernel */
    uint32_t state_size;     /* qwen4exp.ssm.state_size */
    uint32_t inner_size;     /* qwen4exp.ssm.inner_size */
    uint32_t time_step_rank; /* qwen4exp.ssm.time_step_rank */
    uint32_t group_count;    /* qwen4exp.ssm.group_count */
    uint32_t channels_full;  /* the two widths, each counted as the graph counts them */
};

/* What one conv case records, in the order the bytes of the case hold them: the window ggml built
 * and the conv read, the kernel rows of its channels, and the output the conv wrote. The state
 * before is the window's first three columns and the state after its last three, so neither is a
 * section of its own - the README this generator writes gives their byte ranges. */
struct conv_case {
    float window[conv_window_elements];
    float output[conv_head_channels];
};

/* The conv parameters of the model, from the shard that carries them. The five keys are required by
 * `load_arch_hparams` of src/models/qwen4exp.cpp:33-42, so a shard that holds none of them is
 * here rather than defaulted. */
static int read_conv_parameters(const struct gguf_context * ctx, const char * architecture,
                                struct conv_parameters * conv) {
    char key[128];
    uint32_t * field[] = { &conv->kernel_taps, &conv->state_size, &conv->inner_size,
                           &conv->time_step_rank, &conv->group_count };
    const char * name[] = { "conv_kernel", "state_size", "inner_size", "time_step_rank",
                            "group_count" };
    for (uint32_t index = 0; index < sizeof field / sizeof field[0]; ++index) {
        snprintf(key, sizeof key, "%s.ssm.%s", architecture, name[index]);
        if (!meta_u32(ctx, key, field[index])) {
            fprintf(stderr, "no shard carries an integer %s\n", key);
            return 1;
        }
    }
    /* head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads, the conv_channels of
     * src/models/qwen4exp.cpp:911: the four names there are locals of that function, head_k_dim
     * from ssm_d_state (:869), num_k_heads from ssm_n_group (:870), num_v_heads from ssm_dt_rank
     * (:871) and head_v_dim from ssm_d_state (:872). */
    conv->channels_full = conv->state_size * conv->group_count * 2u +
                          conv->state_size * conv->time_step_rank;
    /* The constants that size the arrays of this file are the model's own numbers, and the channel
     * count is the one the graph asserts on the state row (`state_cols * channels == row_total`,
     * src/models/qwen4exp.cpp:1146). */
    assert(conv->kernel_taps == conv_kernel_taps);
    assert(conv->kernel_taps == conv_state_columns + 1u);
    assert(conv->state_size == conv_head_channels);
    assert(conv->channels_full == conv_channels_full);
    return 0;
}

/* The model's own conv kernel, in full: `conv_kernel_bytes` of f32 with ne {4, 10 240}. The first
 * 512 of those values are the `conv_kernel_taps` taps of each of channels 0..127, because ggml
 * stores a tensor with ne[0] fastest, and those are the kernel bytes the conv reads for the
 * channels this file records. */
static int read_conv_kernel(const struct gguf_context * gguf, FILE * shard, float * kernel,
                            uint32_t capacity) {
    struct tensor_ref ref;
    memset(&ref, 0, sizeof ref);
    if (find_tensor(gguf, conv_kernel_tensor, GGML_TYPE_F32, &ref) || !ref.found) {
        return 1;
    }
    const int64_t * ne = gguf_get_tensor_ne(gguf, ref.tensor_id);
    if (ne[0] != (int64_t) conv_kernel_taps || ne[1] != (int64_t) conv_channels_full ||
        ne[2] != 1 || ne[3] != 1) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " x %" PRId64 ", the case table expects %u x %u\n",
                conv_kernel_tensor, ne[0], ne[1], conv_kernel_taps, conv_channels_full);
        return 1;
    }
    if (gguf_get_tensor_size(gguf, ref.tensor_id) != conv_kernel_bytes ||
        capacity != conv_channels_full * conv_kernel_taps) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " bytes, %u f32 were asked for\n",
                conv_kernel_tensor, gguf_get_tensor_size(gguf, ref.tensor_id), capacity);
        return 1;
    }
    const off_t file_offset = (off_t)(gguf_get_data_offset(gguf) +
                                      gguf_get_tensor_offset(gguf, ref.tensor_id));
    if (fseeko(shard, file_offset, SEEK_SET) != 0 ||
        fread(kernel, conv_kernel_bytes, 1, shard) != 1) {
        fprintf(stderr, "reading the whole of '%s' failed\n", conv_kernel_tensor);
        return 1;
    }
    /* Every kernel value is a number the conv can multiply: a NaN or an infinity in the tensor
     * would make the case's output bytes meaningless. */
    for (uint32_t index = 0; index < conv_window_elements; ++index) {
        if (!isfinite(kernel[index])) {
            fprintf(stderr, "'%s' holds a non-finite value among the channels this file records\n",
                    conv_kernel_tensor);
            return 1;
        }
    }
    return 0;
}

/* One conv case, built and run the way the model's graph builds it: the state row reshaped to
 * (columns, channels, 1) (the `ggml_reshape_3d` of src/models/qwen4exp.cpp:1154), the token
 * appended as one more column (`ggml_concat(ctx, state, ggml_transpose(ctx, x), 0)`, :1157),
 * `ggml_ssm_conv` over the window (:920), and the last `conv_state_columns` columns of the window
 * made contiguous by the `ggml_cont` the state copy of the same function uses (:1179) with the
 * column offset of its rollback slot 0 (`ne[0] - state_cols - slot`, :1167). The three tensors the
 * case records are ends of one forward pass, so each holds what ggml computed for it. The kernel
 * tensor is the model's, cut to the 128 channels this case convolves. */
static int compute_conv_case(const float * kernel_values, const float * state_values,
                             const float * token_values, const uint8_t * work,
                             size_t work_capacity, struct conv_case * got) {
    static uint8_t context_buffer[context_bytes]; // the ggml context of one conv case
    const struct ggml_init_params params = {
        .mem_buffer = context_buffer, .mem_size = sizeof context_buffer, .no_alloc = false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init failed for the conv case\n");
        return 1;
    }

    struct ggml_tensor * state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conv_state_columns,
                                                    conv_head_channels, 1);
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conv_head_channels, 1, 1);
    struct ggml_tensor * kernel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_kernel_taps,
                                                     conv_head_channels);
    assert((uint64_t) ggml_nelements(state) == conv_state_elements);
    assert((uint64_t) ggml_nelements(x) == conv_head_channels);
    assert((uint64_t) ggml_nelements(kernel) == conv_window_elements);
    memcpy(state->data, state_values, sizeof(float) * conv_state_elements);
    memcpy(x->data, token_values, sizeof(float) * conv_head_channels);
    memcpy(kernel->data, kernel_values, sizeof(float) * conv_window_elements);

    struct ggml_tensor * window = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0);
    struct ggml_tensor * conv = ggml_ssm_conv(ctx, window, kernel);
    const int64_t first = window->ne[0] - (int64_t) conv_state_columns; // :1167 with slot 0
    struct ggml_tensor * tail = ggml_view_3d(ctx, window, conv_state_columns, conv_head_channels,
                                             1, window->nb[1], window->nb[2],
                                             ggml_row_size(window->type, first));
    struct ggml_tensor * after = ggml_cont(ctx, tail);

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, conv);
    ggml_build_forward_expand(graph, window);
    ggml_build_forward_expand(graph, after);
    const struct ggml_cplan plan_size = ggml_graph_plan(graph, 1, NULL); // one thread, no pool
    if (plan_size.work_size > work_capacity) {
        fprintf(stderr, "the conv graph needs %zu work bytes, the buffer holds %zu\n",
                plan_size.work_size, work_capacity);
        ggml_free(ctx);
        return 1;
    }
    struct ggml_cplan plan = plan_size;
    plan.work_data = (uint8_t *) work;
    const enum ggml_status status = ggml_graph_compute(graph, &plan);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "the conv graph answered %d\n", (int) status);
        ggml_free(ctx);
        return 1;
    }
    assert(ggml_graph_n_nodes(graph) == 5); // transpose, concat, conv, the state tail view, cont
    assert(ggml_is_contiguous(conv) && conv->type == GGML_TYPE_F32);
    assert(ggml_is_contiguous(window) && ggml_is_contiguous(after));
    assert((uint64_t) ggml_nelements(conv) == conv_head_channels); // one token, 128 channels
    assert((uint64_t) ggml_nelements(window) == conv_window_elements);
    assert((uint64_t) ggml_nelements(after) == conv_state_elements);

    const float * window_values = (const float *) window->data;
    const float * conv_values = (const float *) conv->data;
    const float * after_values = (const float *) after->data;
    /* The window is the state's three columns with the token's column appended, channel by channel:
     * the layout `ggml_concat` along dim 0 builds and the layout the conv's `ncs` strides over. */
    uint32_t laid_out = 0;
    for (uint32_t channel = 0; channel < conv_head_channels; ++channel) {
        for (uint32_t column = 0; column < conv_kernel_taps; ++column) {
            const float want = column < conv_state_columns
                                   ? state_values[channel * conv_state_columns + column]
                                   : token_values[channel];
            laid_out += window_values[channel * conv_kernel_taps + column] == want ? 1u : 0u;
        }
    }
    assert(laid_out == conv_window_elements);
    /* The cont holds the window's last three columns, the columns a rollback of zero tokens reads
     * back (:1167-1172): the state the next token starts from holds nothing written after the token
     * this case convolved, and it holds that token as its own last column. */
    uint32_t carried = 0;
    for (uint32_t channel = 0; channel < conv_head_channels; ++channel) {
        for (uint32_t column = 0; column < conv_state_columns; ++column) {
            carried += after_values[channel * conv_state_columns + column] ==
                       window_values[channel * conv_kernel_taps + (uint32_t) first + column]
                           ? 1u
                           : 0u;
        }
    }
    assert(carried == conv_state_elements);

    memcpy(got->window, window_values, sizeof got->window);
    memcpy(got->output, conv_values, sizeof got->output);
    ggml_free(ctx);
    return 0;
}

/* The README lines that record where each conv parameter came from and what the two cases hold. The
 * whole README of `tests/golden/ops/` is this generator's stdout, so the citations are output of
 * this run. */
static void print_conv_readme(const struct conv_parameters * conv, const char * architecture) {
    printf("\n## DeltaNet causal conv1d (the second framing's third case kind)\n\n"
           "`conv1d.bin` holds one head of the depthwise causal conv that `build_conv_state_at` "
           "wraps\naround `ggml_ssm_conv` for every recurrent layer: the state is built at\n"
           "src/models/qwen4exp.cpp:1131-1183 and the node is created by the call at\n"
           "src/models/qwen4exp.cpp:920. A case records the window the conv read, the kernel rows "
           "of\nits channels, and the output the conv wrote. The window is four columns of `%u` "
           "channels,\nchannel fastest, oldest column first: the state's `%u` columns then the new "
           "token's column,\nthe order `ggml_concat(ctx, state, ggml_transpose(ctx, x), 0)`\n"
           "(src/models/qwen4exp.cpp:1157) builds. `ggml_ssm_conv` takes that window as\n"
           "`{d_conv - 1 + n_t, d_inner}` with `n_t = sx->ne[0] - d_conv + 1`\n"
           "(ggml/src/ggml.c:5666-5673), so one token is one column, and the output of a token is "
           "the\n"
           "dot of the four columns that end at it: nothing later than the token enters it. The "
           "state\n"
           "before is the window's columns 0..2 of every channel and the state after its columns "
           "1..3,\n"
           "so channel `j` starts at element `4 * j` of the input section, holds its state in\n"
           "`4 * j .. 4 * j + 2` and its token at `4 * j + 3`, and leaves the state the next\n"
           "token reads at `4 * j + 1 .. 4 * j + 3` - the same bytes, the tail that `ggml_view_3d` "
           "of\n"
           ":1169-1172 reads at the offset `ggml_row_size(type, ne[0] - state_cols - slot)` of\n"
           ":1167 with `slot == 0`, and `ggml_cont` of :1179 makes contiguous; this generator\n"
           "runs that copy and refuses a tail that is not the window's last three columns.\n"
           "`ggml_ssm_conv` writes no activation: the model applies `ggml_silu` three lines\n"
           "later (:923), and that is a different op.\n\n",
           conv_head_channels, conv_state_columns);
    printf("Each case is `{op_id, element_count, aux_count, output_count} = {%u, %u, %u, %u}`: the "
           "first\nsection holds the %u values of the window ggml read, the second the %u kernel "
           "values of\nthe same shape, and the third the %u values ggml wrote for the one token of "
           "the case.\n\n",
           conv_op_id, conv_window_elements, conv_window_elements, conv_head_channels,
           conv_window_elements, conv_window_elements, conv_head_channels);
    printf("conv_kernel: `%" PRIu32 "`, `%s.ssm.conv_kernel` (read at src/models/qwen4exp.cpp:33 "
           "into `ssm_d_conv`, src/llama-hparams.h:189; `conv_kernel_size` at :908)\n",
           conv->kernel_taps, architecture);
    printf("state columns: `%" PRIu32 "`, `conv_kernel_size - 1`, the `state_cols` "
           "build_conv_state_at is called with at src/models/qwen4exp.cpp:913\n",
           conv_state_columns);
    printf("state_size: `%" PRIu32 "`, `%s.ssm.state_size` (read at src/models/qwen4exp.cpp:35 into "
           "`ssm_d_state`; the conv's own `head_k_dim` and `head_v_dim` are both that width, :869 "
           "and :872)\n",
           conv->state_size, architecture);
    printf("group_count: `%" PRIu32 "`, `%s.ssm.group_count` (read at src/models/qwen4exp.cpp:37 "
           "into `ssm_n_group`; the conv's `num_k_heads`, :870)\n", conv->group_count, architecture);
    printf("time_step_rank: `%" PRIu32 "`, `%s.ssm.time_step_rank` (read at "
           "src/models/qwen4exp.cpp:36 into `ssm_dt_rank`; the conv's `num_v_heads`, :871)\n",
           conv->time_step_rank, architecture);
    printf("inner_size: `%" PRIu32 "`, `%s.ssm.inner_size` (read at src/models/qwen4exp.cpp:34)\n",
           conv->inner_size, architecture);
    printf("channels the conv runs over: `%" PRIu32 "`, `head_k_dim * num_k_heads * 2 + head_v_dim "
           "* num_v_heads` = `%" PRIu32 " * %" PRIu32 " * 2 + %" PRIu32 " * %" PRIu32 "` "
           "(src/models/qwen4exp.cpp:911), passed as `channels` at :914 and checked against the "
           "state row as `state_cols * channels == row_total` at :1146\n", conv->channels_full,
           conv->state_size, conv->group_count, conv->state_size, conv->time_step_rank);
    printf("channels recorded: `%" PRIu32 "`, the first of those: the conv is depthwise, so "
           "`s[i0 + i1 * ncs] * c[i0 + i1 * nc]` (ggml/src/ggml-cpu/ops.cpp:9748) dots channel `i1` "
           "with kernel row `i1` and no channel mixes, and one head of `%" PRIu32 "` channels is a "
           "whole case\n", conv_head_channels, conv_head_channels);
    printf("kernel tensor: `%s`, f32 with ne {`%" PRIu32 "`, `%" PRIu32 "`, 1, 1} = %u bytes "
           "(LLM_TENSOR_SSM_CONV1D, src/llama-arch.cpp:488; built with ne {ssm_d_conv, conv_dim} at "
           "src/models/qwen4exp.cpp:232). Each case's second section is the first %u f32 of it, the "
           "%u taps of channels 0..%" PRIu32 ": the kernel bytes the conv reads for these "
           "channels\n", conv_kernel_tensor, conv->kernel_taps, conv->channels_full,
           (unsigned) conv_kernel_bytes, conv_window_elements, conv_kernel_taps,
           conv_head_channels - 1u);
    printf("accumulation: `float sumf = 0.0f` and `sumf += s[...] * c[...]` per tap, in tap order "
           "0..%" PRIu32 " (ggml/src/ggml-cpu/ops.cpp:9741-9750). The comment there keeps the plain "
           "float loop because `ggml_vec_dot_f32` accumulates in double, so these bytes are an f32 "
           "sum and not a double one\n", conv_kernel_taps - 1u);
    printf("inputs: the state and the token are drawn from the splitmix64 stream `rng_seed + %u` and "
           "`rng_seed + %u` at the scale %g, the scale of a matvec input vector; the state of the "
           "first case is all zero instead of drawn, the state a sequence starts "
           "with\n", conv_stream_base, conv_stream_base + 1u, (double) conv_scale);
    printf("\n| file | op | channels | window columns | window values | kernel values | operand type "
           "| ggml call |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
}

/* One conv case: ggml's window, conv and tail, and the three sections of the case written to `out`.
 * `state_values` is `conv_state_elements` f32 and `token_values` `conv_head_channels` of them. The
 * case's values are handed back in `got` so the caller can compare two cases. */
static int write_conv_case(FILE * out, uint32_t case_index, const float * kernel_values,
                           const float * state_values, const float * token_values,
                           const uint8_t * work, size_t work_capacity, struct conv_case * got) {
    if (compute_conv_case(kernel_values, state_values, token_values, work, work_capacity, got)) {
        return 1;
    }
    for (uint32_t index = 0; index < conv_head_channels; ++index) {
        if (!isfinite(got->output[index])) {
            fprintf(stderr, "the conv case %" PRIu32 " wrote a non-finite output value\n",
                    case_index);
            return 1;
        }
    }
    if (write_u32(out, conv_op_id) || write_u32(out, conv_window_elements) ||
        write_u32(out, conv_window_elements) || write_u32(out, conv_head_channels) ||
        fwrite(got->window, sizeof(float), conv_window_elements, out) != conv_window_elements ||
        fwrite(kernel_values, sizeof(float), conv_window_elements, out) != conv_window_elements ||
        fwrite(got->output, sizeof(float), conv_head_channels, out) != conv_head_channels) {
        fprintf(stderr, "writing the conv case %" PRIu32 " failed\n", case_index);
        return 1;
    }
    printf("| conv1d.bin | ssm_conv | `%" PRIu32 "` | `%" PRIu32 "` | `%" PRIu32 "` | `%" PRIu32
           "` | `f32` | `ggml_ssm_conv` (ggml/src/ggml.c:5659-5683, ggml/src/ggml-cpu/ops.cpp:9703-"
           "9754)"
           " |\n", conv_head_channels, conv_kernel_taps, conv_window_elements,
           conv_window_elements);
    return 0;
}

/* The conv file: the first head's window, cleared or drawn, convolved by the model's own kernel. */
static int write_conv_file(const char * out_dir, struct gguf_context * const * contexts,
                           FILE * const * shards, uint32_t shards_given, const char * architecture,
                           uint8_t * work, size_t work_capacity) {
    struct conv_parameters conv;
    int found = 0;
    for (uint32_t index = 0; index < shards_given && !found; ++index) {
        found = read_conv_parameters(contexts[index], architecture, &conv) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the conv metadata of the architecture `%s`\n",
                architecture);
        return 1;
    }
    static float kernel[conv_channels_full * conv_kernel_taps]; // the model's whole conv kernel
    int kernel_found = 0;
    for (uint32_t index = 0; index < shards_given && !kernel_found; ++index) {
        kernel_found = read_conv_kernel(contexts[index], shards[index], kernel,
                                        conv_channels_full * conv_kernel_taps) == 0;
    }
    if (!kernel_found) {
        fprintf(stderr, "no shard holds the f32 tensor %s of %u x %u\n", conv_kernel_tensor,
                conv_kernel_taps, conv_channels_full);
        return 1;
    }
    char file_name[512];
    if (snprintf(file_name, sizeof file_name, "%s/conv1d.bin", out_dir) >=
        (int) sizeof file_name) {
        fprintf(stderr, "output path for conv1d.bin is too long\n");
        return 1;
    }
    FILE * out = fopen(file_name, "wb");
    if (out == NULL) {
        fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
        return 1;
    }
    print_conv_readme(&conv, architecture);

    /* The two cases: one token after a zero state, and one token after three earlier columns drawn
     * from the stream. The zero state of the first case is also what makes its output the product
     * of its token and the kernel's last tap, which is how the tap order - and with it the fact
     * that the conv reads back from the token and never forward - is read off the bytes. */
    static float state_zero[conv_state_elements]; // the state a sequence starts with
    static float state_drawn[conv_state_elements];
    static float token_first[conv_head_channels];
    static float token_second[conv_head_channels];
    memset(state_zero, 0, sizeof state_zero);
    rng_seed_stream(rng_seed + conv_stream_base);
    rng_fill(token_first, conv_head_channels, conv_scale);
    rng_seed_stream(rng_seed + conv_stream_base + 1u);
    rng_fill(state_drawn, conv_state_elements, conv_scale);
    rng_fill(token_second, conv_head_channels, conv_scale);

    struct conv_case first;
    struct conv_case second;
    int failed = write_conv_case(out, 0u, kernel, state_zero, token_first, work, work_capacity,
                                 &first);
    if (!failed) {
        failed = write_conv_case(out, 1u, kernel, state_drawn, token_second, work, work_capacity,
                                 &second);
    }
    /* The two cases differ only in their state, and their outputs differ: the zero state of the
     * first case contributes nothing to the dot, so a file whose two output sections were equal
     * would be a file whose state never reached the conv. */
    if (!failed) {
        assert(!same_values(first.output, second.output, conv_head_channels));
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
        failed = 1;
    }
    return failed;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s OUT_DIR SHARD...\n", argv[0]);
        return 1;
    }
    const char * out_dir = argv[1];
    const uint32_t shard_count = (uint32_t) (argc - 2);
    if (shard_count > shard_count_max) {
        fprintf(stderr, "%u shards given, at most %u are supported\n", shard_count,
                shard_count_max);
        return 1;
    }
    assert(sizeof(float) == 4); // the framing writes four bytes per value
    assert(case_count == 7);    // one RMSNorm case, five matvec cases, one SwiGLU case
    assert(matvec_format_count == 5);

    /* ggml reads each shard's header; the tensor bytes are read with plain seeks afterwards. */
    struct gguf_context * contexts[shard_count_max];
    FILE * shards[shard_count_max];
    uint32_t opened = 0;
    for (uint32_t index = 0; index < shard_count; ++index) {
        shards[index] = fopen(argv[2 + index], "rb");
        if (shards[index] == NULL) {
            fprintf(stderr, "open %s: %s\n", argv[2 + index], strerror(errno));
            return 1;
        }
        opened = index + 1;
        const struct gguf_init_params params = { .no_alloc = true, .ctx = NULL };
        contexts[index] = gguf_init_from_file(argv[2 + index], params);
        if (contexts[index] == NULL) {
            fprintf(stderr, "gguf_init_from_file failed for %s\n", argv[2 + index]);
            return 1;
        }
    }

    /* The epsilon of the model, from the metadata of the shard that carries it. */
    float eps = 0.0f;
    int eps_found = 0;
    for (uint32_t index = 0; index < shard_count && !eps_found; ++index) {
        const int64_t key_id = gguf_find_key(contexts[index], epsilon_key);
        if (key_id >= 0) {
            eps = gguf_get_val_f32(contexts[index], key_id);
            eps_found = 1;
        }
    }
    if (!eps_found) {
        fprintf(stderr, "no shard carries the metadata key %s\n", epsilon_key);
        return 1;
    }
    assert(eps > 0.0f);

    /* The two vector widths, from the metadata of the shard that names an architecture. Reading
     * them here is the only way a model narrower than these arrays can be refused instead of
     * quietly producing a case whose header lies about its shape. */
    char architecture[128] = { 0 };
    char model_name[128] = { 0 };
    uint32_t embedding_length = 0;
    uint32_t expert_length = 0;
    int widths_found = 0;
    for (uint32_t index = 0; index < shard_count && !widths_found; ++index) {
        widths_found = read_widths(contexts[index], architecture, sizeof architecture,
                                   &embedding_length, &expert_length);
        if (!widths_found) {
            continue;
        }
        const int64_t name_id = gguf_find_key(contexts[index], model_name_key);
        if (name_id >= 0 && gguf_get_kv_type(contexts[index], name_id) == GGUF_TYPE_STRING) {
            snprintf(model_name, sizeof model_name, "%s", gguf_get_val_str(contexts[index], name_id));
        }
    }
    if (!widths_found) {
        fprintf(stderr, "no shard carries a `<architecture>.embedding_length` of %u and a "
                        "`<architecture>.expert_feed_forward_length` of %u\n",
                hidden_size, expert_size);
        return 1;
    }
    assert(embedding_length == hidden_size); // the widths the case table and the arrays use
    assert(expert_length == expert_size);

    struct tensor_ref refs[case_count];
    memset(refs, 0, sizeof refs);
    for (uint32_t case_index = 0; case_index < case_count; ++case_index) {
        if (cases[case_index].tensor == NULL) {
            continue;
        }
        for (uint32_t index = 0; index < shard_count && !refs[case_index].found; ++index) {
            if (find_tensor(contexts[index], cases[case_index].tensor, cases[case_index].type,
                            &refs[case_index])) {
                return 1;
            }
            if (refs[case_index].found) {
                refs[case_index].shard_index = index;
            }
        }
        if (!refs[case_index].found) {
            fprintf(stderr, "no tensor named '%s' in the shards given\n", cases[case_index].tensor);
            return 1;
        }
    }

    static uint8_t blocks[operand_a_bytes_max];   // operand a, as the model stores it
    static float floats[operand_elements_max];    // operand a dequantized, one row at a time
    static float weight[operand_elements_max];    // operand a of a case that writes its own
    static float input[hidden_size];              // operand b of one case
    static float got[operand_elements_max];       // ggml's output values
    static float exact[matvec_rows];              // the exact dots of one matvec case
    static uint8_t context_buffer[context_bytes]; // the ggml context of one case
    static uint8_t work_buffer[work_bytes];       // the work buffer of one graph compute

    double difference[case_count]; // -1.0 for a case that is not a matvec case
    for (uint32_t case_index = 0; case_index < case_count; ++case_index) {
        difference[case_index] = -1.0;
    }

    FILE * out = NULL;
    const char * open_stem = NULL;
    int failed = 0;

    for (uint32_t case_index = 0; case_index < case_count && !failed; ++case_index) {
        const struct case_spec * spec = &cases[case_index];
        if (open_stem == NULL || strcmp(open_stem, spec->stem) != 0) {
            if (out != NULL && fclose(out) != 0) {
                fprintf(stderr, "close %s: %s\n", spec->stem, strerror(errno));
                failed = 1;
                break;
            }
            char file_name[512];
            if (snprintf(file_name, sizeof file_name, "%s/%s.bin", out_dir, spec->stem) >=
                (int) sizeof file_name) {
                fprintf(stderr, "output path for %s is too long\n", spec->stem);
                failed = 1;
                break;
            }
            out = fopen(file_name, "wb");
            if (out == NULL) {
                fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
                failed = 1;
                break;
            }
            open_stem = spec->stem;
        }

        /* operand a: the model's own bytes for a real tensor, drawn here for the SwiGLU case. */
        const uint64_t a_elements = (uint64_t) spec->vector_elements * spec->row_count;
        const size_t a_bytes = ggml_row_size(spec->type, (int64_t) a_elements);
        assert(a_bytes <= sizeof blocks);
        const char * a_source = "written here, not read from the model";
        if (spec->tensor != NULL) {
            const struct tensor_ref * ref = &refs[case_index];
            const struct gguf_context * ctx = contexts[ref->shard_index];
            const off_t file_offset = (off_t)(gguf_get_data_offset(ctx) +
                                              gguf_get_tensor_offset(ctx, ref->tensor_id));
            if (fseeko(shards[ref->shard_index], file_offset, SEEK_SET) != 0 ||
                fread(blocks, a_bytes, 1, shards[ref->shard_index]) != 1) {
                fprintf(stderr, "reading %" PRIu64 " bytes of tensor '%s' failed\n", a_elements,
                        spec->tensor);
                failed = 1;
                break;
            }
            a_source = spec->tensor;
        } else {
            rng_seed_stream(rng_seed + case_index);
            rng_fill(weight, (uint32_t) a_elements, scale_large);
            memcpy(blocks, weight, a_bytes);
        }

        /* operand b, drawn here for every case: the vector RMSNorm normalizes, the input vector of
         * a matvec case, and the up vector of the SwiGLU case. RMSNorm's vector is drawn around
         * 1e3 so that its sum of squares in f32 loses precision, which is what makes the op's own
         * accumulation the thing being measured. */
        rng_seed_stream(rng_seed + case_index + case_count);
        rng_fill(input, spec->vector_elements,
                 spec->op == OP_MATVEC ? scale_unit : scale_large);

        /* What ggml's result tensor holds, and what the case's output section holds: for a
         * matvec case the exact dots follow ggml's row, for the other two ops there is nothing
         * else to write. */
        const uint32_t ggml_values = spec->op == OP_MATVEC ? spec->row_count : spec->vector_elements;
        const uint32_t exact_count = spec->op == OP_MATVEC ? spec->row_count : 0u;
        const uint32_t output_values = ggml_values + exact_count;

        struct ggml_context * ctx = NULL;
        {
            struct ggml_init_params params = {
                .mem_buffer = context_buffer,
                .mem_size = sizeof context_buffer,
                .no_alloc = false,
            };
            ctx = ggml_init(params);
        }
        if (ctx == NULL) {
            fprintf(stderr, "ggml_init failed\n");
            failed = 1;
            break;
        }
        struct ggml_tensor * a = tensor_of_blocks(ctx, spec->type, spec->vector_elements,
                                                  spec->row_count);
        struct ggml_tensor * b = tensor_of_floats(ctx, spec->vector_elements);
        memcpy(a->data, blocks, a_bytes);
        memcpy(b->data, input, (size_t) spec->vector_elements * sizeof(float));

        struct ggml_tensor * result = NULL;
        switch (spec->op) {
            case OP_RMS_NORM: result = graph_rms_norm(ctx, a, b, eps); break;
            case OP_MATVEC:   result = graph_matvec(ctx, a, b); break;
            case OP_SWIGLU:   result = graph_swiglu(ctx, a, b); break;
        }
        float * values = NULL;
        if (result == NULL || compute_graph(ctx, result, work_buffer, sizeof work_buffer,
                                            &values)) {
            ggml_free(ctx);
            failed = 1;
            break;
        }
        /* ggml wrote `ggml_values` f32, no more and no less: a case whose result tensor holds a
         * different number of elements would write a section the framing does not describe. */
        assert((uint64_t) ggml_nelements(result) == ggml_values);
        memcpy(got, values, (size_t) ggml_values * sizeof(float));
        ggml_free(ctx);

        if (spec->op == OP_MATVEC) {
            exact_dots(blocks, spec->type, spec->row_count, spec->vector_elements, input, exact,
                       floats);
            /* The two arrays differ: ggml's matvec quantizes the input vector to the format's
             * `vec_dot_type` before it dots, and the exact array does not. A run that wrote the
             * same array twice would leave the README's difference column meaningless. */
            assert(!same_values(got, exact, exact_count));
        }
        for (uint32_t value = 0; value < output_values; ++value) {
            /* Every output is a number: an op that overflowed or divided by zero would write a
             * NaN or an infinity, and a golden the reference ops are measured against has to be a
             * value a Zig implementation can be expected to reach. */
            const float written = value < ggml_values ? got[value] : exact[value - ggml_values];
            if (!isfinite(written)) {
                fprintf(stderr, "case %u wrote a non-finite output value\n", case_index);
                failed = 1;
                break;
            }
        }
        if (failed) {
            break;
        }

        if (write_u32(out, (uint32_t) spec->type) || write_u32(out, spec->vector_elements) ||
            write_u32(out, spec->row_count) || write_u32(out, output_values) ||
            fwrite(blocks, a_bytes, 1, out) != 1 ||
            fwrite(input, sizeof(float), spec->vector_elements, out) != spec->vector_elements ||
            fwrite(got, sizeof(float), ggml_values, out) != ggml_values ||
            fwrite(exact, sizeof(float), exact_count, out) != exact_count) {
            fprintf(stderr, "writing the case of %s failed\n", spec->stem);
            failed = 1;
            break;
        }

        printf("| %s.bin | %s | `%s` | [0, %" PRIu64 ") | `%" PRIu32 "` | `%" PRIu32 "` | "
               "`%s` | `%s` |\n", spec->stem, op_name(spec->op), a_source, a_elements,
               spec->vector_elements, spec->row_count, ggml_type_name(spec->type),
               ggml_call(spec->op));
        difference[case_index] = spec->op == OP_MATVEC
                                    ? largest_relative_difference(got, exact, exact_count) : -1.0;
    }

    if (!failed) {
        printf("\n## Model metadata and inputs\n\n"
               "Epsilon: `%.9g`, the f32 held by the metadata key `%s` of the shard that carries "
               "it.\n\n"
               "Widths: `%s.embedding_length` is `%u` and `%s.expert_feed_forward_length` is `%u`, "
               "the two\nwidths every case header declares, under the architecture that "
               "`general.architecture` names (`%s`),\nfor the model `general.name` names (`%s`). A "
               "shard whose metadata gives other widths is refused.\n\n"
               "Seed: `0x%016" PRIX64 "` (the `rng_seed` constant of `tests/golden/gen/ops.c`).\n\n"
               "Every vector this file writes is drawn from a splitmix64 stream seeded with\n"
               "`rng_seed + case_index` for operand a of the SwiGLU case and `rng_seed +\n"
               "case_index + case_count` for operand b, where `case_index` is the 0-based row of\n"
               "the case table above; each value is uniform in `(-scale, scale)`. The scale is %g\n"
               "for the vector RMSNorm normalizes and for the two SwiGLU vectors, and %g for a\n"
               "matvec input vector. The vector RMSNorm normalizes is drawn around 1e3 so that its\n"
               "sum of squares in f32 loses precision, which is what makes the op's own\n"
               "accumulation the thing the golden measures.\n\n"
               "## Matvec accuracy\n\n"
               "ggml's matvec quantizes the input vector to the format's `vec_dot_type` (the field\n"
               "of `ggml_get_type_traits_cpu`) before it dots, so its row is not the exact dot of\n"
               "the dequantized row. One line per matvec format, the difference over that case's "
               "%d rows;\nit is the size of the error M2's matvec tolerance has to cover.\n\n"
               "| file | format | rows | input elements | `vec_dot_type` | "
               "largest relative difference |\n"
               "| --- | --- | --- | --- | --- | --- |\n",
               (double) eps, epsilon_key, architecture, embedding_length, architecture,
               expert_length, architecture, model_name, (uint64_t) rng_seed, scale_large,
               scale_unit, (int) matvec_rows);
        for (uint32_t case_index = 0; case_index < case_count; ++case_index) {
            if (difference[case_index] < 0.0) {
                continue;
            }
            const struct case_spec * spec = &cases[case_index];
            const enum ggml_type vec_dot = ggml_get_type_traits_cpu(spec->type)->vec_dot_type;
            printf("| %s.bin | %s | `%" PRIu32 "` | `%" PRIu32 "` | %s | `%.6g` |\n", spec->stem,
                   ggml_type_name(spec->type), spec->row_count, spec->vector_elements,
                   ggml_type_name(vec_dot), difference[case_index]);
        }
    }

    /* The rope case, in the second framing: its own file, its own header, and its parameters from
     * the metadata of the shard that carries them. */
    if (!failed && write_mrope_file(out_dir, contexts, shard_count, architecture, work_buffer,
                                    sizeof work_buffer) != 0) {
        failed = 1;
    }

    /* The MoE router golden: the top-k gating of one token, in the second framing, in its own
     * file. Its logits come from the model's whole router weight tensor and from a crafted
     * ladder; the gating itself is ggml's. */
    if (!failed && write_router_file(out_dir, contexts, shards, shard_count, architecture,
                                     work_buffer, sizeof work_buffer) != 0) {
        failed = 1;
    }

    /* The DeltaNet causal conv1d golden: one head of the depthwise conv of the recurrent path, in
     * the second framing, in its own file. Its kernel comes from the model and its window is built
     * by ggml's own concat of the state columns and the token's column. */
    if (!failed && write_conv_file(out_dir, contexts, shards, shard_count, architecture,
                                   work_buffer, sizeof work_buffer) != 0) {
        failed = 1;
    }

    if (out != NULL && fclose(out) != 0 && !failed) {
        fprintf(stderr, "close the last output file: %s\n", strerror(errno));
        failed = 1;
    }
    for (uint32_t index = 0; index < opened; ++index) {
        if (contexts[index] != NULL) {
            gguf_free(contexts[index]);
        }
        fclose(shards[index]);
    }
    return failed;
}
