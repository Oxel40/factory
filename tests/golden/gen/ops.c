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
           "src/models/qwen4exp.cpp:823)\n", rope->n_rot, architecture);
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

static int same_values(const float * left, const float * right, uint32_t count) {
    return memcmp(left, right, (size_t) count * sizeof(float)) == 0;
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
