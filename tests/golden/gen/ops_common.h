/* The part of the CPU op golden generator that every op's generator shares: the shards of the
 * model file, the metadata read out of them, the splitmix64 the operands are drawn from, the ggml
 * graph run, and the README block that records the run.
 *
 * Six programs include this header, one per op of tests/golden/ops/: rms_norm.c, matvec.c,
 * swiglu.c, mrope.c, router.c and conv1d.c. Each is one translation unit and every function here
 * is static, so a program gets a copy of only the functions it calls, and no two programs run at
 * the same time. run.sh compiles each with the same pinned flags and links the same ggml objects,
 * which is what keeps the bytes a program writes the bytes that one program wrote before the
 * split.
 *
 * Every f32 value a program writes comes out of ggml: each case is built as a small ggml graph and
 * computed on one thread by `ggml_graph_plan` and `ggml_graph_compute` (ggml-cpu.h), which run
 * ggml's own CPU implementations of the ops (ggml/src/ggml-cpu/ops.cpp). The graph is built with
 * the op builders of ggml.h and run by `ggml_build_forward_expand` (ggml.h), so the arithmetic is
 * ggml's, compiled with the same flags as the dequantizers of `dequant.c`.
 *
 * The one value not made by ggml is a matvec case's second output array: each row is dequantized
 * with `ggml_get_type_traits(type)->to_float` (ggml-quants.c) and then dotted with the input
 * vector in `double`. That `double` accumulation is the only arithmetic in this directory behind a
 * value it writes; everything else it computes is offsets and byte counts, and those come from
 * ggml too (`ggml_row_size`, `ggml_blck_size`, `ggml_nelements`). The pair is what sets M2's
 * matvec tolerance: ggml's own matvec quantizes the input vector to the format's `vec_dot_type`
 * first, so it is not the exact dot product, and the README prints the largest relative
 * difference between the two arrays for every format.
 *
 * Usage of each program: OP OUT_DIR SHARD...
 *
 * One output file per op, `<op>.bin`, holding its cases back to back, little-endian, no padding.
 * The three files of the first framing (`rms_norm.bin`, `matvec.bin` and `swiglu.bin`) hold cases
 * of the framing `run_first_framing` below writes; `mrope.bin`, `router.bin` and `conv1d.bin` hold
 * the second framing, and the program of each of those ops writes its own cases in its own file.
 *
 *   u32 type_id          the ggml/GGUF type id of operand a (0, F32, for RMSNorm and SwiGLU)
 *   u32 vector_elements  elements of operand b, and of one row of operand a
 *   u32 row_count        rows of operand a (1 for RMSNorm and SwiGLU, 16 for a matvec case)
 *   u32 output_values    f32 values in the output section
 *   u32 vec_dot_type_id  the `vec_dot_type` of `ggml_get_type_traits_cpu(type_id)`, the type ggml
 *                        quantizes operand b to before it dots it with a row of operand a
 *   operand a             `ggml_row_size(type_id, vector_elements * row_count)` bytes: for a
 *                         matvec case the model's own block bytes of the `vector_elements *
 *                         row_count` elements starting at element 0 of the named tensor, framed as
 *                         `row_count` rows of `vector_elements`; for RMSNorm the norm weight, for
 *                         SwiGLU the gate vector, both f32
 *   operand b             `vector_elements` f32: the vector RMSNorm normalizes, the input vector
 *                         of a matvec case, and the up vector of the SwiGLU case, all f32
 *   vec_dot              `ggml_row_size(vec_dot_type_id, vector_elements)` bytes: operand b as
 *                        `from_float` of that type writes it, the bytes ggml dots operand a with.
 *                        F32 is its own `vec_dot_type`, so for an F32 case this section is operand
 *                        b again
 *   output               `output_values` f32: ggml's result, and for a matvec case a second
 *                         array of `row_count` exact dot products after ggml's `row_count`
 *
 * Each program's README rows go to stdout; run.sh runs the programs in the order the README reads
 * and appends what they print. */
#ifndef OPS_COMMON_H
#define OPS_COMMON_H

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
#define matvec_format_count  13u /* the formats the model's tensors use, one matvec case each */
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


/* One row of a first-framing case table. `op` says which graph to build and names the file's
 * section sizes; `stem` is the output file's name without its extension; `tensor` names the model
 * tensor whose block bytes operand a is, or NULL when this program writes operand a itself; `type`
 * is its ggml type; and `vector_elements` and `row_count` are the two header fields the Zig side
 * reads back. */
struct case_spec {
    enum op op;
    const char * stem;
    const char * tensor;
    enum ggml_type type;
    uint32_t vector_elements;
    uint32_t row_count;
    /* The row's number in the first framing's table of `first_framing_row_count` rows. It is a
     * byte-level fact: operand a of a case is drawn from `rng_seed + case_index` - only the
     * SwiGLU row draws operand a, every other row reads the model's own bytes - and operand b from
     * `rng_seed + vector_stream`, so a row given another number here writes other operands, and
     * other outputs, to its file. */
    uint32_t case_index;
    /* The stream operand b is drawn from: `matvec_vector_stream` for the 13 matvec rows, and one
     * stream each for the RMSNorm and the SwiGLU row, every one inside the range that
     * `run_first_framing` checks below. */
    uint32_t vector_stream;
};

/* The seed layout of the drawn operands under `tests/golden/ops/`: a first-framing case draws its
 * operand a from `rng_seed + case_index` and its operand b from the `vector_stream` of its row, and
 * the second framing's streams start after the first framing's (`rope_stream_base`, `router_stream`
 * and `conv_stream_base` below are `2u * first_framing_case_count + k`). The 7 is frozen at the rows
 * generated first: raising it moves every one of those second-framing streams and regenerates the
 * seven files that read them, which is why the 13 matvec cases share one `vector_stream` rather than
 * each taking one. A row renumbered here moves an op's operands to another draw. */
#define first_framing_case_count 7u
/* Rows of the first framing's case table, held now by three programs: one RMSNorm case, one matvec
 * case per format of `matvec_format_count`, and one SwiGLU case. Units: cases. */
#define first_framing_row_count (1u + matvec_format_count + 1u)

/* The three `vector_stream` values those tables hold, named here so that the README's seed
 * paragraph prints the numbers the case tables write and the two cannot drift apart. The RMSNorm
 * row takes the base stream, every matvec row shares the next one - the 13 formats are all dotted
 * with the same input vector - and the SwiGLU row takes the last stream before the second framing
 * begins. A row given another stream draws another operand b, and another file. */
#define rms_norm_vector_stream first_framing_case_count             /* 7u */
#define matvec_vector_stream   (first_framing_case_count + 1u)      /* 8u */
#define swiglu_vector_stream   (2u * first_framing_case_count - 1u) /* 13u */

/* operand b at its widest after quantization: F32 is its own `vec_dot_type` at four bytes an
 * element, and the other `vec_dot_type`s of the 13 formats cost less per element (F16 and BF16 two bytes an
 * element, Q8_0 and Q8_K under 1.2). Units: bytes. */
#define vec_dot_bytes_max (4u * hidden_size)
/* The largest operand a of any case: 16 rows of 2560 F32 elements, 163 840 bytes, F32 being the
 * widest of the 13 formats. A row of 2560 elements dequantizes to 10 240 bytes of f32 at most. The
 * bounds are here so the reads and the dequantization below have somewhere to go before they are
 * asked for. */
#define operand_a_bytes_max (4u * hidden_size * matvec_rows) /* bytes */
#define operand_elements_max (hidden_size * matvec_rows) /* elements of operand a of one case */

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


/* Matvec: ggml's `ggml_mul_mat` (ggml.h, GGML_OP_MUL_MAT, computed by
 * `ggml_compute_forward_mul_mat` of ggml/src/ggml-cpu/ggml-cpu.c, which reaches the format's
 * `ggml_vec_dot_*` through `ggml_get_type_traits_cpu(type)->vec_dot`). Operand a is the weight of
 * `row_count` rows and operand b the f32 input vector. */
static struct ggml_tensor * graph_matvec(struct ggml_context * ctx, struct ggml_tensor * a,
                                         struct ggml_tensor * b) {
    return ggml_mul_mat(ctx, a, b);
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


/* The model, as one run holds it: ggml read each shard's header, and the tensor bytes are read
 * with plain seeks on the matching `file` afterwards. Two arrays rather than an array of pairs
 * because the three second-framing writers take the two arrays as they are. */
struct model {
    struct gguf_context * gguf[shard_count_max]; /* each shard's header and key-value pairs */
    FILE * file[shard_count_max];                /* the same shards, open for their tensor bytes */
    uint32_t shard_count;      /* shards named on the command line */
    uint32_t opened;           /* shards opened so far; model_close closes exactly these */
    char architecture[128];    /* `general.architecture`, the prefix of the metadata keys */
    char model_name[128];      /* `general.name`; empty when no shard carries the key */
    uint32_t embedding_length; /* elements of one RMSNorm vector and of one matvec row */
    uint32_t expert_length;    /* elements of one SwiGLU vector */
    float epsilon;             /* the RMSNorm epsilon the model's metadata gives */
    const char * out_dir;      /* where the .bin files of this run go */
};

/* The shards of `argv`, the epsilon, the two widths and the model name. `argv` is
 * `OUT_DIR SHARD...`, after any flag the program parsed for itself. Returns 0 with `model` filled,
 * -1 with the reason on stderr: too many shards, a shard that will not open, a model with no
 * epsilon key, or a model whose widths are not the two the case tables and the buffers are sized
 * for. Nothing is closed here on the failure path: the caller calls model_close, which closes the
 * `opened` prefix, which is why the shard loop records how far it got. */
static int model_open(struct model * model, int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s OUT_DIR SHARD...\n", argv[0]);
        return -1;
    }
    model->out_dir = argv[1];
    model->shard_count = (uint32_t) (argc - 2);
    model->opened = 0;
    if (model->shard_count > shard_count_max) {
        fprintf(stderr, "%u shards given, at most %u are supported\n", model->shard_count,
                shard_count_max);
        return -1;
    }
    assert(sizeof(float) == 4); // the framing writes four bytes per value

    for (uint32_t index = 0; index < model->shard_count; ++index) {
        model->file[index] = fopen(argv[2 + index], "rb");
        if (model->file[index] == NULL) {
            fprintf(stderr, "open %s: %s\n", argv[2 + index], strerror(errno));
            return -1;
        }
        model->opened = index + 1;
        const struct gguf_init_params params = { .no_alloc = true, .ctx = NULL };
        model->gguf[index] = gguf_init_from_file(argv[2 + index], params);
        if (model->gguf[index] == NULL) {
            fprintf(stderr, "gguf_init_from_file failed for %s\n", argv[2 + index]);
            return -1;
        }
    }

    /* The epsilon of the model, from the metadata of the shard that carries it. */
    model->epsilon = 0.0f;
    int eps_found = 0;
    for (uint32_t index = 0; index < model->shard_count && !eps_found; ++index) {
        const int64_t key_id = gguf_find_key(model->gguf[index], epsilon_key);
        if (key_id >= 0) {
            model->epsilon = gguf_get_val_f32(model->gguf[index], key_id);
            eps_found = 1;
        }
    }
    if (!eps_found) {
        fprintf(stderr, "no shard carries the metadata key %s\n", epsilon_key);
        return -1;
    }
    assert(model->epsilon > 0.0f);

    /* The two vector widths, from the metadata of the shard that names an architecture. Reading
     * them here is the only way a model narrower than these arrays can be refused instead of
     * quietly producing a case whose header lies about its shape. */
    memset(model->architecture, 0, sizeof model->architecture);
    memset(model->model_name, 0, sizeof model->model_name);
    model->embedding_length = 0;
    model->expert_length = 0;
    int widths_found = 0;
    for (uint32_t index = 0; index < model->shard_count && !widths_found; ++index) {
        widths_found = read_widths(model->gguf[index], model->architecture,
                                   sizeof model->architecture, &model->embedding_length,
                                   &model->expert_length);
        if (!widths_found) {
            continue;
        }
        const int64_t name_id = gguf_find_key(model->gguf[index], model_name_key);
        if (name_id >= 0 &&
            gguf_get_kv_type(model->gguf[index], name_id) == GGUF_TYPE_STRING) {
            snprintf(model->model_name, sizeof model->model_name, "%s",
                     gguf_get_val_str(model->gguf[index], name_id));
        }
    }
    if (!widths_found) {
        fprintf(stderr, "no shard carries a `<architecture>.embedding_length` of %u and a "
                        "`<architecture>.expert_feed_forward_length` of %u\n",
                hidden_size, expert_size);
        return -1;
    }
    assert(model->embedding_length == hidden_size); // the widths the case tables and buffers use
    assert(model->expert_length == expert_size);
    assert(model->opened == model->shard_count); // every shard counted here was opened
    return 0;
}

/* The shards model_open opened, closed. */
static void model_close(struct model * model) {
    for (uint32_t index = 0; index < model->opened; ++index) {
        if (model->gguf[index] != NULL) {
            gguf_free(model->gguf[index]);
        }
        fclose(model->file[index]);
    }
    model->opened = 0;
}

/* The buffers of one case of the first framing, one case at a time. Operand a of the widest case
 * the case tables hold sets the size: 16 rows of 2560 elements of the widest of those formats. */
static uint8_t blocks[operand_a_bytes_max];   // operand a, as the model stores it
static float floats[operand_elements_max];    // operand a dequantized, one row at a time
static float weight[operand_elements_max];    // operand a of a case that writes its own
static float input[hidden_size];              // operand b of one case
static float got[operand_elements_max];       // ggml's output values
static float exact[matvec_rows];              // the exact dots of one matvec case
static uint8_t vec_blocks[vec_dot_bytes_max]; // operand b, quantized to the case's vec_dot_type
static uint8_t context_buffer[context_bytes]; // the ggml context of one case
static uint8_t work_buffer[work_bytes];       // the work buffer of one graph compute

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


/* The second matvec output: each row dequantized with ggml's own `to_float` and dotted with the
 * input in `double`. This is the only arithmetic in this file behind a value it writes; see the
 * note at the top. `scratch` holds one row of dequantized f32, `blocks` the case's operand a. */
static void exact_dots(const uint8_t * blocks, enum ggml_type type, uint32_t rows,
                       uint32_t vector_elements, const float * x, float * out, float * scratch) {
    assert(rows >= 1);
    assert(vector_elements >= 1);
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    /* F32 is the one format ggml gives no `to_float` for -- an F32 to f32 conversion is a byte
     * copy, as in the samples of `dequant.c` -- so its row is the block bytes themselves. */
    assert((traits->to_float != NULL) || type == GGML_TYPE_F32);
    const size_t row_bytes = ggml_row_size(type, (int64_t) vector_elements);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint8_t * row_start = blocks + (size_t) row * row_bytes;
        if (traits->to_float != NULL) {
            traits->to_float(row_start, scratch, (int64_t) vector_elements);
        } else {
            memcpy(scratch, row_start, (size_t) vector_elements * sizeof(float));
        }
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

/* operand b as ggml holds it before the dot: `from_float` of the `vec_dot_type`, the same
 * `type_traits_cpu[vec_dot_type].from_float` call that `ggml_mul_mat` of `ggml-cpu.c` makes of
 * operand b. The bytes it writes are a section of the case, so the dot ggml made is reproducible
 * from the file. */
static void quantize_input(const float * x, enum ggml_type vec_dot_type, uint32_t vector_elements,
                           uint8_t * out) {
    const struct ggml_type_traits_cpu * cpu = ggml_get_type_traits_cpu(vec_dot_type);
    assert(cpu->from_float != NULL); // a type ggml cannot dot has no bytes to write
    assert(ggml_row_size(vec_dot_type, (int64_t) vector_elements) <= vec_dot_bytes_max);
    cpu->from_float(x, out, (int64_t) vector_elements);
}


/* The op's node, built on the two operand tensors the framing driver made. `epsilon` is the
 * model's RMSNorm epsilon, the third parameter of `ggml_rms_norm`; an op that takes no epsilon
 * ignores the parameter. */
typedef struct ggml_tensor * (*graph_fn)(struct ggml_context * ctx, struct ggml_tensor * a,
                                         struct ggml_tensor * b, float epsilon);

/* Run every case of one program's table and write its one `.bin` file in the first framing, the
 * framing of the three case-framing files.
 *
 *   cases, case_total  the program's own case table. Its rows share one `stem`, so one program
 *                      writes one file, and each row carries the `case_index` and `vector_stream`
 *                      that number the rng streams its two operands are drawn from.
 *   rows               non-zero writes the `.bin` of the program's `stem` and prints the README's
 *                      case-table row for every case; zero writes neither. run.sh runs the three
 *                      first-framing programs in the order the README's table reads, and it runs
 *                      the matvec program a second time with `--accuracy`, which is the run with
 *                      rows 0: it computes the same cases from the same streams for their
 *                      differences and leaves the matvec.bin the first matvec run wrote alone.
 *   difference         NULL for an op that reports no accuracy, else a caller-owned array of
 *                      `case_total` doubles: the largest relative difference between ggml's output
 *                      and the exact dots of each matvec case, and -1.0 for a case that is not a
 *                      matvec case.
 *   graph              the op's node builder.
 *
 * Returns 0 when every case was written, 1 when a case was refused or a write failed; the reason
 * goes to stderr. */
static int run_first_framing(struct model * model, const struct case_spec * cases,
                             uint32_t case_total, int rows, double * difference, graph_fn graph) {
    assert(case_total >= 1u && case_total <= first_framing_row_count);
    assert((difference != NULL) == (cases[0].op == OP_MATVEC)); // only matvec reports differences
    for (uint32_t slot = 1; slot < case_total; ++slot) {
        assert(strcmp(cases[slot].stem, cases[0].stem) == 0); // one program writes one file
    }
    for (uint32_t slot = 0; slot < case_total; ++slot) {
        assert(cases[slot].case_index < first_framing_row_count); // a row of that table
        assert(cases[slot].vector_stream >= first_framing_case_count &&
               cases[slot].vector_stream < 2u * first_framing_case_count); // operand b's own stream
    }
    if (difference != NULL) {
        for (uint32_t slot = 0; slot < case_total; ++slot) {
            difference[slot] = -1.0;
        }
    }

    /* The output file of this run: opened below by a run that writes cases, and closed at the end
     * of this function by that run and by no other. `file_name` names it. */
    char file_name[512];
    FILE * out = NULL;

    int failed = 0;
    struct tensor_ref refs[first_framing_row_count];
    memset(refs, 0, sizeof refs);
    for (uint32_t slot = 0; slot < case_total; ++slot) {
        if (cases[slot].tensor == NULL) {
            continue;
        }
        for (uint32_t index = 0; index < model->shard_count && !refs[slot].found; ++index) {
            if (find_tensor(model->gguf[index], cases[slot].tensor, cases[slot].type,
                            &refs[slot])) {
                return 1;
            }
            if (refs[slot].found) {
                refs[slot].shard_index = index;
            }
        }
        if (!refs[slot].found) {
            fprintf(stderr, "no tensor named '%s' in the shards given\n", cases[slot].tensor);
            return 1;
        }
    }

    /* The file is opened here, once every tensor the case tables name has been resolved, and only
     * for a run that writes cases: `"wb"` truncates, so an open above the loop above would leave a
     * zero-byte `.bin` in the destination for a run that then refused a tensor name, and the
     * `--accuracy` run of the matvec program would open and write again the matvec.bin that the
     * first matvec run of the same run.sh had already written. */
    if (rows) {
        if (snprintf(file_name, sizeof file_name, "%s/%s.bin", model->out_dir, cases[0].stem) >=
            (int) sizeof file_name) {
            fprintf(stderr, "output path for %s is too long\n", cases[0].stem);
            return 1;
        }
        out = fopen(file_name, "wb");
        if (out == NULL) {
            fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
            return 1;
        }
    }

    for (uint32_t slot = 0; slot < case_total && !failed; ++slot) {
        const struct case_spec * spec = &cases[slot];

        /* operand a: the model's own bytes for a real tensor, drawn here for the SwiGLU case. */
        const uint64_t a_elements = (uint64_t) spec->vector_elements * spec->row_count;
        const size_t a_bytes = ggml_row_size(spec->type, (int64_t) a_elements);
        assert(a_bytes <= sizeof blocks);
        const char * a_source = "written here, not read from the model";
        if (spec->tensor != NULL) {
            const struct tensor_ref * ref = &refs[slot];
            const struct gguf_context * ctx = model->gguf[ref->shard_index];
            /* The read below takes `a_bytes` from the tensor's data offset: a tensor shorter than
             * the case would keep reading the bytes of the tensor that follows it. */
            if (gguf_get_tensor_size(ctx, ref->tensor_id) < (int64_t) a_bytes) {
                fprintf(stderr, "tensor '%s' holds %" PRId64 " bytes, the case reads %zu\n",
                        spec->tensor, gguf_get_tensor_size(ctx, ref->tensor_id), a_bytes);
                failed = 1;
                break;
            }
            const off_t file_offset = (off_t)(gguf_get_data_offset(ctx) +
                                              gguf_get_tensor_offset(ctx, ref->tensor_id));
            if (fseeko(model->file[ref->shard_index], file_offset, SEEK_SET) != 0 ||
                fread(blocks, a_bytes, 1, model->file[ref->shard_index]) != 1) {
                fprintf(stderr, "reading %" PRIu64 " bytes of tensor '%s' failed\n", a_elements,
                        spec->tensor);
                failed = 1;
                break;
            }
            a_source = spec->tensor;
        } else {
            rng_seed_stream(rng_seed + spec->case_index);
            rng_fill(weight, (uint32_t) a_elements, scale_large);
            memcpy(blocks, weight, a_bytes);
        }

        /* operand b, drawn here for every case: the vector RMSNorm normalizes, the input vector of
         * a matvec case, and the up vector of the SwiGLU case. RMSNorm's vector is drawn around
         * 1e3 so that its sum of squares in f32 loses precision, which is what makes the op's own
         * accumulation the thing being measured. */
        rng_seed_stream(rng_seed + spec->vector_stream); // operand b, from the stream its row names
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

        struct ggml_tensor * result = graph(ctx, a, b, model->epsilon);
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
                fprintf(stderr, "case %u wrote a non-finite output value\n", spec->case_index);
                failed = 1;
                break;
            }
        }
        if (failed) {
            break;
        }

        /* The case reaches the file and the README together: a run that opened no file writes
         * neither, and its case's only output is the difference stored below. */
        if (rows) {
            const enum ggml_type vec_dot_type = ggml_get_type_traits_cpu(spec->type)->vec_dot_type;
            const size_t vec_dot_bytes =
                ggml_row_size(vec_dot_type, (int64_t) spec->vector_elements);
            quantize_input(input, vec_dot_type, spec->vector_elements, vec_blocks);
            if (write_u32(out, (uint32_t) spec->type) || write_u32(out, spec->vector_elements) ||
                write_u32(out, spec->row_count) || write_u32(out, output_values) ||
                write_u32(out, (uint32_t) vec_dot_type) ||
                fwrite(blocks, a_bytes, 1, out) != 1 ||
                fwrite(input, sizeof(float), spec->vector_elements, out) != spec->vector_elements ||
                fwrite(vec_blocks, vec_dot_bytes, 1, out) != 1 ||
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
        }
        if (difference != NULL) {
            difference[slot] = spec->op == OP_MATVEC
                ? largest_relative_difference(got, exact, exact_count) : -1.0;
        }
    }

    if (out != NULL && fclose(out) != 0) {
        fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
        if (!failed) {
            failed = 1;
        }
    }
    return failed;
}

/* The README's metadata block and the prose and table header of the Matvec accuracy table: the
 * epsilon one RMSNorm case used, the two widths every case header declares, the model name, the
 * seed the operands come from and the scales. The rows themselves belong to the matvec program,
 * because only its run computes the differences they print. */
static void print_model_metadata(const struct model * model) {
        printf("\n## Model metadata and inputs\n\n"
               "Epsilon: `%.9g`, the f32 held by the metadata key `%s` of the shard that carries "
               "it.\n\n"
               "Widths: `%s.embedding_length` is `%u` and `%s.expert_feed_forward_length` is `%u`, "
               "the two\nwidths every case header declares, under the architecture that "
               "`general.architecture` names (`%s`),\nfor the model `general.name` names (`%s`). A "
               "shard whose metadata gives other widths is refused.\n\n"
               "Seed: `0x%016" PRIX64 "` (the `rng_seed` constant of `tests/golden/gen/ops.c`).\n\n"
               "Every operand the case table above writes is drawn from a splitmix64 stream\n"
               "seeded from `rng_seed`. Operand a comes from `rng_seed + case_index`, the\n"
               "`case_index` of its row of that table, and only the SwiGLU row draws operand a:\n"
               "every other row's operand a is the model's own bytes. Operand b comes from the\n"
               "`vector_stream` of its row: `%u` for the RMSNorm row, `%u` for each of the %u\n"
               "matvec rows - all of them dotted with the same input vector - and `%u` for the\n"
               "SwiGLU row. Each value is\n"
               "uniform in `(-scale, scale)`. The scale is %g for the vector RMSNorm normalizes and\n"
               "for the two SwiGLU vectors, and %g for a matvec input vector. The vector RMSNorm\n"
               "normalizes is drawn around 1e3 so that its sum of squares in f32 loses precision,\n"
               "which is what makes the op's own accumulation the thing the golden measures.\n\n"
               "## Matvec accuracy\n\n"
               "ggml's matvec quantizes the input vector to the format's `vec_dot_type` (the field\n"
               "of `ggml_get_type_traits_cpu`) before it dots, so its row is not the exact dot of\n"
               "the dequantized row. One line per matvec format, the difference over that case's "
               "%d rows;\nit is the size of the error M2's matvec tolerance has to cover.\n\n"
               "| file | format | rows | input elements | `vec_dot_type` | "
               "largest relative difference |\n"
               "| --- | --- | --- | --- | --- | --- |\n",
               (double) model->epsilon, epsilon_key, model->architecture, model->embedding_length, model->architecture,
               model->expert_length, model->architecture, model->model_name, (uint64_t) rng_seed,
               rms_norm_vector_stream, matvec_vector_stream, matvec_format_count,
               swiglu_vector_stream, scale_large, scale_unit, (int) matvec_rows);
}

#endif /* OPS_COMMON_H */
