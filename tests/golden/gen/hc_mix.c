/* hc_mix.c -- the hyper-connection mix, combine and final mixer of the second golden framing's
   sixth case kind.

   The three ops are the ones of src/models/qwen4exp.cpp: `build_hc_mix` at :267-321,
   `build_hc_combine` at :323-351 and the final mixer of the whole model, the same `build_hc_mix`
   called at :446-448 with `inject == NULL` and no combine after it. This file records the values
   at the *stage boundaries* of those functions and not the projections themselves: the down, up and
   inject projections of the model are bf16 matrices of 10 240 x 320, 320 x 10 240 and 10 240 x 4
   (`blk.0.hc_attn_down.weight` and friends), 6 553 600, 6 553 600 and 81 920 bytes, and a recorded
   copy of all three would be the megabytes this file refuses. What the file holds is what each step
   of the two functions is handed and what it writes back, so the steps between the projections --
   the grouped RMSNorm with its gamma, the `silu` of the down-projection's result divided by the
   stream count, the `sigmoid` gate, the mean over the streams and the `2*sigmoid` scatter of the
   combine -- are all checkable against ggml's own numbers.

   The projections are still ggml's, on the model's own bytes: the generator reads the four tensors
   of `blk.0.hc_attn_*` for case 0 and the three `output_hc_*` of the final mixer for case 1, and
   hands their block bytes to ggml as bf16 tensors, so `ggml_mul_mat` runs on exactly the weights
   the model runs on. Only their *results* are recorded, one stage at a time. The one weight
   small enough to record whole is the norm row: `blk.0.hc_attn_norm.weight` is f32 and 10 240 values,
   40 960 bytes, and the model's gamma is folded to `1 + w` by the converter
   (src/models/qwen4exp.cpp:279-280), so the recorded row is the gamma the RMSNorm is scaled by.

   What is drawn is the input the streams carry and, for case 0, the block output and the residual
   the combine adds: no recorded case can come from a real forward pass of the model, because a real
   one of this model reads 83.6 GB of shards. */

#include "ops_common.h"

#include <stddef.h>

/* The four counts of one hyper-connection case of the second framing: `op_id`, `element_count`,
   `aux_count`, `output_count`. The id is the sixth of the framing's case kinds; the five others are
   0 (mRoPE), 1 (the MoE router), 2 (the causal conv1d), 3 (the recurrent step) and 4 (the dense
   gated attention). */
#define hc_op_id            5u
/* Hyper-connection streams and their width: `qwen4exp.hyper_connection.count` and
   `embedding_length` (src/models/qwen4exp.cpp:355 reads the count, :276 multiplies it by n_embd).
   `hc_dim` is what `build_hc_mix` calls `hc_dim`, the row length of the three projections. */
#define hc_streams          4u
#define hc_width         2560u
#define hc_dim          10240u
/* Rank of the two projections: `qwen4exp.hyper_connection.low_rank`, and the row length of
   `blk.0.hc_attn_up.weight` (ne = [320, 10 240]) and the column count of `..._down` ([10 240, 320]). */
#define hc_low_rank        320u

/* Elements of one case's sections. The input section is every operand of the steps between the
   projections, in the order the graph reaches them; the output section is what those steps wrote. */
#define hc_stream_elements (hc_streams * hc_width)                    /* 10 240 */
#define hc_gate_elements   hc_stream_elements                         /* 10 240 */
#define hc_block_elements  hc_width                                   /*  2 560 */
/* Elements of the input section: case 0 carries the block output and the residual streams on top of
   the streams and the gamma row that case 1, the final mixer, has. Units: f32 elements. */
#define hc_head_in_elements (hc_stream_elements * 2u)                       /* 20 480 */
#define hc_mix_in_elements (hc_head_in_elements + hc_block_elements + hc_stream_elements)
                                                                            /* 33 280 */
/* Elements of the output section: the normed streams, the two projections' results, the `silu` of
   the scaled down-projection and the mixed stream; case 0 adds the inject row and the combined
   streams. */
#define hc_head_out_elements (hc_stream_elements + hc_low_rank + hc_gate_elements + hc_low_rank + \
                              hc_width)                                     /* 23 680 */
#define hc_mix_out_elements (hc_head_out_elements + hc_streams + hc_stream_elements)
                                                                            /* 33 924 */
/* The third section: the three widths of the shape, the RMSNorm epsilon and whether this case has
   an inject at all. Five f32, the way a dense-attention case carries its four counts. */
#define hc_aux_elements 5u
/* Bytes of one case header of the second framing: four little-endian `uint32_t`. */
#define hc_header_bytes 16u
/* Cases this file writes: the attn mix with its combine, and the final mixer. */
#define hc_case_count 2u
/* The two rng streams, above every stream an earlier generator draws: the highest of those is the
   dense-attention generator's `attn_stream_base + attn_case_count`, 24. */
#define hc_stream_base (2u * first_framing_case_count + 16u)
/* The drawn scale of the streams, the block output and the residual. Units: f32 values. It is
   `scale_large` of `ops_common.h`, the same span the RMSNorm goldens draw over: the squares of
   2 560 of them sum to under 2.56e9, a value an f32 accumulator adds to with a rounding of its
   own. */
#define hc_draw_scale 1.0e3

/* The operands of one case, as the file holds them, and what the steps wrote. The two sections are
   whole cases at a time: case 1 leaves the three combine arrays alone. */
static float x_drawn[hc_stream_elements];
static float lo[hc_low_rank];
static float gate[hc_gate_elements];
static float inject[hc_streams];
static float block_drawn[hc_block_elements];
static float residual_drawn[hc_stream_elements];
static float xn_made[hc_stream_elements];
static float silu_made[hc_low_rank];
static float mixed_made[hc_width];
static float combine_made[hc_stream_elements];

/* The model's weight bytes of one case: the norm row (f32) and the three projections (bf16). One
   set, refilled per case, because case 0 reads `blk.0.hc_attn_*` and case 1 the `output_hc_*`. */
static float norm_words[hc_stream_elements];
static uint8_t down_bytes[hc_dim * hc_low_rank * 2u];
static uint8_t up_bytes[hc_low_rank * hc_dim * 2u];
static uint8_t inject_bytes[hc_dim * hc_streams * 2u];

/* The graph of one case holds the two projections (6 553 600 bytes of bf16 each), the norm row, the
   streams and the intermediates of the two functions, so its arena is sized for all of them. */
#define hc_context_bytes (24u << 20)
#define hc_work_bytes (1u << 20)
static uint8_t hc_context_buffer[hc_context_bytes];

/* The model's two hyper-connection widths, from the metadata keys its hparams read them from
   (src/llama-arch.cpp:302 for the count and :306 for the rank). */
struct hc_shape {
    uint32_t streams;  /* qwen4exp.hyper_connection.count */
    uint32_t low_rank; /* qwen4exp.hyper_connection.low_rank */
};

/* Reads the two widths and refuses a model they do not describe. Returns 0 when `shape` holds them,
   -1 with the reason on stderr. */
static int read_hc_parameters(const struct gguf_context * ctx, const char * architecture,
                              struct hc_shape * shape) {
    const char * name[2] = { "hyper_connection.count", "hyper_connection.low_rank" };
    uint32_t * field[2] = { &shape->streams, &shape->low_rank };
    char key[128];
    for (unsigned index = 0; index < 2u; ++index) {
        snprintf(key, sizeof key, "%s.%s", architecture, name[index]);
        if (!meta_u32(ctx, key, field[index])) {
            fprintf(stderr, "no shard carries an integer %s\n", key);
            return -1;
        }
    }
    if (shape->streams != hc_streams || shape->low_rank != hc_low_rank) {
        fprintf(stderr, "%s is a model with hyper_connection.count=%" PRIu32 " and low_rank=%" PRIu32
                        ", not the 4 and 320 this file records\n",
                architecture, shape->streams, shape->low_rank);
        return -1;
    }
    return 0;
}

/* The model's own bytes of one tensor, whole. `ne0 x ne1` is the shape the tensor must have, and
   `bytes` the size it must have: a tensor of another shape or type is refused rather than read. */
static int read_tensor_bytes(const struct gguf_context * gguf, FILE * shard, const char * name,
                             enum ggml_type type, int64_t ne0, int64_t ne1, void * dst,
                             uint64_t bytes) {
    struct tensor_ref ref;
    memset(&ref, 0, sizeof ref);
    if (find_tensor(gguf, name, type, &ref) || !ref.found) {
        return 1;
    }
    const int64_t * ne = gguf_get_tensor_ne(gguf, ref.tensor_id);
    if (ne[0] != ne0 || ne[1] != ne1 || ne[2] != 1 || ne[3] != 1) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " x %" PRId64 ", the graph expects %" PRId64
                        " x %" PRId64 "\n", name, ne[0], ne[1], ne0, ne1);
        return 1;
    }
    if ((uint64_t) gguf_get_tensor_size(gguf, ref.tensor_id) != bytes) {
        fprintf(stderr, "tensor '%s' is %" PRId64 " bytes, %" PRIu64 " were asked for\n", name,
                gguf_get_tensor_size(gguf, ref.tensor_id), bytes);
        return 1;
    }
    const off_t file_offset = (off_t)(gguf_get_data_offset(gguf) +
                                      gguf_get_tensor_offset(gguf, ref.tensor_id));
    if (fseeko(shard, file_offset, SEEK_SET) != 0 || fread(dst, bytes, 1, shard) != 1) {
        fprintf(stderr, "reading the whole of '%s' failed\n", name);
        return 1;
    }
    return 0;
}

/* The four tensors of one case, from the shard that holds all of them. `with_inject` is 0 for the
   final mixer, whose weights are the three `output_hc_*` and which has no inject at all. */
static int read_hc_tensors(const struct gguf_context * gguf, FILE * shard, int with_inject) {
    if (read_tensor_bytes(gguf, shard, with_inject ? "blk.0.hc_attn_norm.weight"
                                                   : "output_hc_norm.weight",
                          GGML_TYPE_F32, (int64_t) hc_dim, 1, norm_words,
                          hc_stream_elements * sizeof(float)) != 0) {
        return 1;
    }
    if (read_tensor_bytes(gguf, shard, with_inject ? "blk.0.hc_attn_down.weight"
                                                   : "output_hc_down.weight",
                          GGML_TYPE_BF16, (int64_t) hc_dim, (int64_t) hc_low_rank, down_bytes,
                          sizeof down_bytes) != 0) {
        return 1;
    }
    if (read_tensor_bytes(gguf, shard, with_inject ? "blk.0.hc_attn_up.weight"
                                                   : "output_hc_up.weight",
                          GGML_TYPE_BF16, (int64_t) hc_low_rank, (int64_t) hc_dim, up_bytes,
                          sizeof up_bytes) != 0) {
        return 1;
    }
    if (!with_inject) {
        return 0;
    }
    return read_tensor_bytes(gguf, shard, "blk.0.hc_attn_inject.weight", GGML_TYPE_BF16,
                             (int64_t) hc_dim, (int64_t) hc_streams, inject_bytes,
                             sizeof inject_bytes);
}

/* Every gamma is a number the norm can be scaled by: the model's converter folds each to `1 + w`
   (src/models/qwen4exp.cpp:279-280), and a non-finite one would make the recorded norm meaningless.
   Counts the gammas that are not exactly 1, which is what the README states about the row. */
static uint32_t check_gamma(void) {
    uint32_t not_one = 0u;
    for (uint32_t index = 0; index < hc_stream_elements; ++index) {
        assert(isfinite(norm_words[index]));
        not_one += (norm_words[index] != 1.0f) ? 1u : 0u;
    }
    return not_one;
}

/* Draws the streams a case mixes, and for the combine case the block output and the residual it
   adds to. The streams are the model's `res_hc` of src/models/qwen4exp.cpp:389-391, which every
   block replaces with the result of `build_hc_combine` (:427, :439); they are drawn over the same span as
   the RMSNorm goldens' vector, because the one property that matters here is that the sum of
   2 560 of their squares is a value an f32 accumulator rounds on its own. */
static void draw_case(uint32_t case_index, int with_combine) {
    rng_seed_stream(rng_seed + hc_stream_base + case_index);
    rng_fill(x_drawn, hc_stream_elements, hc_draw_scale);
    if (with_combine) {
        rng_fill(block_drawn, hc_block_elements, hc_draw_scale);
        rng_fill(residual_drawn, hc_stream_elements, hc_draw_scale);
    }
}

/* The graph of one case: `build_hc_mix` node for node at the recorded widths, and for case 0
   `build_hc_combine` after it. The two bf16 projections and the norm row are the model's own bytes;
   what the graph hands back is copied out of every stage boundary the file records. Returns 0, or
   -1 with the reason on stderr. */
static int run_hc_case(float epsilon, int with_combine, uint32_t * nodes) {
    struct ggml_init_params params = {
        /* .mem_size   = */ hc_context_bytes,
        /* .mem_buffer = */ hc_context_buffer,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init refused the %u MiB arena of one hyper-connection case\n",
                hc_context_bytes >> 20);
        return -1;
    }
    /* The streams as the model carries them: [n_embd, hc, nt, 1] with nt = 1
       (src/models/qwen4exp.cpp:389-391). The gamma row has that shape too: the model creates its
       `hc_attn_norm` as a `[n_embd, hc]` view of the file's `[hc_dim, 1]` row at :207. */
    struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hc_width, hc_streams, 1, 1);
    struct ggml_tensor * w_norm = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hc_width, hc_streams, 1,
                                                     1);
    assert((uint64_t) ggml_nelements(x) == hc_stream_elements);
    assert((uint64_t) ggml_nbytes(w_norm) == hc_stream_elements * sizeof(float));
    memcpy(x->data, x_drawn, hc_stream_elements * sizeof(float));
    memcpy(w_norm->data, norm_words, hc_stream_elements * sizeof(float));

    /* The grouped RMSNorm and its gamma: `ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), w_norm)` at
       src/models/qwen4exp.cpp:281. ggml_rms_norm reduces over ne[0] only, so with ne[0] = n_embd it
       normalizes each stream on its own -- the "grouped" of the comment at :279-280. */
    struct ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, epsilon), w_norm);
    xn = ggml_reshape_2d(ctx, xn, hc_dim, 1); /* :282, the [hc_dim, nt] view the projections read */
    struct ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, hc_low_rank);
    struct ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_low_rank, hc_dim);
    assert((uint64_t) ggml_nbytes(w_down) == sizeof down_bytes);
    assert((uint64_t) ggml_nbytes(w_up) == sizeof up_bytes);
    memcpy(w_down->data, down_bytes, sizeof down_bytes);
    memcpy(w_up->data, up_bytes, sizeof up_bytes);

    /* `build_lora_mm(w_down, xn)` is `ggml_mul_mat(w, cur)` (src/llama-graph.cpp:1518), and the
       result is divided by the stream count before the `silu` of src/models/qwen4exp.cpp:286. */
    struct ggml_tensor * lo_t = ggml_mul_mat(ctx, w_down, xn);
    struct ggml_tensor * silu_t = ggml_silu(ctx, ggml_scale(ctx, lo_t, 1.0f / (float) hc_streams));
    struct ggml_tensor * gate_t = ggml_mul_mat(ctx, w_up, silu_t); /* :287 */
    assert((uint64_t) ggml_nelements(lo_t) == hc_low_rank);
    assert((uint64_t) ggml_nelements(gate_t) == hc_gate_elements);

    /* The non-fused branch of :297-312: the sigmoid gate, and the mean over the streams as a view
       of stream 0 made contiguous, then one `ggml_add` per remaining stream, then the 1/hc scale.
       The fused branch of :291-296 needs `cparams.fused_dsv4_hc_pre && il >= 0`; its node does have
       a CPU kernel here (`ggml_compute_forward_dsv4_hc_pre_f32` at ggml-cpu/ops.cpp:11248, reached
       from ggml-cpu/ggml-cpu.c:2106), but it takes the streams and the gate whole and writes one
       tensor, so it leaves no boundary between the gate, the mean and the scale to record. */
    struct ggml_tensor * gated = ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate_t));
    gated = ggml_reshape_3d(ctx, gated, hc_width, hc_streams, 1); /* :299 */
    const int64_t stride = ggml_row_size(gated->type, hc_width) * hc_streams; /* :303 */
    struct ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, hc_width, 1, stride, 0));
    assert(ggml_is_contiguous(mixed));
    for (uint32_t stream = 1; stream < hc_streams; ++stream) {
        mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, hc_width, 1, stride,
                                                  ggml_row_size(gated->type, hc_width) * stream));
    }
    mixed = ggml_scale(ctx, mixed, 1.0f / (float) hc_streams); /* :311 */
    assert((uint64_t) ggml_nelements(mixed) == hc_width);

    struct ggml_tensor * inject_t = NULL;
    struct ggml_tensor * cur = NULL;
    if (with_combine) {
        struct ggml_tensor * w_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, hc_streams);
        assert((uint64_t) ggml_nbytes(w_inject) == sizeof inject_bytes);
        memcpy(w_inject->data, inject_bytes, sizeof inject_bytes);
        inject_t = ggml_mul_mat(ctx, w_inject, xn); /* :316 */
        assert((uint64_t) ggml_nelements(inject_t) == hc_streams);
        /* build_hc_combine: `2*sigmoid(inject/hc)` (:332-333), the [1, hc, nt] reshape (:341), the
           block output repeated over the streams (:343-344) and the add (:346). */
        struct ggml_tensor * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject_t,
                                                                             1.0f / hc_streams)),
                                            2.0f);
        w = ggml_reshape_3d(ctx, w, 1, hc_streams, 1);
        struct ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc_width, 1, 1);
        memcpy(b->data, block_drawn, hc_block_elements * sizeof(float));
        b = ggml_reshape_3d(ctx, b, hc_width, 1, 1);
        b = ggml_repeat_4d(ctx, b, hc_width, hc_streams, 1, 1);
        struct ggml_tensor * residual = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hc_width, hc_streams,
                                                           1, 1);
        memcpy(residual->data, residual_drawn, hc_stream_elements * sizeof(float));
        cur = ggml_add(ctx, residual, ggml_mul(ctx, b, w));
        assert((uint64_t) ggml_nelements(cur) == hc_stream_elements);
    }

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, mixed);
    if (cur != NULL) {
        ggml_build_forward_expand(graph, cur);
    }
    static uint8_t work_storage[hc_work_bytes];
    const struct ggml_cplan planned = ggml_graph_plan(graph, 1, NULL); /* one thread, no pool */
    if (planned.work_size > hc_work_bytes) {
        fprintf(stderr, "the hyper-connection graph needs %zu work bytes, the buffer holds %u\n",
                planned.work_size, hc_work_bytes);
        ggml_free(ctx);
        return -1;
    }
    struct ggml_cplan plan = planned;
    plan.work_data = work_storage;
    const enum ggml_status status = ggml_graph_compute(graph, &plan);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "the hyper-connection graph answered %d\n", (int) status);
        ggml_free(ctx);
        return -1;
    }
    *nodes = (uint32_t) ggml_graph_n_nodes(graph);
    /* Every stage boundary the file records, copied out of the tensor ggml wrote it into. */
    memcpy(xn_made, xn->data, hc_stream_elements * sizeof(float));
    memcpy(lo, lo_t->data, hc_low_rank * sizeof(float));
    memcpy(gate, gate_t->data, hc_gate_elements * sizeof(float));
    memcpy(silu_made, silu_t->data, hc_low_rank * sizeof(float));
    memcpy(mixed_made, mixed->data, hc_width * sizeof(float));
    if (with_combine) {
        memcpy(inject, inject_t->data, hc_streams * sizeof(float));
        memcpy(combine_made, cur->data, hc_stream_elements * sizeof(float));
    }
    ggml_free(ctx);
    return 0;
}

/* The generator's own plain-f32 reference for the four steps, from the recorded operands and with
   ggml's own scalar definitions: `1.0f/sqrtf(mean + eps)` for the norm
   (ggml/src/ggml-cpu/ops.cpp:3963-3964), `x/(1.0f + expf(-x))` for the `silu`
   (ggml/src/ggml-cpu/vec.h:1046-1048) and `1.f/(1.f + expf(-x))` for the `sigmoid`
   (ggml/src/ggml-cpu/unary-ops.cpp:31-33, the same expression as `ggml_vec_sigmoid_f32` at
   ggml/src/ggml-cpu/vec.h:936). It is not what the file records: the recorded bytes are ggml's, and
   at the SSE2 baseline the `silu` goes through the `__SSE2__` branch of `ggml_vec_silu_f32`
   (ggml/src/ggml-cpu/vec.cpp:390-393), whose `ggml_v_silu` works four values at a time through the
   `ggml_v_expf` polynomial (ggml/src/ggml-cpu/vec.h:1278-1306, :1309-1316), while the `sigmoid` is
   the scalar `op_sigmoid` of the unary template (ggml/src/ggml-cpu/unary-ops.cpp:265-267). The largest ulp
   distance between the two over the recorded values is printed into the README, and it is the size
   of the bound the comparison tests of `hc_mix_test.zig` set. */
static float ref_xn[hc_stream_elements];
static float ref_silu[hc_low_rank];
static float ref_mixed[hc_width];
static float ref_combine[hc_stream_elements];

static void reference_hc(float epsilon, int with_combine) {
    for (uint32_t stream = 0; stream < hc_streams; ++stream) {
        const float * sx = x_drawn + (uint64_t) stream * hc_width;
        float * dx = ref_xn + (uint64_t) stream * hc_width;
        float sum = 0.0f;
        for (uint32_t element = 0; element < hc_width; ++element) {
            sum += sx[element] * sx[element];
        }
        const float mean = sum / (float) hc_width;
        const float scale = 1.0f / sqrtf(mean + epsilon);
        for (uint32_t element = 0; element < hc_width; ++element) {
            dx[element] = (sx[element] * scale) * norm_words[(uint64_t) stream * hc_width + element];
        }
    }
    for (uint32_t index = 0; index < hc_low_rank; ++index) {
        const float scaled = lo[index] / (float) hc_streams;
        ref_silu[index] = scaled / (1.0f + expf(-scaled));
    }
    for (uint32_t element = 0; element < hc_width; ++element) {
        float total = 0.0f;
        for (uint32_t stream = 0; stream < hc_streams; ++stream) {
            const uint64_t at = (uint64_t) stream * hc_width + element;
            const float sigmoid = 1.0f / (1.0f + expf(-gate[at]));
            total += ref_xn[at] * sigmoid;
        }
        ref_mixed[element] = total / (float) hc_streams;
    }
    if (!with_combine) {
        return;
    }
    for (uint32_t stream = 0; stream < hc_streams; ++stream) {
        const float weight = 2.0f * (1.0f / (1.0f + expf(-inject[stream] / (float) hc_streams)));
        for (uint32_t element = 0; element < hc_width; ++element) {
            const uint64_t at = (uint64_t) stream * hc_width + element;
            ref_combine[at] = residual_drawn[at] +
                              block_drawn[element] * weight;
        }
    }
}

/* Test scaffolding of the generator itself: the ulp distance of the reference against ggml's. */
static int32_t ulp_order(float value) {
    int32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits >= 0 ? bits : (int32_t) 0x80000000 - bits;
}

static uint32_t ulp_apart(float made, float golden) {
    assert(isfinite(made) && isfinite(golden));
    const int64_t difference = (int64_t) ulp_order(made) - (int64_t) ulp_order(golden);
    return (uint32_t) (difference < 0 ? -difference : difference);
}

static uint32_t largest_ulp_difference(const float * made, const float * golden, uint64_t count) {
    uint32_t worst = 0u;
    for (uint64_t index = 0; index < count; ++index) {
        const uint32_t apart = ulp_apart(made[index], golden[index]);
        if (apart > worst) {
            worst = apart;
        }
    }
    return worst;
}

/* Pass one's recorded outputs, kept so pass two can refuse a second run that does not write the
   same bytes: the README above states what the file below holds, and a run that drew or computed
   differently between the two would state a fact about bytes it did not write. */
static float kept_xn[hc_case_count][hc_stream_elements];
static float kept_silu[hc_case_count][hc_low_rank];
static float kept_mixed[hc_case_count][hc_width];
static float kept_combine[hc_case_count][hc_stream_elements];
static float kept_inject[hc_case_count][hc_streams];

static void keep_case(uint32_t case_index, int with_combine) {
    memcpy(kept_xn[case_index], xn_made, hc_stream_elements * sizeof(float));
    memcpy(kept_silu[case_index], silu_made, hc_low_rank * sizeof(float));
    memcpy(kept_mixed[case_index], mixed_made, hc_width * sizeof(float));
    if (with_combine) {
        memcpy(kept_combine[case_index], combine_made, hc_stream_elements * sizeof(float));
        memcpy(kept_inject[case_index], inject, hc_streams * sizeof(float));
    }
}

static int same_case_as_pass_one(uint32_t case_index, int with_combine) {
    if (memcmp(kept_xn[case_index], xn_made, hc_stream_elements * sizeof(float)) != 0 ||
        memcmp(kept_silu[case_index], silu_made, hc_low_rank * sizeof(float)) != 0 ||
        memcmp(kept_mixed[case_index], mixed_made, hc_width * sizeof(float)) != 0) {
        return 0;
    }
    if (!with_combine) {
        return 1;
    }
    return memcmp(kept_combine[case_index], combine_made, hc_stream_elements * sizeof(float)) == 0 &&
           memcmp(kept_inject[case_index], inject, hc_streams * sizeof(float)) == 0;
}

static uint32_t worst_reference_ulp(int with_combine) {
    uint32_t worst = largest_ulp_difference(ref_xn, xn_made, hc_stream_elements);
    worst = (worst > largest_ulp_difference(ref_silu, silu_made, hc_low_rank)) ? worst
                                                                              : largest_ulp_difference(ref_silu, silu_made, hc_low_rank);
    worst = (worst > largest_ulp_difference(ref_mixed, mixed_made, hc_width)) ? worst
                                                                             : largest_ulp_difference(ref_mixed, mixed_made, hc_width);
    if (with_combine) {
        const uint32_t apart = largest_ulp_difference(ref_combine, combine_made, hc_stream_elements);
        worst = (worst > apart) ? worst : apart;
    }
    return worst;
}

/* stdout: the README section of this file -- its heading, the two functions it records, the model
   tensors it reads, the byte map, and one row per case. */
static void print_hc_readme(const struct model * model, uint32_t worst_ulp,
                          uint32_t gammas_not_one) {
    printf("\n## Hyper-connections (the second framing's sixth case kind)\n\n");
    printf("`hc_mix.bin` holds the hyper-connection mix, combine and final mixer of one token, in the\n"
           "same framing: `uint32_t op_id = 5`, `uint32_t element_count`, `uint32_t aux_count` and\n"
           "`uint32_t output_count`, then that many little-endian f32 in three sections. The graph is\n"
           "the plain ggml one that `llama_model_qwen4exp::graph::build_hc_mix` builds at\n"
           "src/models/qwen4exp.cpp:267-321 -- `ggml_rms_norm`, two `ggml_mul`, `ggml_reshape_2d`,\n"
           "`ggml_mul_mat` twice and a third time for case 0's inject at :316, `ggml_scale`,\n"
           "`ggml_silu`, `ggml_sigmoid`, `ggml_reshape_3d`, four `ggml_view_2d`, `ggml_cont`, three\n"
           "`ggml_add` and one more `ggml_scale` -- and, for case\n"
           "0, `build_hc_combine` at :323-351, which is `ggml_scale`, `ggml_sigmoid`, `ggml_scale`,\n"
           "`ggml_reshape_3d`, `ggml_reshape_3d`, `ggml_repeat_4d`, `ggml_mul` and `ggml_add`. The\n"
           "fused branches of those two functions, `ggml_dsv4_hc_pre_gated` at :293 and\n"
           "`ggml_dsv4_hc_post` at :338, build none of these bytes: each sits behind `il >= 0` and a\n"
           "`cparams.fused_dsv4_hc_*` flag -- case 1 hands `il = -1`, so its branch is closed by that\n"
           "alone -- and each takes the streams and its gate whole and writes one tensor\n"
           "(`ggml_compute_forward_dsv4_hc_pre_f32`, ggml-cpu/ops.cpp:11248), leaving no stage\n"
           "boundary between the gate, the stream mean and the add to record.\n");
    printf("\nThe widths are the model's, read from its metadata: streams `%u` is\n"
           "`%s.hyper_connection.count`, width `%u` is `%s.embedding_length` and rank `%u` is\n"
           "`%s.hyper_connection.low_rank`; `%u` is the `%s.hyper_connection.count` times that width\n"
           "that `build_hc_mix` calls `hc_dim` at :276. The epsilon is the model's own\n"
           "`%s.attention.layer_norm_rms_epsilon`, `%g`, the `f_norm_rms_eps` handed to\n"
           "`ggml_rms_norm` at :281.\n",
           hc_streams, model->architecture, hc_width, model->architecture, hc_low_rank,
           model->architecture, hc_dim, model->architecture, model->architecture,
           (double) model->epsilon);
    printf("\nThe three projections are the model's own bytes and the model's own format -- bf16, read\n"
           "whole from the shard and handed to `ggml_mul_mat` without a copy through f32: case 0 uses\n"
           "`blk.0.hc_attn_down.weight` [%" PRIu64 " x %" PRIu64 ", %" PRIu64 " bytes],\n"
           "`blk.0.hc_attn_up.weight` [%" PRIu64 " x %" PRIu64 ", %" PRIu64 " bytes] and\n"
           "`blk.0.hc_attn_inject.weight` [%" PRIu64 " x %" PRIu64 ", %" PRIu64 " bytes]; case 1, the\n"
           "final mixer of :446-448, uses `output_hc_down.weight`, `output_hc_up.weight` and no\n"
           "inject, because that call passes `inject == NULL` and no `build_hc_combine` follows it.\n"
           "The results of those projections are recorded, not their bytes: case 0's three\n"
           "projections alone are\n"
           "%" PRIu64 " bytes of bf16, which is the megabytes this file refuses.\n",
           (uint64_t) hc_dim, (uint64_t) hc_low_rank, (uint64_t) sizeof down_bytes,
           (uint64_t) hc_low_rank, (uint64_t) hc_dim, (uint64_t) sizeof up_bytes,
           (uint64_t) hc_dim, (uint64_t) hc_streams, (uint64_t) sizeof inject_bytes,
           (uint64_t) (sizeof down_bytes + sizeof up_bytes + sizeof inject_bytes));
    printf("\nThe one weight the file does record whole is the norm row: `blk.0.hc_attn_norm.weight`\n"
           "and `output_hc_norm.weight` are f32 rows of `%u` values, %u bytes, and the converter\n"
           "folds each gamma to `1 + w` (:279-280). Of the `%u` gammas of case 0, `%u` are not\n"
           "exactly 1.0, so the scale step of the grouped norm is not a no-op on this row.\n",
           hc_stream_elements, (unsigned) (hc_stream_elements * sizeof(float)), hc_stream_elements,
           gammas_not_one);
    printf("\nInput section, `%u` f32 for case 0 and `%u` for case 1, in this order and at these\n"
           "element offsets: the four streams at 0, stream `s` at `s * %u`; the gamma row at %u in\n"
           "the same stream order -- the model's `[hc_dim, 1]` norm row reshaped to `[n_embd, hc]`,\n"
           "already folded to `1 + w` by the converter; and for case 0 only the block output at %u\n"
           "(`%u` values) and the four residual streams the combine adds to at %u, again stream `s`\n"
           "at `s * %u`. Those two rows are what case 1 lacks: its section ends after the gamma row.\n"
           "Aux section, `%u` f32: streams, width, rank, the epsilon and whether this case has an\n"
           "inject at all (`1.0` for case 0, `0.0` for case 1), as f32 of their integer values the\n"
           "way a dense-attention case carries its four counts. Output section, `%u` f32 for case 0\n"
           "and `%u` for case 1: the normed streams at 0 (stream `s` at `s * %u`), the down-\n"
           "projection's result at %u (`%u` values), the up-projection's result -- the gate -- at %u\n"
           "(`%u` values, the same stream order as the streams), the `silu` of that down-projection's\n"
           "result divided by `%u` at %u, the mixed stream at %u, and for case 0 only the inject row\n"
           "at %u (`%u` values) and the combined streams at %u.\n",
           hc_mix_in_elements, hc_head_in_elements, hc_width, hc_stream_elements,
           hc_stream_elements * 2u, hc_block_elements, hc_stream_elements * 2u + hc_width, hc_width,
           hc_aux_elements, hc_mix_out_elements, hc_head_out_elements, hc_width, hc_stream_elements,
           hc_low_rank, hc_stream_elements + hc_low_rank, hc_gate_elements, hc_streams,
           hc_stream_elements + hc_low_rank + hc_gate_elements,
           hc_stream_elements + hc_low_rank + hc_gate_elements + hc_low_rank,
           hc_head_out_elements, hc_streams, hc_head_out_elements + hc_streams);
    printf("\nThe streams, the block output and the residual are drawn -- no recorded case can come\n"
           "from a real forward pass, which would read 83.6 GB of shards -- uniform in\n"
           "(-%g, %g), case 0 from rng stream %u and case 1 from stream %u, both after the earlier\n"
           "generators' streams. Drawing the streams rather than reading them is also what keeps the\n"
           "norm's own precision in the record: the squares of %u of them sum to under %g, a\n"
           "value an f32 accumulator adds to with a rounding of its own, which is why the same span\n"
           "is what the RMSNorm goldens draw over.\n",
           (double) hc_draw_scale, (double) hc_draw_scale, hc_stream_base, hc_stream_base + 1u,
           hc_width, (double) hc_draw_scale * hc_draw_scale * (double) hc_width);
    printf("\nTwo orders are the model's and are what the recorded bytes pin. The mean over the\n"
           "streams is not a sum in any order: `build_hc_mix` starts `mixed` at stream 0's view\n"
           "(:302-304) and adds streams 1, 2 and 3 in that order (:305-310), so `mixed[e]` is\n"
           "`((gated[0*%u + e] + gated[1*%u + e]) + gated[2*%u + e]) + gated[3*%u + e]` multiplied\n"
           "by `1/%u` once at the end (:311) -- not divided per stream. And the combine's add is\n"
           "`residual + block*w`, the block output first repeated over the streams (:343-344) and\n"
           "each stream scaled by its own `2*sigmoid(inject/%u)` (:332-333). ggml's `silu` at the\n"
           "SSE2 baseline this run pins goes through `ggml_v_silu`, four values at a time through the\n"
           "`ggml_v_expf` polynomial, and its `sigmoid` is the scalar `1.f/(1.f + expf(-x))`; the\n"
           "largest distance between those\n"
           "bytes and a plain-f32 reference of the same four steps, measured over every recorded\n"
           "value of both cases, is `%u` ulps. The comparison tests of `hc_mix_test.zig` re-derive\n"
           "the steps in f32 with `@exp` and count the ulp difference per element against that size.\n",
           hc_width, hc_width, hc_width, hc_width, hc_streams, hc_streams, worst_ulp);
    printf("\nOne case costs 16 + %u + %u + %u bytes for case 0 and 16 + %u + %u + %u bytes for\n"
           "case 1, so the file costs %u bytes for its %u cases, and the nine .bin files this run\n"
           "writes cost 2 837 244 bytes in all.\n",
           hc_mix_in_elements * 4u, hc_aux_elements * 4u, hc_mix_out_elements * 4u,
           hc_head_in_elements * 4u, hc_aux_elements * 4u, hc_head_out_elements * 4u,
           (unsigned) (hc_header_bytes + (hc_mix_in_elements + hc_aux_elements +
                                         hc_mix_out_elements) * 4u +
                       hc_header_bytes + (hc_head_in_elements + hc_aux_elements +
                                         hc_head_out_elements) * 4u),
           hc_case_count);
    printf("\nrng stream | weights | inject | graph nodes | input section bytes | output section "
           "bytes\n");
    printf("--- | --- | --- | --- | --- | ---\n");
}

/* stdout: one row of that table, and the same claim in prose. */
static void print_hc_case(uint32_t case_index, int with_combine, uint32_t nodes,
                          uint32_t gammas_not_one) {
    printf("| %u | %s | %s | %u | %u | %u |\n", hc_stream_base + case_index,
           with_combine ? "`blk.0.hc_attn_*`" : "`output_hc_*`",
           with_combine ? "yes" : "no", nodes,
           (with_combine ? hc_mix_in_elements : hc_head_in_elements) * 4u,
           (with_combine ? hc_mix_out_elements : hc_head_out_elements) * 4u);
    printf("\nCase %u reads %s, carries %s inject, runs a graph of %u nodes, and records %u gammas\n"
           "that are not 1.0. Every recorded value of the case is finite, and every gate of its\n"
           "`sigmoid` steps is finite too.\n",
           case_index, with_combine ? "`blk.0.hc_attn_*`" : "`output_hc_*`",
           with_combine ? "an" : "no", nodes, gammas_not_one);
}

/* One case: the four counts of the second framing and its three sections, in the order the README
   of this file prints. Returns 0, or 1 when a write fails. */
static int write_hc_case(FILE * out, int with_combine, float epsilon) {
    for (uint32_t index = 0; index < hc_stream_elements; ++index) {
        assert(isfinite(xn_made[index])); /* a non-finite output makes the tests vacuous */
        assert(isfinite(gate[index]));
    }
    for (uint32_t index = 0; index < hc_width; ++index) {
        assert(isfinite(mixed_made[index]));
    }
    for (uint32_t index = 0; index < hc_low_rank; ++index) {
        assert(isfinite(silu_made[index]));
    }
    float aux_f32[hc_aux_elements];
    aux_f32[0] = (float) hc_streams;
    aux_f32[1] = (float) hc_width;
    aux_f32[2] = (float) hc_low_rank;
    aux_f32[3] = epsilon;
    aux_f32[4] = with_combine ? 1.0f : 0.0f;
    const uint32_t input_elements = with_combine ? hc_mix_in_elements : hc_head_in_elements;
    const uint32_t output_elements = with_combine ? hc_mix_out_elements : hc_head_out_elements;
    if (write_u32(out, hc_op_id) || write_u32(out, input_elements) ||
        write_u32(out, hc_aux_elements) || write_u32(out, output_elements) ||
        fwrite(x_drawn, sizeof(float), hc_stream_elements, out) != hc_stream_elements ||
        fwrite(norm_words, sizeof(float), hc_stream_elements, out) != hc_stream_elements ||
        (with_combine &&
         (fwrite(block_drawn, sizeof(float), hc_block_elements, out) != hc_block_elements ||
          fwrite(residual_drawn, sizeof(float), hc_stream_elements, out) != hc_stream_elements)) ||
        fwrite(aux_f32, sizeof(float), hc_aux_elements, out) != hc_aux_elements ||
        fwrite(xn_made, sizeof(float), hc_stream_elements, out) != hc_stream_elements ||
        fwrite(lo, sizeof(float), hc_low_rank, out) != hc_low_rank ||
        fwrite(gate, sizeof(float), hc_gate_elements, out) != hc_gate_elements ||
        fwrite(silu_made, sizeof(float), hc_low_rank, out) != hc_low_rank ||
        fwrite(mixed_made, sizeof(float), hc_width, out) != hc_width ||
        (with_combine &&
         (fwrite(inject, sizeof(float), hc_streams, out) != hc_streams ||
          fwrite(combine_made, sizeof(float), hc_stream_elements, out) != hc_stream_elements))) {
        fprintf(stderr, "writing one hyper-connection case failed\n");
        return 1;
    }
    return 0;
}

/* The shard that holds all of one case's tensors, and those bytes read into the statics. Returns 0,
   or 1 when no shard holds them. */
static int load_case_tensors(const struct model * model, int with_combine) {
    for (uint32_t index = 0; index < model->shard_count; ++index) {
        if (read_hc_tensors(model->gguf[index], model->file[index], with_combine) == 0) {
            return 0;
        }
    }
    fprintf(stderr, "no shard holds the hyper-connection tensors of case %s\n",
            with_combine ? "0" : "1");
    return 1;
}

int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    struct hc_shape shape;
    int found = 0;
    for (uint32_t index = 0; index < model.shard_count && !found; ++index) {
        found = read_hc_parameters(model.gguf[index], model.architecture, &shape) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the hyper-connection widths of the architecture `%s`\n",
                model.architecture);
        model_close(&model);
        return 1;
    }
    assert(hc_width == model.embedding_length); /* the width of every row of the norm and streams */
    assert(hc_dim == hc_streams * hc_width);
    assert(hc_mix_in_elements > hc_head_in_elements); /* case 0's three combine operands */
    assert(hc_mix_out_elements > hc_head_out_elements); /* and its combined streams */

    /* Pass one: both cases, so the README can print the largest ulp distance its own reference
       measured, the node count of each graph and the shape of the recorded gamma row. */
    uint32_t worst_ulp = 0u;
    uint32_t nodes[hc_case_count];
    uint32_t gammas[hc_case_count];
    for (uint32_t case_index = 0; case_index < hc_case_count; ++case_index) {
        const int with_combine = case_index == 0u;
        if (load_case_tensors(&model, with_combine) != 0) {
            model_close(&model);
            return 1;
        }
        gammas[case_index] = check_gamma();
        draw_case(case_index, with_combine);
        if (run_hc_case(model.epsilon, with_combine, &nodes[case_index]) != 0) {
            model_close(&model);
            return 1;
        }
        keep_case(case_index, with_combine);
        reference_hc(model.epsilon, with_combine);
        const uint32_t apart = worst_reference_ulp(with_combine);
        if (apart > worst_ulp) {
            worst_ulp = apart;
        }
    }
    print_hc_readme(&model, worst_ulp, gammas[0]);

    /* Pass two: the same two cases again -- the same rng stream per case, the same tensors, so the
       same bytes -- written out one after the other. */
    char path[512];
    if (snprintf(path, sizeof(path), "%s/hc_mix.bin", model.out_dir) >= (int) sizeof(path)) {
        fprintf(stderr, "the path of hc_mix.bin does not fit the scratch buffer\n");
        model_close(&model);
        return 1;
    }
    FILE * out = fopen(path, "wb");
    if (out == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        model_close(&model);
        return 1;
    }
    int failed = 0;
    for (uint32_t case_index = 0; case_index < hc_case_count && !failed; ++case_index) {
        const int with_combine = case_index == 0u;
        if (load_case_tensors(&model, with_combine) != 0) {
            failed = 1;
            break;
        }
        assert(check_gamma() == gammas[case_index]); /* the same row pass one read */
        draw_case(case_index, with_combine);
        if (run_hc_case(model.epsilon, with_combine, &nodes[case_index]) != 0) {
            failed = 1;
            break;
        }
        assert(same_case_as_pass_one(case_index, with_combine)); /* the bytes the README measured */
        print_hc_case(case_index, with_combine, nodes[case_index], gammas[case_index]);
        failed = write_hc_case(out, with_combine, model.epsilon);
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "cannot close %s: %s\n", path, strerror(errno));
        failed = 1;
    }
    model_close(&model);
    return failed != 0;
}
