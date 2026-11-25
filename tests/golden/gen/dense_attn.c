/* dense_attn.c -- the gated dense attention core of the qwen4exp model for one query token, the
   second golden framing's fifth case kind.

   The op is what `llm_graph_context::build_attn_mha` (src/llama-graph.cpp:2591) builds when flash
   attention is off: the masked softmax of Q K^T scaled by `kq_scale`, multiplied by V, and then the
   model's output gate. The nodes are the ones of the model's non-flash branch, in the model's
   order: `ggml_permute` of Q, K and V at :2609-2611, `ggml_mul_mat(k, q)` at :2660,
   `ggml_prec_set_acc(kq, GGML_PREC_F32)` at :2665, `ggml_soft_max_ext(kq, mask, kq_scale,
   hparams.f_max_alibi_bias)` at :2694, `ggml_cont(ggml_transpose(v))` at :2700,
   `ggml_mul_mat(v, kq)` at :2704, `ggml_permute` back at :2713 and `ggml_cont_2d` at :2716, and
   then the gate the model applies to the attention core's result -- `ggml_sigmoid(gate)` at
   src/models/qwen4exp.cpp:849 and `ggml_mul(cur, gate_sigmoid)` at :852. The fused alternative in
   the same function, `ggml_flash_attn_ext` at :2632, builds none of these bytes: this repository
   has no reference implementation of that node to port from, and the M3 op is ported against the
   non-flash arithmetic -- f32 K and V, one query token, a mask row of key values.

   The recorded layer is a dense one: the model takes this branch when the metadata's
   `qwen4exp.attention.compress_ratios` is 0 for the layer, the `qsa` test at
   src/models/qwen4exp.cpp:786, and the QSA top-k call of :841 is out of scope here.

   Only the head count and the key count are cut: all 24 query heads and both KV heads of the
   model's layer are recorded, over `attn_rows` = 7 key rows of one token's KV cache. The head
   count is kept whole because the KV-head broadcast is the fact worth recording -- query head `h`
   reads KV head `h / 12`, and a subset of the heads would leave the group boundary unrecorded. */

#include "ops_common.h"

#include <stddef.h>

/* The four counts of one dense-attention case of the second framing: `op_id`, `element_count`,
   `aux_count`, `output_count`. The id is the fifth of the framing's case kinds; the four others
   are 0 (mRoPE), 1 (the MoE router), 2 (the causal conv1d) and 3 (the DeltaNet recurrent step). */
#define attn_op_id              4u
/* Query heads of the layer: `qwen4exp.attention.head_count` of the model's metadata, and the
   number of score rows `ggml_mul_mat(k, q)` answers -- the 24 heads over 2 key tensors. */
#define attn_head_count        24u
/* KV heads the file records, `qwen4exp.attention.head_count_kv`: each one is read by 12 query
   heads. */
#define attn_kv_head_count      2u
/* Elements of one head of Q, K and V: `qwen4exp.attention.key_length`, which the model asserts is
   `value_length` at src/models/qwen4exp.cpp:783. */
#define attn_head_elements    256u
/* Query heads per KV head: the group size the head mapping divides by. */
#define attn_ratio (attn_head_count / attn_kv_head_count)                     /* 12 */
/* Key rows one case holds. The three cases declare their own `n_kv` in the aux section and share
   this row count, so one file holds one case shape and the framing's `element_count` is one
   number. */
#define attn_rows               7u
/* The four leading values of the aux section: head count, KV head count, `n_kv`, query position. */
#define attn_scalars            4u
/* Mask values of the aux section, one per recorded key row. */
#define attn_mask_values  attn_rows
#define attn_aux_count  (attn_scalars + attn_mask_values)                       /* 11 */
/* Elements of Q and of the output gate: one vector of the head size per query head. */
#define attn_q_values  (attn_head_count * attn_head_elements)                   /* 6 144 */
#define attn_gate_values attn_q_values                                          /* 6 144 */
/* Elements of K, and of V: one vector of the head size per KV head per key row. */
#define attn_kv_values (attn_kv_head_count * attn_rows * attn_head_elements)    /* 3 584 */
/* The input section: Q, the gate, K and V. */
#define attn_element_count (attn_q_values + attn_gate_values + 2u * attn_kv_values) /* 19 456 */
/* The output section: the gated attention core, one vector per query head. The scores and the
   softmax weights are not written: the framing's `output_count` is what the op returns, and the
   mask and `n_kv` in the aux section let a reader re-derive both. */
#define attn_output_values attn_q_values                                        /* 6 144 */
/* Element offsets of the input section. */
#define attn_q_offset           0u
#define attn_gate_offset  (attn_q_offset + attn_q_values)                       /* 6 144 */
#define attn_k_offset     (attn_gate_offset + attn_gate_values)                 /* 12 288 */
#define attn_v_offset     (attn_k_offset + attn_kv_values)                      /* 15 872 */
/* Index of the four scalars in the aux section, and of the mask after them. */
#define attn_scalar_head_count      0u
#define attn_scalar_kv_head_count   1u
#define attn_scalar_n_kv            2u
#define attn_scalar_query_pos       3u
#define attn_mask_offset  attn_scalars                                          /* 4 */
/* Cases this file writes. `sample.zig` refuses a fourth case of this framing: its walk's limit is
   `op_case_count_max` = 3, so these three sit exactly at the bound. */
#define attn_case_count         3u
/* Bytes of one case header of the second framing: four little-endian `uint32_t`. */
#define attn_header_bytes      16u
/* The three byte totals of one case, at the framing's 4 bytes per value. */
#define attn_case_bytes (attn_header_bytes + (attn_element_count + attn_aux_count + \
                                              attn_output_values) * 4u)

/* The three rng streams of the three cases, after the case table's 0..13, the rope pair's 14 and
   15, the router's 16, the conv pair's 17 and 18 and the recurrent-step pair's 19 and 20. */
#define attn_stream_base (2u * first_framing_case_count + 7u)
/* The drawn scale of Q, K, V and the gate: values of the size a projection of a 2 560-wide residual
   block lands at. */
#define attn_draw_scale 8.0
/* The two mask values the file uses. `attn_mask_read` leaves a key's score as it is, because the
   kernel adds `slope*mask[i]` with `slope` 1.0 when `max_bias` is 0
   (ggml/src/ggml-cpu/ops.cpp:5637, :5655); `attn_mask_hidden` is the model's own fill for a hidden
   key, and its `-INFINITY` makes the score `-INFINITY` and the `exp` of the row's maximum less it
   equal to 0. */
#define attn_mask_read     0.0f
#define attn_mask_hidden (-INFINITY)

/* Scratch of one case: the four operands, the mask row, what the graph wrote, and the reference. */
static float q_drawn[attn_q_values];
static float gate_drawn[attn_gate_values];
static float k_drawn[attn_kv_values];
static float v_drawn[attn_kv_values];
static float mask_row[attn_mask_values];
static float out_made[attn_output_values];
static float out_ref[attn_output_values];
/* The graph arena of one case: four f32 operand tensors (19 456 values), the 168 scores, the 168
   weights, the transposed and contiguous V, the 6 144-value permute and its contiguous copy, and
   the graph itself. */
#define attn_context_bytes (4u << 20)
static uint8_t attn_context_buffer[attn_context_bytes];

/* The model's four attention widths, read from the metadata the way the loader reads them. */
struct attn_shape {
    uint32_t head_count;      /* query heads of the layer */
    uint32_t kv_head_count;   /* KV heads of the layer */
    uint32_t key_length;      /* elements of one query or key head */
    uint32_t value_length;    /* elements of one value head */
};

/* Reads the four widths and refuses a model they do not describe. Returns 0 when `shape` holds
   them, -1 with the reason on stderr. */
static int read_attn_parameters(const struct gguf_context * ctx, const char * architecture,
                                struct attn_shape * shape) {
    const char * name[4] = { "head_count", "head_count_kv", "key_length", "value_length" };
    uint32_t * field[4] = { &shape->head_count, &shape->kv_head_count, &shape->key_length,
                            &shape->value_length };
    char key[128];
    for (unsigned index = 0; index < 4u; ++index) {
        snprintf(key, sizeof key, "%s.attention.%s", architecture, name[index]);
        if (!meta_u32(ctx, key, field[index])) {
            fprintf(stderr, "no shard carries an integer %s\n", key);
            return -1;
        }
    }
    if (shape->head_count != attn_head_count || shape->kv_head_count != attn_kv_head_count ||
        shape->key_length != attn_head_elements || shape->value_length != attn_head_elements) {
        fprintf(stderr, "%s is a model with head_count=%" PRIu32 ", head_count_kv=%" PRIu32
                        ", key_length=%" PRIu32 ", value_length=%" PRIu32
                        ", not the 24, 2, 256 and 256 this file records\n", architecture,
                shape->head_count, shape->kv_head_count, shape->key_length, shape->value_length);
        return -1;
    }
    if (shape->head_count % shape->kv_head_count != 0u) {
        fprintf(stderr, "%s.attention.head_count is not a multiple of its head_count_kv\n",
                architecture);
        return -1;
    }
    return 0;
}

/* `kq_scale` of the model's dense branch: `1.0f / sqrtf(float(n_embd_head))` at the `kq_scale` of
   src/models/qwen4exp.cpp:838, since the model carries no `attention_scale`. 1/sqrt(256) is 1/16,
   an exact binary value. */
static const float attn_kq_scale = 0.0625f;

/* The byte map of §4.1 holds one KV head's `attn_rows` rows back to back -- row `r` of KV head `j`
   at `(j * attn_rows + r) * attn_head_elements`, the order of the tensor the graph reads after the
   permute of llama-graph.cpp:2610-2611 -- while `ggml` prices the model's own shape
   [key_length, head_count_kv, n_tokens] with the KV head fastest, at
   `(row * attn_kv_head_count + kv) * attn_head_elements`. So a case's rows go into the tensor one
   row at a time. */
static void copy_kv_rows(float * dst, const float * src, uint32_t n_kv) {
    for (uint32_t kv = 0; kv < attn_kv_head_count; ++kv) {
        for (uint32_t row = 0; row < n_kv; ++row) {
            memcpy(dst + (row * attn_kv_head_count + kv) * attn_head_elements,
                   src + (kv * attn_rows + row) * attn_head_elements,
                   attn_head_elements * sizeof(float));
        }
    }
}

/* One case's graph, in the node order of the model's non-flash branch, computed on one thread:
   `n_kv` key rows of the KV cache, `mask` of `n_kv` values, and `attn_output_values` f32 written to
   `out`. Returns 0, or 1 with the reason on stderr. */
static int graph_attention(struct ggml_context * ctx, uint32_t n_kv, const float * q,
                           const float * gate, const float * k, const float * v, const float * mask,
                           float * out) {
    assert(n_kv >= 1u && n_kv <= attn_rows); /* the model's cache always holds the current token */
    int visible = 0;
    for (uint32_t row = 0; row < n_kv; ++row) {
        visible += mask[row] != attn_mask_hidden;
    }
    assert(visible >= 1); /* a row of hidden keys alone would make the softmax's sum 0 */

    /* Q arrives as [key_length, head_count, n_tokens] of qwen4exp.cpp:794-796 and K and V as
       [key_length, head_count_kv, n_tokens] of :808 and :819; the KV cache's tensors have the same
       three dimensions with the token count widened to the cached rows. One token here, so the
       token count is 1, and the cache's rows are K's and V's dimension 2. */
    struct ggml_tensor * q_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, attn_head_elements,
                                                  attn_head_count, 1);
    struct ggml_tensor * k_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, attn_head_elements,
                                                  attn_kv_head_count, (int64_t) n_kv);
    struct ggml_tensor * v_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, attn_head_elements,
                                                  attn_kv_head_count, (int64_t) n_kv);
    struct ggml_tensor * gate_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, attn_q_values, 1);
    /* The mask of one query token: one row of key values, f32 because flash attention is off
       (src/llama-graph.cpp:2733). `ggml_soft_max_impl` asks `mask->ne[0] == kq->ne[0]`, the key
       count, and `mask->ne[1] >= kq->ne[1]`, one query row (ggml/src/ggml.c:4150-4157); the spread
       over the 24 score rows happens in the kernel, which takes the mask row at
       `i12 = i02%ne12` with `ne12` 1 (ggml/src/ggml-cpu/ops.cpp:5632, :5644). */
    struct ggml_tensor * mask_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) n_kv, 1, 1);
    assert(ggml_nelements(q_t) == (int64_t) attn_q_values);
    assert(ggml_nelements(k_t) == (int64_t) attn_kv_head_count * n_kv * attn_head_elements);
    assert(ggml_is_contiguous(mask_t)); /* ggml/src/ggml.c:4151 refuses a strided mask */

    memcpy(q_t->data, q, attn_q_values * sizeof(float));
    memcpy(gate_t->data, gate, attn_gate_values * sizeof(float));
    copy_kv_rows(k_t->data, k, n_kv);
    copy_kv_rows(v_t->data, v, n_kv);
    memcpy(mask_t->data, mask, (size_t) n_kv * sizeof(float));

    q_t = ggml_permute(ctx, q_t, 0, 2, 1, 3); /* [256, 1, 24, 1] of llama-graph.cpp:2609 */
    k_t = ggml_permute(ctx, k_t, 0, 2, 1, 3); /* [256, n_kv, 2, 1]                  :2610 */
    v_t = ggml_permute(ctx, v_t, 0, 2, 1, 3); /* [256, n_kv, 2, 1]                  :2611 */

    struct ggml_tensor * kq = ggml_mul_mat(ctx, k_t, q_t); /* [n_kv, 1, 24, 1]      :2660 */
    assert(ggml_nelements(kq) == (int64_t) attn_head_count * n_kv);
    ggml_prec_set_acc(kq, GGML_PREC_F32); /*                                        :2665 */

    kq = ggml_soft_max_ext(ctx, kq, mask_t, attn_kq_scale, 0.0f); /* max_bias 0, no :2694 */
    /* sinks: nullptr, kq_bias: nullptr, soft-capping: the model's `attn_soft_cap` is off for this
       architecture, so :2680-2687 and :2689-2692 build nothing here. */

    /* The model reaches this line when `v->nb[1] > v->nb[2]` is false, the test at :2602 of a
       tensor laid out head-first as the KV cache's V is; the comment at :2699 says to avoid it,
       and the golden takes it, because a port of the non-flash path has to reproduce the transpose
       and the contiguous copy as well as the dot. */
    v_t = ggml_cont(ctx, ggml_transpose(ctx, v_t)); /* [n_kv, 256, 2]               :2700 */

    struct ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq); /* [256, 1, 24, 1]       :2704 */
    struct ggml_tensor * attn = ggml_permute(ctx, kqv, 0, 2, 1, 3); /* [256, 24, 1] :2713 */
    attn = ggml_cont_2d(ctx, attn, attn->ne[0] * attn->ne[1], attn->ne[2] * attn->ne[3]);
    assert(ggml_nelements(attn) == (int64_t) attn_q_values); /*                     :2716 */

    /* The output gate the model applies to the attention core: the second half of the Q projection
       at qwen4exp.cpp:812-816, its sigmoid at :849, and the elementwise product at :852. */
    struct ggml_tensor * gated = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate_t));

    float * values = NULL;
    if (compute_graph(ctx, gated, work_buffer, sizeof work_buffer, &values) != 0) {
        return 1;
    }
    memcpy(out, values, attn_output_values * sizeof(float));
    return 0;
}

/* The two probe vectors of the head-map probe: the 256 values of a query head that reads KV head 0
   and the 256 values of one that reads KV head 1. */
static float probe_group_0[attn_head_elements];
static float probe_group_1[attn_head_elements];

/* The head mapping, measured from ggml rather than assumed. The probe fixture is Q drawn, `K` all
   `0.0f` so that every score is `0.0f` and every softmax row uniform whatever Q is, the mask all
   `attn_mask_read`, the gate all `1.0f`, and `V` of KV head 0 all `1.0f` and of KV head 1 all
   `2.0f`: a query head's whole output vector is then one scalar times the gate's sigmoid, that
   scalar the weighted key count of the KV head it read. Each head's vector is matched, element for
   element, against the two group vectors, and the group of a head is KV head 0 when its value sits
   nearer the smaller of the two, the KV head whose rows were filled with the smaller number.
   `reads[h]` is what the probe says query head `h` reads. Returns 0, or 1 when ggml failed or the
   groups are not the two the mapping claims. */
static int measure_head_map(uint32_t * reads) {
    static float probe_q[attn_q_values];
    static float probe_gate[attn_gate_values];
    static float probe_k[attn_kv_values];
    static float probe_v[attn_kv_values];
    static float probe_mask[attn_rows];
    static float probe_out[attn_output_values];

    rng_seed_stream(rng_seed + attn_stream_base + attn_case_count); /* its own stream */
    rng_fill(probe_q, attn_q_values, attn_draw_scale);
    for (uint32_t index = 0; index < attn_gate_values; ++index) {
        probe_gate[index] = 1.0f;
    }
    for (uint32_t index = 0; index < attn_kv_values; ++index) {
        probe_k[index] = 0.0f;
        const uint32_t kv = index / (attn_rows * attn_head_elements);
        probe_v[index] = (float) (kv + 1u);
    }
    for (uint32_t row = 0; row < attn_rows; ++row) {
        probe_mask[row] = attn_mask_read;
    }

    struct ggml_init_params params = {
        .mem_buffer = attn_context_buffer, .mem_size = attn_context_bytes, .no_alloc = false };
    struct ggml_context * ctx = ggml_init(params);
    assert(ctx != NULL); /* the 4 MiB arena of the probe's graph */
    const int failed = graph_attention(ctx, attn_rows, probe_q, probe_gate, probe_k, probe_v,
                                       probe_mask, probe_out) != 0;
    ggml_free(ctx);
    if (failed) {
        fprintf(stderr, "the head-map probe's graph failed\n");
        return 1;
    }

    /* The two group vectors, and which is KV head 0: the smaller of the two leading values, since
       the probe fills KV head `kv` with `kv + 1`. */
    const int group_0_is_first = probe_out[0] < probe_out[attn_head_elements * attn_ratio];
    const uint32_t first_0 = group_0_is_first ? 0u : attn_ratio;
    const uint32_t first_1 = group_0_is_first ? attn_ratio : 0u;
    memcpy(probe_group_0, probe_out + first_0 * attn_head_elements, sizeof probe_group_0);
    memcpy(probe_group_1, probe_out + first_1 * attn_head_elements, sizeof probe_group_1);
    assert(!same_values(probe_group_0, probe_group_1, attn_head_elements)); /* two KV heads */
    assert(probe_out[first_0 * attn_head_elements] < probe_out[first_1 * attn_head_elements]);

    uint32_t size_0 = 0u;
    uint32_t size_1 = 0u;
    for (uint32_t head = 0; head < attn_head_count; ++head) {
        const float * vector = probe_out + head * attn_head_elements;
        const int is_0 = same_values(vector, probe_group_0, attn_head_elements);
        const int is_1 = same_values(vector, probe_group_1, attn_head_elements);
        assert(is_0 || is_1); /* every head read one of the two KV heads, whole */
        assert(!(is_0 && is_1));
        reads[head] = is_0 ? 0u : 1u;
        size_0 += is_0;
        size_1 += is_1;
    }
    if (size_0 != attn_ratio || size_1 != attn_ratio) {
        fprintf(stderr, "the probe grouped the query heads %u and %u, not %u and %u\n", size_0,
                size_1, attn_ratio, attn_ratio);
        return 1;
    }
    for (uint32_t head = 0; head < attn_head_count; ++head) {
        if (reads[head] != head / attn_ratio) {
            fprintf(stderr, "query head %u reads KV head %u, not %u\n", head, reads[head],
                    head / attn_ratio);
            return 1;
        }
    }
    return 0;
}

/* The reference: plain f32 dots, and the softmax recipe of
   ggml/src/ggml-cpu/ops.cpp:5645-5683 -- scale the scores (:5647), add `slope*mask[i]` with
   `slope` 1.0 (:5655), take the row maximum (:5667-5668), `expf(score - max)` into the weights and
   their sum as a `double` (:5675), `1.0/sum` in that `double` and one conversion to f32 through
   the `float` parameter of `ggml_vec_scale_f32` (:5682-5683) -- then the `kqv` dot and the gate.
   It is not bit for bit ggml's where a row holds more than one key: the row's four-at-a-time
   `ggml_v_expf` polynomial of ggml/src/ggml-cpu/vec.cpp:552-567 and the SIMD dot of
   ggml-cpu/vec.cpp:11-137 round differently. Of the one-key case it is bit for bit: its softmax
   weight is exactly 1.0, its `kqv` dot is one multiply, and both sides call the same `expf` for
   the gate. The largest difference is what the README prints. */
static void reference_attention(const float * q, const float * k, const float * v,
                                const float * mask, const float * gate, uint32_t n_kv, float * out) {
    float scores[attn_rows];
    float weights[attn_rows];
    for (uint32_t head = 0; head < attn_head_count; ++head) {
        const uint32_t kv = head / attn_ratio;
        for (uint32_t row = 0; row < n_kv; ++row) {
            const float * qv = q + head * attn_head_elements;
            const float * kv_row = k + (kv * attn_rows + row) * attn_head_elements;
            float score = 0.0f;
            for (uint32_t element = 0; element < attn_head_elements; ++element) {
                score += qv[element] * kv_row[element];
            }
            scores[row] = score * attn_kq_scale + mask[row];
        }
        float max = -INFINITY;
        for (uint32_t row = 0; row < n_kv; ++row) {
            if (scores[row] > max) {
                max = scores[row];
            }
        }
        double sum = 0.0;
        for (uint32_t row = 0; row < n_kv; ++row) {
            weights[row] = expf(scores[row] - max);
            sum += (double) weights[row];
        }
        const float inv = (float) (1.0 / sum);
        assert(sum > 0.0);
        for (uint32_t element = 0; element < attn_head_elements; ++element) {
            float value = 0.0f;
            for (uint32_t row = 0; row < n_kv; ++row) {
                value += (weights[row] * inv) *
                         v[(kv * attn_rows + row) * attn_head_elements + element];
            }
            const uint32_t index = head * attn_head_elements + element;
            out[index] = value * (1.0f / (1.0f + expf(-gate[index]))); /* ggml-cpu/vec.h:936 */
        }
    }
}

/* Test scaffolding of the generator itself: the ulp distance of the reference against ggml's
   output, and the largest over one case. */
static int32_t ulp_order(float value) {
    int32_t bits = 0;
    memcpy(&bits, &value, sizeof bits);
    if (bits >= 0) {
        return bits;
    }
    return INT32_MIN - bits;
}

static uint32_t ulp_apart(float made, float golden) {
    assert(isfinite(made) && isfinite(golden));
    const int64_t difference = (int64_t) ulp_order(made) - (int64_t) ulp_order(golden);
    return (uint32_t) (difference < 0 ? -difference : difference);
}

static uint32_t largest_ulp_difference(const float * got, const float * ref) {
    uint32_t largest = 0u;
    for (uint32_t index = 0; index < attn_output_values; ++index) {
        const uint32_t apart = ulp_apart(got[index], ref[index]);
        if (apart > largest) {
            largest = apart;
        }
    }
    return largest;
}

/* The three cases of §4.2, in file order: the mask row of each and the `n_kv` and `query_pos` it
   is run at. */
struct attn_case {
    uint32_t n_kv;
    uint32_t query_pos;
    const char * mask_words;
};

static const struct attn_case attn_cases[attn_case_count] = {
    { 1u, 0u, "all 0.0f" },
    { 7u, 6u, "all 0.0f" },
    { 7u, 3u, "0.0, 0.0, 0.0, 0.0, -inf, -inf, -inf" },
};

/* Rows of the case last drawn that the mask hides, counted from the mask itself. */
static uint32_t hidden_rows;

/* One case's operands, from a stream of its own. The padding rows of K and V beyond the case's
   `n_kv` are zeros, not drawn: a reader that walked all `attn_rows` rows of the one-key case would
   add three zero-score keys to its softmax and answer differently, which is what makes the case's
   own `n_kv` claim checkable. */
static void draw_case(uint32_t case_index) {
    const struct attn_case * spec = attn_cases + case_index;
    rng_seed_stream(rng_seed + attn_stream_base + case_index);
    rng_fill(q_drawn, attn_q_values, attn_draw_scale);
    rng_fill(gate_drawn, attn_gate_values, attn_draw_scale);
    rng_fill(k_drawn, attn_kv_values, attn_draw_scale);
    rng_fill(v_drawn, attn_kv_values, attn_draw_scale);
    for (uint32_t row = spec->n_kv; row < attn_rows; ++row) {
        for (uint32_t kv = 0; kv < attn_kv_head_count; ++kv) {
            const uint32_t first = (kv * attn_rows + row) * attn_head_elements;
            for (uint32_t element = 0; element < attn_head_elements; ++element) {
                k_drawn[first + element] = 0.0f;
                v_drawn[first + element] = 0.0f;
            }
        }
    }
    for (uint32_t row = 0; row < attn_rows; ++row) {
        /* A key past the case's `n_kv` is padding the graph never reads, and its mask value is a
           plain `0.0f`. Of the keys it does read, the model's mask hides the ones after the query
           token's position with -INFINITY. */
        mask_row[row] = row < spec->n_kv && row > spec->query_pos ? attn_mask_hidden
                                                                  : attn_mask_read;
    }
    hidden_rows = 0u;
    for (uint32_t row = 0; row < attn_rows; ++row) {
        hidden_rows += mask_row[row] == attn_mask_hidden;
    }
}

/* stdout: the README section of this file -- its heading, the nodes the bytes come from and where
   they are, the widths, the head mapping, the byte map, and the serve profile of M3. */
static void print_attn_readme(const struct model * model, const struct attn_shape * shape,
                              const uint32_t * reads, uint32_t worst_ulp) {
    printf("\n## Dense attention (the second framing's fifth case kind)\n\n");
    printf("`dense_attn.bin` holds the attention core of one layer for one query token, in the\n"
           "fifth framing: `uint32_t op_id = 4`, `uint32_t element_count` = %u, `uint32_t aux_count`\n"
           "= %u and `uint32_t output_count` = %u, then that many little-endian f32 in three\n"
           "sections. The graph is the plain one that `llm_graph_context::build_attn_mha`\n"
           "(src/llama-graph.cpp:2591) builds when flash attention is off: `ggml_permute` of Q, K\n"
           "and V at :2609-2611, `ggml_mul_mat(k, q)` at :2660 -- `k` over `q`, which is what\n"
           "broadcasts the KV heads -- `ggml_prec_set_acc(kq, GGML_PREC_F32)` at :2665,\n"
           "`ggml_soft_max_ext(kq, kq_mask, kq_scale, hparams.f_max_alibi_bias)` at :2694 with no\n"
           "sinks and no bias, `ggml_cont(ggml_transpose(v))` at :2700, `ggml_mul_mat(v, kq)` at\n"
           ":2704, `ggml_permute` back at :2713 and `ggml_cont_2d` at :2716. The model then gates\n"
           "the result: `ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849 and\n"
           "`ggml_mul(cur, gate_sigmoid)` at :852. The fused alternative in the same function,\n"
           "`ggml_flash_attn_ext` at :2632, builds none of these bytes: this repository has no\n"
           "reference implementation of that node to port from, and the mask it takes is f16 there\n"
           "and f32 here (src/llama-graph.cpp:2733).\n",
           attn_element_count, attn_aux_count, attn_output_values);
    printf("\nThe widths are the model's, read from its metadata: query heads `%u` is\n"
           "`%s.attention.head_count`, KV heads `%u` is `%s.attention.head_count_kv`, and elements\n"
           "of a head `%u` is both `%s.attention.key_length` and `%s.attention.value_length`, which\n"
           "the model asserts equal at src/models/qwen4exp.cpp:783. The layer is a dense one: the\n"
           "model takes this branch when `qsa` is false at src/models/qwen4exp.cpp:786, and\n"
           "`%s.attention.compress_ratios` is 0 for the dense layers. `kq_scale` is `%g`, the\n"
           "`1.0f / sqrtf(float(n_embd_head))` of src/models/qwen4exp.cpp:838 for `%u` elements of\n"
           "a head -- exact in f32, because `%u` is a power of two and its square root is 16.\n",
           shape->head_count, model->architecture, shape->kv_head_count, model->architecture,
           shape->key_length, model->architecture, model->architecture, model->architecture,
           (double) attn_kq_scale, attn_head_elements, attn_head_elements);
    printf("\nThe head mapping is measured from ggml, not assumed. `ggml_mul_mat` builds its result\n"
           "as `{ a->ne[1], b->ne[1], b->ne[2], b->ne[3] }` (ggml/src/ggml.c:3348), so\n"
           "`mul_mat(k, q)` over `k = [256, %u, %u, 1]` and `q = [256, 1, %u, 1]` is\n"
           "`[%u, 1, %u, 1]`: %u score rows over %u key tensors. `ggml_can_mul_mat`\n"
           "(ggml/src/ggml.c:3333-3338) accepts that only because `b->ne[2] %% a->ne[2] == 0`, and\n"
           "the CPU kernel turns that divisibility into the mapping: `r2 = ne12 / ne02` and\n"
           "`i02 = i12 / r2` (ggml/src/ggml-cpu/ggml-cpu.c:1186-1187, :1221), so query head `h`\n"
           "reads KV head `h / %u`. The same division appears in the llamafile branch\n"
           "(`:1298`, `:1308`), which these flags do not compile: the macro check above defines no\n"
           "`GGML_USE_LLAMAFILE`. `measure_head_map` runs the graph with a probe instead of\n"
           "believing that division -- `K` all `0.0f`, the mask all `0.0f`, the gate all `1.0f`, and\n"
           "`V` of KV head 0 all `1.0f` and of KV head 1 all `2.0f` -- and matches each head's whole\n"
           "256-value output vector, element for element, against the two group vectors. It wrote:\n",
           attn_rows, attn_kv_head_count, attn_head_count, attn_rows, attn_head_count,
           attn_head_count, attn_kv_head_count, attn_ratio);
    printf("\n    head");
    for (uint32_t head = 0; head < attn_head_count; ++head) {
        printf(" %u", head);
    }
    printf("\n     kv");
    uint32_t size_0 = 0u;
    uint32_t size_1 = 0u;
    for (uint32_t head = 0; head < attn_head_count; ++head) {
        printf(" %u", reads[head]);
        size_0 += reads[head] == 0u;
        size_1 += reads[head] == 1u;
    }
    printf("\n\nhead 0..%u -> kv 0, head %u..%u -> kv 1, group sizes %u and %u.\n\n",
           attn_ratio - 1u, attn_ratio, attn_head_count - 1u, size_0, size_1);
    printf("Input section, `%u` f32, in this order and at these element offsets: `Q` at %u, `%u`\n"
           "heads x `%u` elements; the output gate at %u, same shape, the second half of the same\n"
           "Q projection at src/models/qwen4exp.cpp:812-816; `K` at %u and `V` at %u, each one\n"
           "`%u` elements per KV head per key row, kv-head-major then row then element, a row at\n"
           "`(kv * %u + row) * %u`. Aux section, `%u` f32: `head_count`, `head_count_kv`, `n_kv` and\n"
           "`query_pos` at 0..3, then the `%u` mask values at %u, one per recorded key row. The\n"
           "mask and the four scalars are a second section because their length -- one value per\n"
           "row, and four counts -- is a length no row of the first section has: every row there is\n"
           "`%u` long. Output section, `%u` f32: the gated attention core, head `h` at `h * %u`. The\n"
           "scores and the softmax weights are not written; the aux section lets a reader re-derive\n"
           "both.\n",
           attn_element_count, attn_q_offset, attn_head_count, attn_head_elements,
           attn_gate_offset, attn_k_offset, attn_v_offset, attn_head_elements, attn_rows,
           attn_head_elements, attn_aux_count, attn_mask_values, attn_mask_offset,
           attn_head_elements, attn_output_values, attn_head_elements);
    printf("\nEach case draws its operands from a rng stream of its own -- %u plus the seed for case\n"
           "0, %u for case 1 and %u for case 2, all after the earlier generators' streams -- so the\n"
           "three cases differ in every operand. Q, the gate, K and V are uniform in (%g, %g); the\n"
           "rows of K and V past a case's `n_kv` are zeros, not drawn, and the mask holds\n"
           "`%g` for a visible key and `%g` for a hidden one. The hidden value is the model's own\n"
           "fill; the kernel adds `slope*mask[i]` with `slope` 1.0 when `max_bias` is 0\n"
           "(ggml/src/ggml-cpu/ops.cpp:5637, :5655), and its `assert(!isnan(wp[i]))` of :5663 stays\n"
           "live because a row with a visible key has a finite maximum.\n",
           attn_stream_base, attn_stream_base + 1u, attn_stream_base + 2u, (double) -attn_draw_scale,
           (double) attn_draw_scale, (double) attn_mask_read, (double) attn_mask_hidden);
    printf("\nThe recorded arithmetic is the softmax of one thread at the SSE2 baseline these bytes\n"
           "are made on: the kernel copies the scores, scales by `kq_scale` and adds the mask\n"
           "(ggml/src/ggml-cpu/ops.cpp:5645-5657), takes the row maximum with `ggml_vec_max_f32`\n"
           "(:5667-5668), and `ggml_vec_soft_max_f32` (:5675) at the SSE2 branch\n"
           "(ggml/src/ggml-cpu/vec.cpp:552-567) works four keys at a time through the `ggml_v_expf`\n"
           "polynomial and adds their four values into a `double` sum, with the tail past a\n"
           "multiple of 4 in scalar `expf` (:594-598); the row is then divided by that sum through\n"
           "the one `float` conversion of `ggml_vec_scale_f32`'s parameter (:5682-5683). The gate's\n"
           "sigmoid is `1/(1 + expf(-x))` (ggml/src/ggml-cpu/vec.h:936). The comparison tests of\n"
           "`dense_attn_test.zig` re-derive the case in plain f32 -- an in-order dot, `@exp`, a\n"
           "`@as(f64, .)` sum -- and count the ulp difference per element against a bound they set\n"
           "to the worst they measure. The largest difference this generator's own plain-f32\n"
           "reference measures against ggml over the three cases is `%u`.\n",
           worst_ulp);
    printf("\nOne case costs 16 + %u + %u + %u bytes, so the file costs %u bytes for its %u cases.\n"
           "The walk of `sample.zig` refuses a fourth case of this framing at\n"
           "`op_case_count_max` = 3, so these three sit exactly at the bound.\n",
           attn_element_count * 4u, attn_aux_count * 4u, attn_output_values * 4u,
           (unsigned) (attn_case_bytes * attn_case_count), attn_case_count);
    printf("\n## Serve profile (M3)\n\n");
    printf("The machine this runtime runs on serves the model with a quantized KV cache, and that\n"
           "changes which branch of `build_attn_mha` its own graph takes:\n\n");
    printf("fact | source\n");
    printf("--- | ---\n");
    printf("`\"--kv\", \"int8\"` in the serve args | `strata-iq3_s.json`, the `hip` backend profile\n");
    printf("`--kv int8` on the recorded command line | `strata-iq3_s.log`\n");
    printf("`--kv` is a program option | `src/program/generate.cpp:3731`\n");
    printf("its value reaches the KV types and the int8 path | `src/program/generate.cpp:4718-4731`\n");
    printf("a context defaults its K and V cache to `GGML_TYPE_F16` | "
           "`third_party/strata-llama/src/llama-context.cpp:3672-3673`\n");
    printf("it defaults flash attention to `LLAMA_FLASH_ATTN_TYPE_AUTO` | "
           "`third_party/strata-llama/src/llama-context.cpp:3661`\n");
    printf("a quantized V cache with flash attention off is refused, and AUTO turns it on | "
           "`third_party/strata-llama/src/llama-context.cpp:3732-3738`\n");
    printf("\nSo the served graph is the flash one: with a quantized V cache the AUTO default turns\n"
           "flash attention on, and `ggml_flash_attn_ext` at src/llama-graph.cpp:2632 is what that\n"
           "profile runs. This golden is the other branch, the non-flash one, because that is the\n"
           "branch whose arithmetic a port can reproduce operation for operation -- f32 K and V,\n"
           "one query token, a mask row of key values -- and it is the branch the M3 op is ported\n"
           "against. The K and V of these bytes are f32 for that reason; the served profile's\n"
           "`GGML_TYPE_F16` and `int8` caches are M4's subject.\n");
    printf("\nCases\n\n");
    printf("| file | op | `n_kv` | `query_pos` | mask rows 0..%u | input bytes | aux bytes | "
           "output bytes |\n", attn_rows - 1u);
    printf("| --- | --- | --- | --- | --- | --- | --- | --- |\n");
}

/* stdout: one row of that table, and the same claim in prose. */
static void print_attn_row(uint32_t case_index) {
    const struct attn_case * spec = attn_cases + case_index;
    printf("| dense_attn.bin | dense attention | `%u` | `%u` | %s | %u | %u | %u |\n", spec->n_kv,
           spec->query_pos, spec->mask_words, attn_element_count * 4u, attn_aux_count * 4u,
           attn_output_values * 4u);
    if (spec->n_kv == attn_rows) {
        printf("\nCase %u runs at position %u over all `%u` recorded key rows, and the mask of this\n"
               "case hides %u of them. Every output value is finite, and each of the %u query heads\n"
               "answers the KV head its group reads.\n",
               case_index, spec->query_pos, attn_rows, hidden_rows, attn_head_count);
        return;
    }
    printf("\nCase %u runs at position %u over `%u` of the `%u` recorded key rows: rows %u..%u of\n"
           "`K` and `V` are zeros the graph never reads, and the mask of this case hides %u of the\n"
           "`%u` rows. Every output value is finite, and each of the %u query heads answers the KV\n"
           "head its group reads.\n",
           case_index, spec->query_pos, spec->n_kv, attn_rows, spec->n_kv, attn_rows - 1u,
           hidden_rows, attn_rows, attn_head_count);
}

/* Writes the file: the three cases, and nothing else. */
static int write_attn_file(struct model * model, const uint32_t * reads) {
    char path[512];
    if (snprintf(path, sizeof(path), "%s/dense_attn.bin", model->out_dir) >= (int) sizeof(path)) {
        fprintf(stderr, "the path of dense_attn.bin does not fit the scratch buffer\n");
        return -1;
    }
    FILE * out = fopen(path, "wb");
    if (out == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    int failed = 0;
    for (uint32_t case_index = 0; case_index < attn_case_count && !failed; ++case_index) {
        draw_case(case_index);
        struct ggml_init_params params = {
            .mem_buffer = attn_context_buffer, .mem_size = attn_context_bytes, .no_alloc = false };
        struct ggml_context * ctx = ggml_init(params);
        assert(ctx != NULL); /* the 4 MiB arena of one case's graph */
        const int ran = graph_attention(ctx, attn_cases[case_index].n_kv, q_drawn, gate_drawn,
                                        k_drawn, v_drawn, mask_row, out_made) != 0;
        ggml_free(ctx);
        if (ran != 0) {
            fprintf(stderr, "case %u of the dense attention graph failed\n", case_index);
            failed = 1;
            break;
        }
        reference_attention(q_drawn, k_drawn, v_drawn, mask_row, gate_drawn,
                            attn_cases[case_index].n_kv, out_ref);
        for (uint32_t index = 0; index < attn_output_values; ++index) {
            assert(isfinite(out_made[index])); /* a non-finite output makes the tests vacuous */
        }
        print_attn_row(case_index);
        if (write_u32(out, attn_op_id) || write_u32(out, attn_element_count) ||
            write_u32(out, attn_aux_count) || write_u32(out, attn_output_values) ||
            fwrite(q_drawn, sizeof(float), attn_q_values, out) != attn_q_values ||
            fwrite(gate_drawn, sizeof(float), attn_gate_values, out) != attn_gate_values ||
            fwrite(k_drawn, sizeof(float), attn_kv_values, out) != attn_kv_values ||
            fwrite(v_drawn, sizeof(float), attn_kv_values, out) != attn_kv_values) {
            fprintf(stderr, "writing one dense-attention case failed\n");
            failed = 1;
            break;
        }
        /* The four counts of the aux section go out as f32 of their integer values, the way a
           conv case's kernel rows go out as f32; the mask follows them, and the reader compares
           them as f32. */
        float aux_f32[attn_aux_count];
        aux_f32[attn_scalar_head_count] = (float) attn_head_count;
        aux_f32[attn_scalar_kv_head_count] = (float) attn_kv_head_count;
        aux_f32[attn_scalar_n_kv] = (float) attn_cases[case_index].n_kv;
        aux_f32[attn_scalar_query_pos] = (float) attn_cases[case_index].query_pos;
        memcpy(aux_f32 + attn_mask_offset, mask_row, attn_mask_values * sizeof(float));
        if (fwrite(aux_f32, sizeof(float), attn_aux_count, out) != attn_aux_count ||
            fwrite(out_made, sizeof(float), attn_output_values, out) != attn_output_values) {
            fprintf(stderr, "writing one dense-attention case's aux or output section failed\n");
            failed = 1;
            break;
        }
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "cannot close %s: %s\n", path, strerror(errno));
        return -1;
    }
    (void) reads;
    return failed;
}

int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    struct attn_shape shape;
    int found = 0;
    for (uint32_t index = 0; index < model.shard_count && !found; ++index) {
        found = read_attn_parameters(model.gguf[index], model.architecture, &shape) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the attention widths of the architecture `%s`\n",
                model.architecture);
        model_close(&model);
        return 1;
    }
    assert(attn_head_count == shape.head_count);
    assert(attn_kv_head_count == shape.kv_head_count);
    assert(attn_head_elements == shape.key_length && attn_head_elements == shape.value_length);
    assert(attn_ratio == attn_head_count / attn_kv_head_count);

    /* The mapping first: the README prints what the probe measured, and a probe that grouped the
       heads another way stops the run before a byte is written. */
    uint32_t reads[attn_head_count];
    if (measure_head_map(reads) != 0) {
        model_close(&model);
        return 1;
    }
    /* The three cases first, so the README can print the largest ulp difference its own reference
       measured against ggml over all of them; `draw_case` seeds a stream of its own per case, so
       the writer's redraw of a case is the same operands. */
    uint32_t worst_ulp = 0u;
    for (uint32_t case_index = 0; case_index < attn_case_count; ++case_index) {
        draw_case(case_index);
        struct ggml_init_params params = {
            .mem_buffer = attn_context_buffer, .mem_size = attn_context_bytes, .no_alloc = false };
        struct ggml_context * ctx = ggml_init(params);
        assert(ctx != NULL); /* the 4 MiB arena of one case's graph */
        const int ran = graph_attention(ctx, attn_cases[case_index].n_kv, q_drawn, gate_drawn,
                                        k_drawn, v_drawn, mask_row, out_made) != 0;
        ggml_free(ctx);
        if (ran != 0) {
            fprintf(stderr, "case %u of the dense attention graph failed\n", case_index);
            model_close(&model);
            return 1;
        }
        reference_attention(q_drawn, k_drawn, v_drawn, mask_row, gate_drawn,
                            attn_cases[case_index].n_kv, out_ref);
        const uint32_t apart = largest_ulp_difference(out_made, out_ref);
        if (apart > worst_ulp) {
            worst_ulp = apart;
        }
    }
    print_attn_readme(&model, &shape, reads, worst_ulp);
    const int failed = write_attn_file(&model, reads);
    model_close(&model);
    return failed != 0;
}
