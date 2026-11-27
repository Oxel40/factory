/* gdn_step.c -- the DeltaNet recurrent step of the second golden framing's fourth case kind.

   The op is the autoregressive (recurrent) gated delta rule of one token of one layer, built out
   of plain ggml ops exactly as `llm_build_delta_net_base::build_delta_net_autoregressive` builds
   it at src/models/delta-net-base.cpp:289-371: a decay, two dot-products against the state, the
   rank-one update, and the read-out. The same function has a fused alternative,
   `build_delta_net_fused` at :373, whose `GGML_OP_GATED_DELTA_NET` node this file deliberately
   does not use: that node has no reference in this repository to port from, and the point of the
   golden is the arithmetic of the plain graph.

   Only the last dimension of the model's five operands is cut: one token, and a subset of the
   heads. `q` and `k` are recorded after the L2 norm the model applies at
   src/models/qwen4exp.cpp:956-957; `v` after its causal convolution at :943-947; `g` after
   `softplus(alpha + ssm_dt) * ssm_a` at :895-899, as a log decay; `beta` after its sigmoid at
   :888. The starting state is recorded as an operand of its own and drawn, so the recorded graph
   starts where the task says it starts -- at those five operands and a state -- and none of them
   is computed from a model tensor. The model's shards are read for their metadata only.

   The heads are recorded as a subset, and that subset is what pins the key-head mapping: the model
   tiles `q` and `k` up to the value-head count before this graph (src/models/qwen4exp.cpp:960-964),
   and 16 key heads over 48 value heads leaves no pair of value heads that shares a key head and
   differs in its neighbour, which is what a swapped pair of key heads would look like. 2 key heads
   and 6 value heads do: value heads 1 and 3 read key head 1 and not key head 0, and heads 2 and 4
   read key head 0. See the README section this program prints. */

#include "ops_common.h"

#include <stddef.h>

/* The four counts of one recurrent-step case of the second framing: `op_id`, `element_count`,
   `aux_count`, `output_count`. The id is the fourth of the framing's case kinds; the three others
   are 0 (mRoPE), 1 (the MoE router) and 2 (the causal conv1d). */
#define step_op_id           3u
/* Elements of one head of `q`, `k` and `v`, and one side of the square state: `ssm.state_size`
   (src/models/qwen4exp.cpp:35), asserted against the file's metadata below. */
#define step_head_size      128u
/* Key heads and value heads the file records. Both are subsets of the model's 16 and 48 -- see the
   comment at the head of the file for why the subset has to be 2 and 6 and not 16 and 48. */
#define step_key_heads        2u
#define step_value_heads      6u
/* Value heads per key head, in the model (48/16) and in the file (6/2): the factor the repeat at
   src/models/qwen4exp.cpp:962-963 multiplies the key heads by. */
#define step_heads_per_key    3u
/* The model's own head counts, asserted against the file's metadata: `ssm.group_count` for the key
   heads and `ssm.time_step_rank` for the value heads (src/models/qwen4exp.cpp:34,36). */
#define step_key_heads_full  16u
#define step_value_heads_full 48u

/* Elements of one case's input section: `q` and `k` at the recorded key-head count, `v` at the
   value-head count, and the starting state, one square block of the head size per value head. */
#define step_key_elements    (step_key_heads * step_head_size)                    /* 256 */
#define step_v_elements      (step_value_heads * step_head_size)                  /* 768 */
#define step_state_head_elements (step_head_size * step_head_size)                /* 16 384 */
#define step_state_elements  (step_value_heads * step_state_head_elements)        /* 98 304 */
#define step_input_elements  (2u * step_key_elements + step_v_elements + step_state_elements)
/* The two per-value-head gates, in the second section because their length -- the value-head count
   -- is a length no row of the first section has: every row there is `step_head_size` long. */
#define step_aux_elements    (2u * step_value_heads)                              /* 12 */
/* The output section: the read-out `o` of one token, and the state the step leaves behind. */
#define step_output_elements (step_v_elements + step_state_elements)              /* 99 072 */
/* Bytes of one case header of the second framing: four little-endian `uint32_t`. */
#define step_header_bytes 16u
/* Cases this file writes, the number `sample.zig` calls `op_case_count`. */
#define step_case_count   2u
/* The three byte totals of one case, at the framing's 4 bytes per value and 16 header bytes. */
#define step_case_bytes (step_header_bytes + (step_input_elements + step_aux_elements + \
                                              step_output_elements) * 4u)

/* The two rng streams of the two cases, after the case table's, the rope pair's, the router's and
   the conv pair's. */
#define step_stream_base (2u * first_framing_case_count + 5u)
/* The drawn scales of `v` and of the starting state. Units: f32 values. They stand for the model's
   `v` after its convolution and its recurrent state after a prefix of the sequence, both O(10). */
#define step_draw_scale 8.0
/* The drawn range of the log decay `g`, and of `beta`, the output of a sigmoid. Units: f32 values.
   `g` is a log decay, so it is drawn non-positive and `exp(g)` lands in (0, 1]. */
#define step_decay_span 4.0
/* Scratch of one case: the five operands, the state before and after, and the ggml arena. The state
   of one case is 98 304 f32, and the graph holds six such tensors at once (the state, its decay,
   the two products against it, the tiled key head and the updated state), so the arena is sized
   for six of them twice over. */
#define step_context_bytes (8u << 20)
#define step_work_bytes    (1u << 20)

/* The five operands of one case and the state it starts from, as the file holds them. */
static float q_drawn[step_key_elements];
static float k_drawn[step_key_elements];
static float v_drawn[step_v_elements];
static float g_drawn[step_value_heads];
static float beta_drawn[step_value_heads];
static float state_before[step_state_elements];
/* What the graph wrote: the read-out of one token, and the state after the step. */
static float o_made[step_v_elements];
static float state_after[step_state_elements];

static uint8_t step_context_buffer[step_context_bytes];

/* The model's four recurrent widths, read from the metadata the way the model reads them at
   src/models/qwen4exp.cpp:33-37. `inner_size` is asserted equal to state_size x time_step_rank
   at src/models/qwen4exp.cpp:878, where `head_v_dim` (:872) is state_size and `num_v_heads`
   (:871) is time_step_rank. The state is its own shape: head_v_dim x head_v_dim per value
   head, the reshape at src/models/qwen4exp.cpp:917. */
struct step_shape {
    uint32_t state_size;     /* one side of the square state, and one head of q, k and v */
    uint32_t group_count;    /* key heads of the full layer */
    uint32_t time_step_rank; /* value heads of the full layer */
    uint32_t inner_size;     /* state_size x time_step_rank */
};

/* Reads the four widths and refuses a model they do not describe. Returns 0 when `shape` holds
   them, -1 with the reason on stderr. */
static int read_step_parameters(const struct gguf_context * ctx, const char * architecture,
                                struct step_shape * shape) {
    const char * name[4] = { "state_size", "group_count", "time_step_rank", "inner_size" };
    uint32_t * field[4] = { &shape->state_size, &shape->group_count, &shape->time_step_rank,
                            &shape->inner_size };
    char key[128];
    for (unsigned index = 0; index < 4u; ++index) {
        snprintf(key, sizeof key, "%s.ssm.%s", architecture, name[index]);
        if (!meta_u32(ctx, key, field[index])) {
            fprintf(stderr, "no shard carries an integer %s\n", key);
            return -1;
        }
    }
    if (shape->state_size != step_head_size || shape->group_count != step_key_heads_full ||
        shape->time_step_rank != step_value_heads_full) {
        fprintf(stderr, "%s is a model with state_size=%" PRIu32 ", group_count=%" PRIu32
                        ", time_step_rank=%" PRIu32 ", not the 128, 16 and 48 this file records\n",
                architecture, shape->state_size, shape->group_count,
                shape->time_step_rank);
        return -1;
    }
    if (shape->inner_size != step_head_size * step_value_heads_full) {
        fprintf(stderr, "%s.ssm.inner_size is %" PRIu32 ", not state_size x time_step_rank = %u\n",
                architecture, shape->inner_size, step_head_size * step_value_heads_full);
        return -1;
    }
    return 0;
}

/* The two per-head gates, as exact binary values rather than the 53-bit quotient `rng_unit`
   returns: `rng_fill`'s spread assert prices a draw over a tenth of its scale and would refuse a
   fill of only six values. `g` is a log decay in [-step_decay_span, 0]; `beta` lies in [0, 1), the
   range a sigmoid's output lies in. */
static void draw_gates(float * g, float * beta) {
    for (unsigned h = 0; h < step_value_heads; h++) {
        g[h] = -((float) (rng_u64() & 0x3ffull) / 256.0f);
        beta[h] = (float) (rng_u64() & 0x7ffull) / 2048.0f;
    }
}

/* Draws the operands of one case: `q` and `k` per head after an L2 norm, `v`, the two gates, and
   the starting state. The norm is the one `build_gdn_l2_norm` applies -- `ggml_rms_norm` scaled by
   1/sqrt(ne[0]) (src/models/models.h:14-18), which leaves a vector of Euclidean length 1 -- and it
   is applied to each recorded head on its own, which is what a norm over the row dimension of a
   [head_size, heads, 1, 1] view does. */
static void draw_inputs(float * q, float * k, float * v, float * g, float * beta, float * state,
                        int state_drawn) {
    rng_fill(q, step_key_elements, step_draw_scale);
    rng_fill(k, step_key_elements, step_draw_scale);
    for (unsigned h = 0; h < step_key_heads; h++) {
        for (unsigned which = 0; which < 2u; which++) {
            float * head = (which == 0u ? q : k) + h * step_head_size;
            float sum = 0.0f;
            for (unsigned i = 0; i < step_head_size; i++) {
                sum += head[i] * head[i];
            }
            assert(sum > 0.0f); /* a head of all zeros has no L2 norm to record */
            const float length = sqrtf(sum);
            for (unsigned i = 0; i < step_head_size; i++) {
                head[i] /= length;
            }
        }
    }
    rng_fill(v, step_v_elements, step_draw_scale);
    draw_gates(g, beta);
    if (state_drawn) {
        rng_fill(state, step_state_elements, step_draw_scale);
    } else {
        memset(state, 0, step_state_elements * sizeof(float));
    }
}

/* The graph of one token of the recurrent step, and the two arrays the file records from it.
   `tiled` counts the elements of the repeated `q` and `k` that are the recorded head they have to
   be; the assert below is what makes the head mapping a fact of this file. Returns 0, or -1 with
   the reason on stderr. */
static int run_step_case(const float * q, const float * k, const float * v, const float * g,
                         const float * beta, const float * state, float * o, float * state_out) {
    struct ggml_init_params params = {
        /* .mem_size   = */ step_context_bytes,
        /* .mem_buffer = */ step_context_buffer,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init refused the %u MiB arena of one recurrent-step case\n",
                step_context_bytes >> 20);
        return -1;
    }
    /* The five operands, laid out as the views of src/models/qwen4exp.cpp:931,937,943,885,902 lay
       them out for one token: [head_size, heads, 1, 1] for q, k and v, [1, heads, 1, 1] for the two
       gates. The state is the reshape at :917, [head_size, head_size, heads, 1]. */
    struct ggml_tensor * q_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, step_head_size,
                                                  step_key_heads, 1, 1);
    struct ggml_tensor * k_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, step_head_size,
                                                  step_key_heads, 1, 1);
    struct ggml_tensor * v_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, step_head_size,
                                                  step_value_heads, 1, 1);
    struct ggml_tensor * g_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, step_value_heads, 1, 1);
    struct ggml_tensor * b_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, step_value_heads, 1, 1);
    struct ggml_tensor * s_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, step_head_size,
                                                  step_head_size, step_value_heads, 1);
    assert((uint64_t) ggml_nelements(q_t) == step_key_elements);
    assert((uint64_t) ggml_nelements(k_t) == step_key_elements);
    assert((uint64_t) ggml_nelements(v_t) == step_v_elements);
    assert((uint64_t) ggml_nelements(g_t) == step_value_heads);
    assert((uint64_t) ggml_nelements(b_t) == step_value_heads);
    assert((uint64_t) ggml_nelements(s_t) == step_state_elements);
    memcpy(q_t->data, q, step_key_elements * sizeof(float));
    memcpy(k_t->data, k, step_key_elements * sizeof(float));
    memcpy(v_t->data, v, step_v_elements * sizeof(float));
    memcpy(g_t->data, g, step_value_heads * sizeof(float));
    memcpy(b_t->data, beta, step_value_heads * sizeof(float));
    memcpy(s_t->data, state, step_state_elements * sizeof(float));

    /* The caller's tiling, src/models/qwen4exp.cpp:960-964: `if (num_k_heads != num_v_heads)` the
       model repeats q and k to [head_k_dim, num_v_heads, n_seq_tokens, n_seqs]. With the recorded
       counts this is the same multiply the model does, 16 -> 48 here and 2 -> 6 there, and it is
       the node that decides which key head a value head reads. */
    assert(step_value_heads % step_key_heads == 0u);
    struct ggml_tensor * q_rep = ggml_repeat_4d(ctx, q_t, step_head_size, step_value_heads, 1, 1);
    struct ggml_tensor * k_rep = ggml_repeat_4d(ctx, k_t, step_head_size, step_value_heads, 1, 1);
    assert((uint64_t) ggml_nelements(q_rep) == step_v_elements);
    assert((uint64_t) ggml_nelements(k_rep) == step_v_elements);
    assert(ggml_is_contiguous(q_rep) && ggml_is_contiguous(k_rep));
    q_t = q_rep;
    k_t = k_rep;

    /* The graph, node for node as build_delta_net_autoregressive builds it. */
    const float scale = 1.0f / sqrtf((float) step_head_size); /* delta-net-base.cpp:319 */
    q_t = ggml_scale(ctx, q_t, scale);                           /* :321 */
    q_t = ggml_permute(ctx, q_t, 0, 2, 1, 3);                    /* :323 */
    k_t = ggml_permute(ctx, k_t, 0, 2, 1, 3);                    /* :324 */
    v_t = ggml_permute(ctx, v_t, 0, 2, 1, 3);                    /* :325 */
    g_t = ggml_reshape_4d(ctx, g_t, 1, 1, step_value_heads, 1);  /* :335 */
    b_t = ggml_reshape_4d(ctx, b_t, 1, 1, step_value_heads, 1);  /* :336 */
    g_t = ggml_exp(ctx, g_t);                                    /* :339 */
    s_t = ggml_mul(ctx, s_t, g_t);                               /* :340 */
    struct ggml_tensor * sk = ggml_sum_rows(ctx, ggml_mul(ctx, s_t, k_t)); /* :344-345 */
    struct ggml_tensor * d = ggml_sub(ctx, v_t, ggml_transpose(ctx, sk));  /* :349-350 */
    d = ggml_mul(ctx, d, b_t);                                   /* :350 */
    d = ggml_transpose(ctx, d);                                  /* :354 */
    k_t = ggml_repeat(ctx, k_t, s_t);                             /* :358 */
    s_t = ggml_add(ctx, s_t, ggml_mul(ctx, k_t, d));              /* :359-361 */
    struct ggml_tensor * o_t = ggml_sum_rows(ctx, ggml_mul(ctx, s_t, q_t)); /* :365-366 */
    o_t = ggml_permute(ctx, o_t, 2, 0, 1, 3);                     /* :368 */
    struct ggml_tensor * s_out = s_t;

    static uint8_t work_storage[step_work_bytes];
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, o_t);
    ggml_build_forward_expand(graph, s_out);
    const struct ggml_cplan planned = ggml_graph_plan(graph, 1, NULL); // one thread, no pool
    if (planned.work_size > step_work_bytes) {
        fprintf(stderr, "the recurrent-step graph needs %zu work bytes, the buffer holds %u\n",
                planned.work_size, step_work_bytes);
        ggml_free(ctx);
        return -1;
    }
    struct ggml_cplan plan = planned;
    plan.work_data = work_storage;
    const enum ggml_status status = ggml_graph_compute(graph, &plan);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "the recurrent-step graph answered %d\n", (int) status);
        ggml_free(ctx);
        return -1;
    }
    assert(ggml_graph_n_nodes(graph) == 22); // the twenty-two nodes of the graph above
    /* The read-out is the permuted view of ggml_sum_rows' result; ggml_permute copies nothing
       (ggml/src/ggml.c:3897 builds a view), so those bytes are head-major blocks of
       `step_head_size`, the order the file records them in. */
    assert((uint64_t) ggml_nelements(o_t) == step_v_elements);
    assert((uint64_t) ggml_nbytes(o_t) == step_v_elements * sizeof(float));
    memcpy(o, o_t->data, step_v_elements * sizeof(float));
    /* The head mapping, checked against the recorded heads: value head h of the repeated tensor is
       recorded key head h mod step_key_heads, element for element. This is the fact the README
       states, and the generator refuses a repeat whose tiling order is not that. */
    const float * q_tiled = (const float *) q_rep->data;
    const float * k_tiled = (const float *) k_rep->data;
    uint64_t tiled = 0u;
    for (unsigned h = 0; h < step_value_heads; ++h) {
        for (unsigned i = 0; i < step_head_size; ++i) {
            const unsigned key_head = h % step_key_heads;
            tiled += (q_tiled[h * step_head_size + i] == q[key_head * step_head_size + i])
                         ? 1u : 0u;
            tiled += (k_tiled[h * step_head_size + i] == k[key_head * step_head_size + i])
                         ? 1u : 0u;
        }
    }
    assert(tiled == 2u * step_v_elements);
    assert((uint64_t) ggml_nelements(s_out) == step_state_elements);
    memcpy(state_out, s_out->data, step_state_elements * sizeof(float));

    ggml_free(ctx);
    return 0;
}

/* stdout: the README section of this file -- its heading, what each of its five operands is and
   which model line builds each of them, the head mapping, the byte map, and one line per case. */
static void print_step_readme(const struct model * model, const struct step_shape * shape) {
    printf("\n## DeltaNet recurrent step (the second framing's fourth case kind)\n\n");
    printf("`gdn_step.bin` holds one token of the recurrent (autoregressive) gated delta rule of\n"
           "one layer, in the same framing: `uint32_t op_id = 3`, `uint32_t element_count`,\n"
           "`uint32_t aux_count` and `uint32_t output_count`, then that many little-endian f32 in\n"
           "three sections. The graph is the plain ggml one that\n"
           "`llm_build_delta_net_base::build_delta_net_autoregressive` builds at\n"
           "src/models/delta-net-base.cpp:289-371 -- scale, permute, reshape, `ggml_exp`, `ggml_mul`,\n"
           "`ggml_sum_rows`, `ggml_sub`, `ggml_transpose`, `ggml_repeat`, `ggml_add` and one more\n"
           "`ggml_permute`. The fused alternative of the same function,\n"
           "`build_delta_net_fused` at :373, whose node is `GGML_OP_GATED_DELTA_NET`, builds none of\n"
           "these bytes: this repository has no reference implementation of that node to port from,\n"
           "so the fused path is the one op this golden deliberately does not use.\n");
    printf("\nThe widths are the model's, read from its metadata: head size `%u` is\n"
           "`%s.ssm.state_size`, key heads `%u` is `%s.ssm.group_count` and value heads `%u` is\n"
           "`%s.ssm.time_step_rank` (src/models/qwen4exp.cpp:33-37). The file records a subset of\n"
           "the heads -- `%u` key heads and `%u` value heads, of the model's `%u` and `%u` -- because\n"
           "the model's own ratio of `%u` value heads per key head is what the subset keeps, and a\n"
           "recorded layer of all `%u` key heads and all `%u` value heads would cost `%u` MiB of f32\n"
           "for the state alone. What the subset must keep is the mapping, so it takes the smallest\n"
           "number of key heads that has a neighbour pair, and `%u` value heads per key head:\n",
           shape->state_size, model->architecture, shape->group_count, model->architecture,
           shape->time_step_rank, model->architecture, step_key_heads, step_value_heads,
           shape->group_count, shape->time_step_rank, step_heads_per_key, step_key_heads_full,
           step_value_heads_full, (unsigned) (step_head_size * step_head_size *
                                              step_value_heads_full * 4u / 1048576u),
           step_heads_per_key);
    printf("\n    value head h of the file reads key head h mod %u\n\n", step_key_heads);
    printf("That is the model's mapping: src/models/qwen4exp.cpp:960-964 repeats `q` and `k` from\n"
           "`%u` key heads to `%u` value heads -- `ggml_repeat` of a [head_k_dim, %u, n_seq_tokens,\n"
           "n_seqs] view to a [head_k_dim, %u, n_seq_tokens, n_seqs] one -- and ggml's repeat kernel\n"
           "nests `k1` over the source's head count and `i1` over the repeat count and writes the\n"
           "copy of source head `k1` at head `i1 * ne01 + k1` (ggml/src/ggml-cpu/ops.cpp:1723-1732),\n"
           "so value head `h` is key head `h mod %u`\n"
           "and not `h / %u`: with 16 and 48 the model's value heads 0 and 1 both read key head 0,\n"
           "and no pair of value heads differs in its key head while its neighbour agrees, which is\n"
           "the shape of a swapped pair of key heads. With `%u` and `%u` the file keeps that shape:\n"
           "value heads 1 and 3 read key head 1 while their neighbours 0, 2 and 4 read key head 0.\n"
           "`run_step_case` refuses a repeat whose tiling is not that mapping,\n"
           "element for element, over all `%u` elements of both repeated tensors.\n",
           shape->group_count, shape->time_step_rank, shape->group_count, shape->time_step_rank,
           step_key_heads, step_heads_per_key, step_key_heads, step_value_heads,
           2u * step_v_elements);
    printf("\nThe starting state is an operand of its own and is drawn, so the recorded graph starts\n"
           "at the five operands and a state: `q` and `k` after the L2 norm of\n"
           "src/models/qwen4exp.cpp:956-957, `v` after its convolution at :943-947, `g` as a log\n"
           "decay after `softplus(alpha + ssm_dt) * ssm_a` at :895-899, `beta` after its sigmoid at\n"
           ":888,\n"
           "and the state as the reshape at :917. None of the five is read from a model tensor; the\n"
           "shards are opened for their metadata only.\n");
    printf("\nInput section, `%u` f32, in this order and at these element offsets: `q` at 0, `%u` key\n"
           "heads x `%u` elements; `k` at %u; `v` at %u, `%u` value heads x `%u`; the starting state\n"
           "at %u, one `%u` x `%u` block per value head at `h * %u`. `g` and `beta`, `%u` f32, sit in\n"
           "the second section because their length -- the value-head count -- is a length no row of\n"
           "the first section has: every row there is `%u` long. Output section, `%u` f32: `o` at 0,\n"
           "then the state after the step at %u, same blocks. Within a state block the first index is\n"
           "the fastest: element `r + c * %u` of the block is state[row r][column c], which is the\n"
           "memory order of the `[head_v_dim, head_v_dim, num_v_heads, n_seqs]` reshape at :917 and\n"
           "of every elementwise op on it.\n",
           step_input_elements, step_key_heads, step_head_size, step_key_elements,
           2u * step_key_elements, step_value_heads, step_head_size,
           2u * step_key_elements + step_v_elements, step_head_size, step_head_size,
           step_state_head_elements, step_aux_elements, step_head_size, step_output_elements,
           step_v_elements, step_head_size);
    printf("\nEach case draws its operands from a rng stream of its own -- %u plus the seed for case\n"
           "0 and %u plus the seed for case 1, both after the earlier generators' streams -- so the\n"
           "two cases differ in every operand and not only in the starting state: case 0 starts from\n"
           "a state of all zeros and case 1 from a drawn one. The zero case exists so a state update\n"
           "that leaves its input alone cannot pass: it has to move from an all-zero state. The drawn\n"
           "values are uniform in (%g, %g) for `q`, `k`, `v` and the state -- each head of `q` and\n"
           "`k` is then divided by its own Euclidean length, as `build_gdn_l2_norm` leaves a vector\n"
           "of length 1 (src/models/models.h:14-18) -- `g` is uniform over multiples of 1/256 in\n"
           "[-%g, 0], a log decay whose `exp` lands in (0, 1], and `beta` is uniform over multiples\n"
           "of 1/2048 in [0, 1), the range a sigmoid's output lies in.\n",
           step_stream_base, step_stream_base + 1u, (double) -step_draw_scale,
           (double) step_draw_scale, (double) step_decay_span);
    printf("\nThe step scale is `1/sqrt(head_size)` at delta-net-base.cpp:319, and the sums are\n"
           "`ggml_sum_rows`'s own: it sums a row with `ggml_vec_sum_f32`, one thread, in element\n"
           "order (ggml/src/ggml-cpu/ops.cpp:1460-1491), so `sum_rows(s * k)[c]` is\n"
           "`sum over r of state[r][c] * k[r]` in `r = 0..%u`. `exp` is `ggml_vec_exp_f32`'s `expf`\n"
           "(ggml/src/ggml-cpu/vec.h:956) at the SSE2 baseline the run pins, which need not round as\n"
           "an implementation of its own does; the comparison tests of `gdn_step_test.zig` re-derive\n"
           "the step in f32 and count the ulp difference per element against the bound they name.\n",
           step_head_size);
    printf("\nOne case costs 16 + %u + %u + %u bytes, so the file costs %u bytes for its %u\n"
           "cases.\n",
           step_input_elements * 4u, step_aux_elements * 4u, step_output_elements * 4u,
           (unsigned) step_case_bytes, step_case_count);
    printf("\nrng stream | starting state | input section bytes | output section bytes | o + state ulp\n");
    printf("--- | --- | --- | --- | ---\n");
}

/* stdout: one row of that table, and the same claim in prose. */
static void print_step_case(unsigned case_index, const char * state_words) {
    printf("| %u | %s | %u | %u |\n", step_stream_base + case_index, state_words,
           step_input_elements * 4u, step_output_elements * 4u);
    printf("\nCase %u starts from a state that is %s; the same `%u` x `%u` blocks follow the three\n"
           "operands at input element %u, and the state the step leaves behind follows `o` at output\n"
           "element %u. Every value the file holds is finite and every gate is inside its range: `g`\n"
           "in [-%g, 0], `beta` in [0, 1).\n",
           case_index, state_words, step_head_size, step_head_size,
           2u * step_key_elements + step_v_elements, step_v_elements, (double) step_decay_span);
}

/* One case: the four counts of the second framing and its three sections, in the order the README
   of this file prints. Returns 0, or 1 when a write fails. */
static int write_step_case(FILE * out, const float * q, const float * k, const float * v,
                           const float * g, const float * beta, const float * state,
                           const float * o, const float * state_after) {
    for (unsigned index = 0; index < step_v_elements; ++index) {
        assert(isfinite(o[index])); /* a non-finite output would make the test comparisons vacuous */
    }
    for (unsigned index = 0; index < step_state_elements; ++index) {
        assert(isfinite(state_after[index]));
    }
    if (write_u32(out, step_op_id) || write_u32(out, step_input_elements) ||
        write_u32(out, step_aux_elements) || write_u32(out, step_output_elements) ||
        fwrite(q, sizeof(float), step_key_elements, out) != step_key_elements ||
        fwrite(k, sizeof(float), step_key_elements, out) != step_key_elements ||
        fwrite(v, sizeof(float), step_v_elements, out) != step_v_elements ||
        fwrite(state, sizeof(float), step_state_elements, out) != step_state_elements ||
        fwrite(g, sizeof(float), step_value_heads, out) != step_value_heads ||
        fwrite(beta, sizeof(float), step_value_heads, out) != step_value_heads ||
        fwrite(o, sizeof(float), step_v_elements, out) != step_v_elements ||
        fwrite(state_after, sizeof(float), step_state_elements, out) != step_state_elements) {
        fprintf(stderr, "writing one recurrent-step case failed\n");
        return 1;
    }
    return 0;
}

/* Writes the file: the two cases, and nothing else. */
static int write_step_file(struct model * model) {
    char path[512];
    if (snprintf(path, sizeof(path), "%s/gdn_step.bin", model->out_dir) >= (int) sizeof(path)) {
        fprintf(stderr, "the path of gdn_step.bin does not fit the scratch buffer\n");
        return -1;
    }
    FILE * out = fopen(path, "wb");
    if (out == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    int failed = 0;
    for (unsigned index = 0; index < step_case_count && !failed; ++index) {
        rng_seed_stream(rng_seed + step_stream_base + index); /* one stream per case */
        draw_inputs(q_drawn, k_drawn, v_drawn, g_drawn, beta_drawn, state_before, index != 0u);
        if (run_step_case(q_drawn, k_drawn, v_drawn, g_drawn, beta_drawn, state_before, o_made,
                          state_after) != 0) {
            failed = 1;
            break;
        }
        print_step_case(index, index == 0u ? "all zeros" : "drawn values");
        failed = write_step_case(out, q_drawn, k_drawn, v_drawn, g_drawn, beta_drawn, state_before,
                                 o_made, state_after);
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "cannot close %s: %s\n", path, strerror(errno));
        return -1;
    }
    return failed;
}

int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    struct step_shape shape;
    int found = 0;
    for (uint32_t index = 0; index < model.shard_count && !found; ++index) {
        found = read_step_parameters(model.gguf[index], model.architecture, &shape) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the recurrent widths of the architecture `%s`\n",
                model.architecture);
        model_close(&model);
        return 1;
    }
    /* The subset's shape: the same ratio of value heads to key heads as the full layer, at least
       two key heads so some pair of value heads has a neighbour that reads a different key head,
       and at least three value heads per key head. */
    assert(step_key_heads >= 2u && step_key_heads <= step_key_heads_full);
    assert(step_value_heads >= 3u * step_key_heads);
    assert(step_value_heads % step_key_heads == 0u);
    assert(step_value_heads_full % step_key_heads_full == 0u);
    assert(step_value_heads / step_key_heads == step_value_heads_full / step_key_heads_full);
    assert(step_value_heads / step_key_heads == step_heads_per_key);

    print_step_readme(&model, &shape);
    const int failed = write_step_file(&model);
    model_close(&model);
    return failed != 0;
}
