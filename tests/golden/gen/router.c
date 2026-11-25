/* Golden MoE router output: tests/golden/ops/router.bin, the second case kind of the second
 * framing, and the README section that records the gating metadata, the two sources of its logits
 * and the tie between them. The gating is `ggml_soft_max`, `ggml_argsort_top_k`, `ggml_get_rows`,
 * `ggml_sum_rows`, `ggml_clamp` and `ggml_div`, run by `ggml_graph_compute`; the model reads, the
 * ggml run and the pinned flags live in `ops_common.h` and `run.sh`.
 *
 * Usage: router OUT_DIR SHARD... */

#include "ops_common.h"

/* The MoE router golden: the top-k gating of `build_moe_ffn` (src/llama-graph.cpp) for one token of
 * `qwen4exp`'s MoE, starting from the expert logits. The router's own weight tensor,
 * `blk.0.ffn_gate_inp.weight`, is 512 x 2560 bf16 = 2 621 440 bytes, more than half of the
 * 4 194 304-byte budget the op golden files share (`op_file_bytes_max` of
 * tests/golden/ops_test.zig) and wider than the widest golden file in the directory, so the file
 * records the logits and the gating's two outputs and not the weights that made the logits. Case 0's logits are ggml's `ggml_mul_mat` of that tensor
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
#define router_stream (2u * first_framing_case_count + 2u)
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
           "= 2 621 440\nbytes, more than half of the 4 194 304-byte budget the op golden files "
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


int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    int failed = write_router_file(model.out_dir, model.gguf, model.file, model.shard_count,
                                   model.architecture, work_buffer, sizeof work_buffer) != 0;
    model_close(&model);
    return failed;
}
