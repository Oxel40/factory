/* ple_rows.c -- the PLE n-gram row lookup of milestone M2: the token ids a case carries and the
   shared-table row indices Strata computes for them.

   The rows are the only golden of tests/golden/ops/ that no ggml graph made. Strata gathers them
   with `ggml_get_rows` (src/models/qwen4exp.cpp:1199), but the *indices* are host-side integer
   arithmetic, because "ggml has no int64 and no xor" (:1038-1040): for each token the n-gram
   window is mixed into one u64 and reduced per head,
   `row = (ctx[0]*m[0] ^ ... ^ ctx[n-1]*m[n-1]) % vocab[h] + offset[h]`, exactly the assignment at
   :1120-1121. This file ports that loop -- the reference cannot be called from here, because it is
   the `set_input` method of a graph object (:1066) reading a KV cache for its predecessors
   (`mctx->get_prev_tokens`, :1091-1096) and the shards carry no per-token history to hand it. The
   window rule is ported with it: the token itself, then its predecessors newest-first, a missing
   predecessor or an EOS at or before one of them reading as EOS (:1099-1108).

   The metadata the hash needs is read from the shards and written into the golden itself, so the
   test that checks the rows reads no model: n-gram size, heads per n-gram, the EOS token id, the
   n-gram layer multipliers and the two per-head arrays of head offset and head vocab size. The
   keys and their validation are the model loader's: the four scalars at
   src/models/qwen4exp.cpp:85-88, `ple_n_heads = (ngram_size - 1) * heads_per_ngram` at :95, the
   three array lengths at :104-106 and the int32 range check at :115-121. All three arrays are
   uint64 arrays in the shard, and this file reads them at that width; so does the loader, which
   reads the two head arrays into uint64 locals at :110-114, range-checks them at :115-121 and only
   then narrows them to the uint32 `ple_head_offsets` and `ple_head_vocab_sizes` of
   llama-hparams.h:322-323, while `ple_layer_multipliers` stays uint64 (llama-hparams.h:320). The
   golden keeps the width the shard stores.

   Usage: ple_rows OUT_DIR SHARD... */

#include "ops_common.h"

/* The case kind this file declares. The second framing's kinds are 0 (mRoPE), 1 (the MoE router),
   2 (the causal conv1d), 3 (the recurrent step), 4 (the dense gated attention) and 5 (the
   hyper-connection mix); this file is a framing of its own, and its id is the next number so that
   neither framing can read the other's cases by accident. */
#define ple_op_id 6u

/* Tokens per case and the number of cases this file writes. Units: tokens, cases. The 12-token case
   is the long one: it holds an EOS in the middle of its window and three repeats of one pair. */
#define ple_case_count 4u
#define ple_token_max 12u

/* The two ranges Strata caps the parameters at: LLAMA_MAX_PLE_NGRAM and LLAMA_MAX_PLE_HEADS of
   src/llama-hparams.h:13-14, the array sizes `ple_layer_multipliers`, `ple_head_offsets` and
   `ple_head_vocab_sizes` are declared with. The arrays here are that wide so a model at the cap is
   read and refused by the checks below rather than overrun. */
#define ple_ngram_max 8u
#define ple_head_max 64u

/* The highest token id this file records, and the vocabulary size it is checked against: the id
   `tokenizer.ggml.tokens` counts, so the top id is the last id of the model's vocabulary. */
#define ple_token_top 248319u

/* The PLE parameters of the model, as the golden records them. */
struct ple_params {
    uint32_t ngram_size;                            /* qwen4exp.ple.ngram_size */
    uint32_t heads_per_ngram;                       /* qwen4exp.ple.heads_per_ngram */
    uint32_t n_heads;                               /* (ngram_size - 1) * heads_per_ngram */
    uint64_t eos_token_id;                          /* qwen4exp.ple.eos_token_id */
    uint64_t multipliers[ple_ngram_max];            /* qwen4exp.ple.layer_multipliers */
    uint64_t offsets[ple_head_max];                 /* qwen4exp.ple.head_offsets */
    uint64_t vocab_sizes[ple_head_max];             /* qwen4exp.ple.head_vocab_sizes */
};

/* The token ids of one case, in sequence order: the token at index i sits at position i of a
   sequence that starts there, which is what makes its predecessors defined by the case itself. */
static const uint32_t case_tokens[ple_case_count][ple_token_max] = {
    { 248319 },      /* case 0: one token, so both predecessors are missing and read as EOS */
    { 248044, 248319 }, /* case 1: an EOS first, and the token that follows it */
    { 248319, 248318, 248044, 248319, 248318, 7, 248319, 248318, 0, 2, 248319, 248319 },
    { 248319, 248319, 248319 }, /* case 3: one id repeated, at the top of the vocabulary */
};
static const uint32_t case_token_count[ple_case_count] = { 1u, 2u, 12u, 3u };

/* The rows of one case: `token_count * n_heads` int32 row indices, in the order the reference
   writes its index array -- token-major, and within a token the heads of the 2-gram first. */
static int32_t case_rows[ple_case_count][ple_token_max * ple_head_max];

/* The vocabulary size of the shard, `tokenizer.ggml.tokens`' length, or 0 when it carries no such
   key. The case ids are checked against it so that "near the top of the vocabulary" is a measured
   sentence about this model and not about the number written above. */
static uint32_t vocab_size;

/* One `count`-element uint64 array of `key`, as the shard stores it. Returns 0 when the key is
   absent, is not an array, is not an array of uint64, or has another length -- the length check is
   `qwen4exp_require_arr_len` of src/models/qwen4exp.cpp:104-106 at this width. */
static int meta_u64_array(const struct gguf_context * ctx, const char * key, uint64_t * out,
                          uint32_t count) {
    const int64_t key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, key_id) != GGUF_TYPE_UINT64 ||
        gguf_get_arr_n(ctx, key_id) != (int64_t) count) {
        return 0;
    }
    const uint64_t * values = (const uint64_t *) gguf_get_arr_data(ctx, key_id);
    for (uint32_t index = 0; index < count; ++index) {
        out[index] = values[index];
    }
    return 1;
}

/* The parameters of the architecture `architecture`, read and checked the way the model loader
   checks them. Returns 0 when this shard carries the whole set and it fits the ranges, -1 when it
   does not, with the reason on stderr. */
static int read_ple_parameters(const struct gguf_context * ctx, const char * architecture,
                               struct ple_params * params) {
    char key[128];
    const int found =
        snprintf(key, sizeof key, "%s.ple.ngram_size", architecture) < (int) sizeof key &&
        meta_u32(ctx, key, &params->ngram_size) &&
        snprintf(key, sizeof key, "%s.ple.heads_per_ngram", architecture) < (int) sizeof key &&
        meta_u32(ctx, key, &params->heads_per_ngram);
    if (!found) {
        fprintf(stderr, "no shard carries an integer %s\n", key);
        return -1;
    }
    /* `ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram`, qwen4exp.cpp:95. The two counts
       are read before the multiply because a ngram_size of 0 would wrap the unsigned difference. */
    if (params->ngram_size < 2u || params->ngram_size > ple_ngram_max) {
        fprintf(stderr, "PLE n-gram size %" PRIu32 " is out of the range 2..%" PRIu32 "\n",
                params->ngram_size, ple_ngram_max);
        return -1;
    }
    params->n_heads = (params->ngram_size - 1u) * params->heads_per_ngram;
    if (params->n_heads == 0u || params->n_heads > ple_head_max) {
        fprintf(stderr, "PLE head count %" PRIu32 " is out of range\n", params->n_heads);
        return -1;
    }
    uint32_t eos = 0u;
    if (snprintf(key, sizeof key, "%s.ple.eos_token_id", architecture) >= (int) sizeof key ||
        !meta_u32(ctx, key, &eos)) {
        fprintf(stderr, "no shard carries an integer %s\n", key);
        return -1;
    }
    params->eos_token_id = eos;
    if (snprintf(key, sizeof key, "%s.ple.layer_multipliers", architecture) >= (int) sizeof key ||
        !meta_u64_array(ctx, key, params->multipliers, params->ngram_size)) {
        fprintf(stderr, "no shard carries a uint64 array of %" PRIu32 " under %s\n",
                params->ngram_size, key);
        return -1;
    }
    const uint32_t heads = params->n_heads;
    if (snprintf(key, sizeof key, "%s.ple.head_offsets", architecture) >= (int) sizeof key ||
        !meta_u64_array(ctx, key, params->offsets, heads)) {
        fprintf(stderr, "no shard carries a uint64 array of %" PRIu32 " under %s\n", heads, key);
        return -1;
    }
    if (snprintf(key, sizeof key, "%s.ple.head_vocab_sizes", architecture) >= (int) sizeof key ||
        !meta_u64_array(ctx, key, params->vocab_sizes, heads)) {
        fprintf(stderr, "no shard carries a uint64 array of %" PRIu32 " under %s\n", heads, key);
        return -1;
    }
    /* The same range check the loader makes before it narrows the two arrays to uint32
       (qwen4exp.cpp:115-121): a head whose range does not fit the int32 row index cannot be the
       head this file records, because the golden stores the row index as int32. */
    for (uint32_t head = 0; head < heads; ++head) {
        if (params->vocab_sizes[head] == 0u || params->offsets[head] > INT32_MAX ||
            params->vocab_sizes[head] > INT32_MAX ||
            params->offsets[head] + params->vocab_sizes[head] > (uint64_t) INT32_MAX) {
            fprintf(stderr, "PLE head %" PRIu32 " range %" PRIu64 "..%" PRIu64
                            " does not fit the int32 row index\n", head, params->offsets[head],
                    params->offsets[head] + params->vocab_sizes[head]);
            return -1;
        }
    }
    const int64_t tokens_id = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (tokens_id >= 0 && gguf_get_kv_type(ctx, tokens_id) == GGUF_TYPE_ARRAY) {
        vocab_size = (uint32_t) gguf_get_arr_n(ctx, tokens_id);
    }
    return 0;
}

/* The n-gram window of one token of a case: `ngram_size` token ids, the token itself first and then
   its predecessors newest-first. A predecessor before the start of the sequence, and every slot at
   or before an EOS, is the EOS id; the EOS of the token itself does not cut its own window. This is
   the loop of src/models/qwen4exp.cpp:1099-1108 with `prev[i*n_prev + (n_prev - s)]` replaced by
   the token s positions back in the case's own sequence, which is what
   `llama_kv_cache::get_prev_tokens` answers for a sequence whose tokens are all in the ubatch
   (src/llama-kv-cache.cpp:1836-1887): its result starts at LLAMA_TOKEN_NULL and the entry s back
   is filled only when `pos - s` is not negative. */
static void ple_window(const uint32_t * tokens, uint32_t index, uint32_t ngram_size,
                       int64_t eos, int64_t * window) {
    window[0] = (int64_t) tokens[index];
    int cut = 0;
    for (uint32_t back = 1; back < ngram_size; ++back) {
        const int64_t before = (int64_t) index - (int64_t) back;
        const int64_t token = cut ? -1 : (before < 0 ? -1 : (int64_t) tokens[before]);
        cut = cut || token < 0 || token == eos;
        window[back] = cut ? eos : token;
    }
}

/* The row indices of every token of one case, written into `rows` in the order the reference writes
   its index array: `rows[i * n_heads + h]` (src/models/qwen4exp.cpp:1120). The mixing and the
   reduction are :1110-1122 verbatim, including the multiply-before-xor order and the head blocks of
   `heads_per_ngram` heads each keyed by `n - 2`. */
static void ple_case_rows(const uint32_t * tokens, uint32_t token_count,
                          const struct ple_params * params, int32_t * rows) {
    int64_t window[ple_ngram_max];
    for (uint32_t index = 0; index < token_count; ++index) {
        ple_window(tokens, index, params->ngram_size, (int64_t) params->eos_token_id, window);
        for (uint32_t n = 2; n <= params->ngram_size; ++n) {
            uint64_t mixed = (uint64_t) window[0] * params->multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) window[j] * params->multipliers[j];
            }
            const uint32_t base = (n - 2u) * params->heads_per_ngram;
            for (uint32_t g = 0; g < params->heads_per_ngram; ++g) {
                const uint32_t head = base + g;
                const uint64_t row = mixed % params->vocab_sizes[head] + params->offsets[head];
                assert(row <= (uint64_t) INT32_MAX); /* the range check above makes it fit */
                rows[index * params->n_heads + head] = (int32_t) row;
            }
        }
    }
}

/* One case, in the framing this file owns: a 16-byte header of four u32 -- the case kind, the token
   count, the head count and the n-gram size -- then three sections of u64 (the EOS token id, the
   n-gram multipliers and the two per-head arrays), then the token ids as i32, then the row indices
   as i32, `token_count * n_heads` of them. No section length is read from the file: every one is
   priced from the four header counts. */
static int write_ple_case(FILE * out, uint32_t index, const struct ple_params * params) {
    const uint32_t tokens = case_token_count[index];
    if (write_u32(out, ple_op_id) || write_u32(out, tokens) ||
        write_u32(out, params->n_heads) || write_u32(out, params->ngram_size)) {
        fprintf(stderr, "writing the header of PLE case %" PRIu32 " failed\n", index);
        return 1;
    }
    if (write_u32(out, (uint32_t) params->eos_token_id) ||
        write_u32(out, (uint32_t) (params->eos_token_id >> 32))) {
        fprintf(stderr, "writing the EOS id of PLE case %" PRIu32 " failed\n", index);
        return 1;
    }
    for (uint32_t n = 0; n < params->ngram_size; ++n) {
        if (write_u32(out, (uint32_t) params->multipliers[n]) ||
            write_u32(out, (uint32_t) (params->multipliers[n] >> 32))) {
            fprintf(stderr, "writing a multiplier of PLE case %" PRIu32 " failed\n", index);
            return 1;
        }
    }
    for (uint32_t head = 0; head < params->n_heads; ++head) {
        if (write_u32(out, (uint32_t) params->offsets[head]) ||
            write_u32(out, (uint32_t) (params->offsets[head] >> 32))) {
            fprintf(stderr, "writing a head offset of PLE case %" PRIu32 " failed\n", index);
            return 1;
        }
    }
    for (uint32_t head = 0; head < params->n_heads; ++head) {
        if (write_u32(out, (uint32_t) params->vocab_sizes[head]) ||
            write_u32(out, (uint32_t) (params->vocab_sizes[head] >> 32))) {
            fprintf(stderr, "writing a head vocab size of PLE case %" PRIu32 " failed\n", index);
            return 1;
        }
    }
    for (uint32_t token = 0; token < tokens; ++token) {
        if (write_u32(out, case_tokens[index][token])) {
            fprintf(stderr, "writing a token of PLE case %" PRIu32 " failed\n", index);
            return 1;
        }
    }
    const int32_t * rows = &case_rows[index][0];
    for (uint32_t row = 0; row < tokens * params->n_heads; ++row) {
        if (write_u32(out, (uint32_t) rows[row])) {
            fprintf(stderr, "writing a row of PLE case %" PRIu32 " failed\n", index);
            return 1;
        }
    }
    return 0;
}

/* The section the generated README gets: what the op is, where the arithmetic comes from, every
   metadata value the golden records, the head ranges, and one row per case. */
static void print_ple_readme(const struct model * model, const struct ple_params * params) {
    printf("\n## PLE n-gram row lookup (the third framing)\n\n");
    printf("`ple_rows.bin` holds the token ids of four sequences and the row indices Strata computes\n");
    printf("for them, and the PLE metadata those indices are made of. It is the one file of this\n");
    printf("directory whose values no ggml graph made: Strata gathers the rows with `ggml_get_rows`\n");
    printf("(src/models/qwen4exp.cpp:1199) but computes their indices on the host, in\n");
    printf("`llm_graph_input_ple::set_input` (:1066-1127), because ggml has no int64 and no xor\n");
    printf("(:1038-1040). This generator ports that loop; the reference itself needs a KV cache for\n");
    printf("its predecessors (`mctx->get_prev_tokens`, :1091-1096) and a model file carries none, so\n");
    printf("the predecessor of a token here is the token that comes before it in the case, and a\n");
    printf("token before the start of the case has no predecessor.\n\n");
    printf("The framing is its own, because the two framings above price every section as four-byte\n");
    printf("values and the multipliers of a PLE case are 64-bit. Sixteen bytes of header, then the\n");
    printf("three metadata arrays, then the two arrays of the case itself:\n\n");
    printf("| field | width | meaning |\n");
    printf("| --- | --- | --- |\n");
    printf("| `op_id` | `u32` | the case kind, `6`; the second framing's kinds are `0` to `5`, so a\n");
    printf("reader of either framing refuses the other's cases |\n");
    printf("| `token_count` | `u32` | tokens of this case's sequence |\n");
    printf("| `head_count` | `u32` | `ple_n_heads`, rows gathered per token |\n");
    printf("| `ngram_size` | `u32` | n-gram size, and the length of the multiplier array |\n");
    printf("| `eos_token_id` | `u64` | `qwen4exp.ple.eos_token_id`, the id a missing or cut-off\n");
    printf("predecessor reads as, and the id that cuts the window |\n");
    printf("| `layer_multipliers` | `ngram_size` x 8 bytes | `qwen4exp.ple.layer_multipliers`, the\n");
    printf("per-position factors of the mixed value |\n");
    printf("| `head_offsets` | `head_count` x 8 bytes | `qwen4exp.ple.head_offsets`, added last |\n");
    printf("| `head_vocab_sizes` | `head_count` x 8 bytes | `qwen4exp.ple.head_vocab_sizes`, the\n");
    printf("modulus of each head |\n");
    printf("| tokens | `token_count` x 4 bytes | the token ids, as `int32_t`, in sequence order |\n");
    printf("| rows | `token_count` x `head_count` x 4 bytes | the row indices, as `int32_t`, at\n");
    printf("`rows[token * head_count + head]`, the order of `idx[i * n_heads + h_i]` at :1120 |\n\n");
    printf("The parameters are read from the shard, and every one is written into the file, so the\n");
    printf("test that re-derives the rows reads no model: n-gram size %" PRIu32 "\n",
           params->ngram_size);
    printf("(`%s.ple.ngram_size`, qwen4exp.cpp:85), heads per n-gram %" PRIu32 "\n",
           model->architecture, params->heads_per_ngram);
    printf("(`%s.ple.heads_per_ngram`, :86), heads %" PRIu32 " as (ngram_size - 1) x\n",
           model->architecture, params->n_heads);
    printf("heads_per_ngram at :95, and the EOS token id %" PRIu64 "\n", params->eos_token_id);
    printf("(`%s.ple.eos_token_id`, :88). All three arrays are uint64 arrays in the shard, and\n",
           model->architecture);
    printf("this file reads them at that width. So does the loader: it reads the two head arrays\n");
    printf("into uint64 locals at qwen4exp.cpp:110-114, range-checks them at :115-121, and narrows\n");
    printf("them to the uint32 `ple_head_offsets` and `ple_head_vocab_sizes` of\n");
    printf("src/llama-hparams.h:322-323 only after that check, while `ple_layer_multipliers` stays\n");
    printf("uint64 (llama-hparams.h:320). The golden keeps the width the shard stores: a head whose\n");
    printf("`offset + vocab_size` passes `INT32_MAX` is refused here and by the loader.\n\n");
    printf("    multipliers:");
    for (uint32_t n = 0; n < params->ngram_size; ++n) {
        printf(" %" PRIu64, params->multipliers[n]);
    }
    printf("\n    head ranges (offset, vocab_size, offset + vocab_size):\n");
    for (uint32_t head = 0; head < params->n_heads; ++head) {
        printf("      head %" PRIu32 ": %" PRIu64 ", %" PRIu64 ", %" PRIu64 "\n", head,
               params->offsets[head], params->vocab_sizes[head],
               params->offsets[head] + params->vocab_sizes[head]);
    }
    printf("\nThe window of a token is the token itself and its predecessors newest-first, the rule\n");
    printf("of :1099-1108: an EOS at or before a predecessor cuts everything from there back to the\n");
    printf("EOS id, a predecessor before the start of the case reads as the EOS id, and the EOS of\n");
    printf("the token itself does not cut its own window. For each n-gram order `n` from 2 to\n");
    printf("`ngram_size`, one mixed value is made and shared by `heads_per_ngram` heads:\n\n");
    printf("    mixed = ctx[0]*m[0] ^ ctx[1]*m[1] ^ ... ^ ctx[n-1]*m[n-1]\n");
    printf("    row   = mixed %% vocab_size[h] + offset[h], for the `heads_per_ngram` heads of\n"
           "that n-gram, starting at head `(n-2)*heads_per_ngram`\n\n");
    printf("With `heads_per_ngram` = %" PRIu32 " the heads come in blocks of that size: heads 0 to\n",
           params->heads_per_ngram);
    printf("%" PRIu32 " carry the 2-gram and heads %" PRIu32 " to %" PRIu32 " the 3-gram.\n",
           params->heads_per_ngram - 1u, params->heads_per_ngram, 2u * params->heads_per_ngram - 1u);
    printf("`tokenizer.ggml.tokens` of the shard counts %" PRIu32 " ids, so the highest id this\n",
           vocab_size);
    printf("file records, `%" PRIu32 "`, is one below that size.\n\n", ple_token_top);
    printf("| case | tokens | token ids | rows | row of token 0, head 0 | row of token 0, head ");
    printf("%" PRIu32 " |\n", params->heads_per_ngram);
    printf("| --- | --- | --- | --- | --- | --- |\n");
    for (uint32_t index = 0; index < ple_case_count; ++index) {
        const uint32_t tokens = case_token_count[index];
        printf("| %" PRIu32 " | %" PRIu32 " |", index, tokens);
        for (uint32_t token = 0; token < tokens; ++token) {
            printf(" %" PRIu32, case_tokens[index][token]);
        }
        printf(" | %" PRIu32 " | %" PRId32 " | %" PRId32 " |\n", tokens * params->n_heads,
               case_rows[index][0], case_rows[index][params->heads_per_ngram]);
    }
    printf("\nOne case costs 16 + 8 x (1 + ngram_size + 2 x head_count) + 4 x token_count x\n");
    printf("(1 + head_count) bytes, so the file costs the four cases together and holds no f32.\n\n");
}

int main(int argc, char ** argv) {
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    struct ple_params params;
    int found = 0;
    for (uint32_t index = 0; index < model.shard_count && !found; ++index) {
        found = read_ple_parameters(model.gguf[index], model.architecture, &params) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the PLE parameters of the architecture `%s`\n",
                model.architecture);
        model_close(&model);
        return 1;
    }
    assert(params.n_heads == (params.ngram_size - 1u) * params.heads_per_ngram);
    assert(params.ngram_size >= 2u && params.ngram_size <= ple_ngram_max);
    assert(params.n_heads >= 1u && params.n_heads <= ple_head_max);
    /* The ids the cases carry have to be ids of this model's vocabulary, or "near the top of the
       vocabulary" would be a sentence about the numbers in this file and not about the model. */
    assert(vocab_size > ple_token_top);
    for (uint32_t index = 0; index < ple_case_count; ++index) {
        assert(case_token_count[index] >= 1u && case_token_count[index] <= ple_token_max);
        for (uint32_t token = 0; token < case_token_count[index]; ++token) {
            assert(case_tokens[index][token] < vocab_size);
        }
        ple_case_rows(&case_tokens[index][0], case_token_count[index], &params,
                      &case_rows[index][0]);
    }

    print_ple_readme(&model, &params);

    char path[512];
    if (snprintf(path, sizeof(path), "%s/ple_rows.bin", model.out_dir) >= (int) sizeof(path)) {
        fprintf(stderr, "the path of ple_rows.bin does not fit the scratch buffer\n");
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
    for (uint32_t index = 0; index < ple_case_count && !failed; ++index) {
        failed = write_ple_case(out, index, &params);
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "cannot close %s: %s\n", path, strerror(errno));
        failed = 1;
    }
    model_close(&model);
    return failed != 0;
}
