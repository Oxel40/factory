// m3-dump: run llama.cpp's CPU qwen4exp graph once over a token list and write the tensors M3 is
// checked against, in full, one raw little-endian file per tensor:
//
//   m3-dump MODEL_SHARD_1 OUT_DIR TOKEN,TOKEN,...
//
// - hc_init.bin          the wide residual before layer 0: hc copies of the embedding
// - l_last-N.bin         the wide residual after layer N
// - ffn_moe_topk-N.bin   the routed expert ids of layer N (i32)
// - ffn_moe_weights*-N.bin  the router weights at each step llama.cpp names
// - result_output.bin    the logits
// - ple_*.bin            every stage of the PLE injection (fitness/holistic/m3/README.md)
//
// OUT_DIR/index.tsv lists every file with its ggml type and shape (ne0..ne3, ne0 fastest).
// Every position of the prompt is an output, so no layer drops rows. This is the humans' tool
// (fitness/holistic/m3/README.md); it links llama.cpp from Strata's third_party and is never a
// build dependency of the product.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Dump {
    std::string dir;
    std::FILE * index = nullptr;
    std::vector<uint8_t> staging;
    int written = 0;
};

bool starts_with(const char * name, const char * prefix) {
    return std::strncmp(name, prefix, std::strlen(prefix)) == 0;
}

// The block number of a weight named `blk.N.<what>.weight`, or -1 when `t` is not that weight.
int block_of(const ggml_tensor * t, const char * what) {
    int block = -1;
    char rest[64] = {0};
    if (t == nullptr || std::sscanf(t->name, "blk.%d.%63s", &block, rest) != 2) return -1;
    return starts_with(rest, what) ? block : -1;
}

// The file name a tensor is written under, or "" when it is not recorded. llama.cpp names the
// residuals, the routes and four PLE stages itself (`cb(...)` in qwen4exp.cpp); the PLE stages it
// leaves unnamed are told apart by the weight they read.
std::string output_name(const ggml_tensor * t) {
    const char * name = t->name;
    if (std::strstr(name, " (") != nullptr) return "";  // a view llama.cpp derived, e.g. "(reshaped)"
    static const char * prefixes[] = { "hc_init", "l_last-", "ffn_moe_topk-", "ffn_moe_weights",
                                       "result_output", "ple_embd", "ple_gate-", "ple_gated_value-",
                                       "ple_conv_out-" };
    for (const char * prefix : prefixes) {
        if (starts_with(name, prefix)) return name;
    }
    int block = -1;
    if (t->op == GGML_OP_MUL_MAT && (block = block_of(t->src[0], "ple_key.")) >= 0) {
        return "ple_key-" + std::to_string(block);  // `build_lora_mm(ple_key, emb)`
    }
    if (t->op == GGML_OP_MUL_MAT && (block = block_of(t->src[0], "ple_value.")) >= 0) {
        return "ple_value-" + std::to_string(block);
    }
    if (t->op == GGML_OP_MUL && (block = block_of(t->src[1], "ple_norm_key.")) >= 0) {
        return "ple_key_normed-" + std::to_string(block);  // `grouped_norm(key, ple_norm_key)`
    }
    if (t->op == GGML_OP_MUL && (block = block_of(t->src[1], "ple_norm_query.")) >= 0) {
        return "ple_query_normed-" + std::to_string(block);
    }
    if (t->op == GGML_OP_MUL && (block = block_of(t->src[1], "ple_norm_conv.")) >= 0) {
        return "ple_conv_in-" + std::to_string(block);  // the grouped norm the conv reads
    }
    // `ggml_add(hidden, ggml_add(gated, conv_out))`: the wide residual after the injection.
    const ggml_tensor * inner = t->src[1];
    if (t->op == GGML_OP_ADD && inner != nullptr && inner->op == GGML_OP_ADD && inner->src[1] != nullptr &&
        starts_with(inner->src[1]->name, "ple_conv_out-")) {
        return std::string("ple_out-") + (inner->src[1]->name + std::strlen("ple_conv_out-"));
    }
    return "";
}

// Writes the tensor element by element in ne order, so a strided view is written dense.
bool write_tensor(Dump & dump, const ggml_tensor * t, const std::string & name) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) {
        std::fprintf(stderr, "m3-dump: %s has type %s, not f32 or i32\n", t->name, ggml_type_name(t->type));
        return false;
    }
    const size_t n_bytes = ggml_nbytes(t);
    dump.staging.resize(n_bytes);
    ggml_backend_tensor_get(t, dump.staging.data(), 0, n_bytes);
    const std::string path = dump.dir + "/" + name + ".bin";
    std::FILE * out = std::fopen(path.c_str(), "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "m3-dump: cannot write %s\n", path.c_str());
        return false;
    }
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t at = i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    std::fwrite(dump.staging.data() + at, 4, 1, out);
                }
            }
        }
    }
    const bool ok = std::fclose(out) == 0;
    std::fprintf(dump.index, "%s.bin\t%s\t%lld\t%lld\t%lld\t%lld\n", name.c_str(), ggml_type_name(t->type),
                 (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    ++dump.written;
    return ok;
}

bool on_tensor(ggml_tensor * t, bool ask, void * user_data) {
    const std::string name = output_name(t);
    if (ask) return !name.empty();
    Dump & dump = *(Dump *) user_data;
    if (!name.empty() && !write_tensor(dump, t, name)) std::exit(1);
    return true;
}

std::vector<llama_token> parse_tokens(const char * text) {
    std::vector<llama_token> tokens;
    const char * at = text;
    while (*at != '\0') {
        char * end = nullptr;
        const long value = std::strtol(at, &end, 10);
        if (end == at) break;
        tokens.push_back((llama_token) value);
        at = (*end == ',') ? end + 1 : end;
    }
    return tokens;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: m3-dump MODEL_SHARD_1 OUT_DIR TOKEN,TOKEN,...\n");
        return 2;
    }
    const std::vector<llama_token> tokens = parse_tokens(argv[3]);
    if (tokens.empty()) {
        std::fprintf(stderr, "m3-dump: no tokens in %s\n", argv[3]);
        return 2;
    }
    Dump dump;
    dump.dir = argv[2];
    dump.index = std::fopen((dump.dir + "/index.tsv").c_str(), "w");
    if (dump.index == nullptr) {
        std::fprintf(stderr, "m3-dump: cannot write %s/index.tsv\n", argv[2]);
        return 1;
    }

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "m3-dump: cannot load %s\n", argv[1]);
        return 1;
    }
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 512;
    // The batch holds the whole token list; no larger, so the logits buffer stays small.
    context_params.n_batch = (uint32_t) std::max<size_t>(16, tokens.size());
    context_params.n_ubatch = context_params.n_batch;
    context_params.n_threads = 8;
    context_params.n_threads_batch = 8;
    // The attention the product ports: the non-flash graph over an F32 KV cache
    // (tests/golden/gen/dense_attn.c). llama.cpp's defaults, flash attention and an F16 cache, put
    // the first capture 1.6e-2 off it by layer 47 (fitness/holistic/m3/README.md).
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    context_params.type_k = GGML_TYPE_F32;
    context_params.type_v = GGML_TYPE_F32;
    context_params.cb_eval = on_tensor;
    context_params.cb_eval_user_data = &dump;
    llama_context * context = llama_init_from_model(model, context_params);
    if (context == nullptr) {
        std::fprintf(stderr, "m3-dump: cannot create a context\n");
        return 1;
    }

    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;  // every position is an output, so the last layer keeps every row
    }
    batch.n_tokens = (int32_t) tokens.size();
    if (llama_decode(context, batch) != 0) {
        std::fprintf(stderr, "m3-dump: llama_decode failed\n");
        return 1;
    }
    std::fclose(dump.index);
    std::printf("m3-dump: %d tensors for %zu tokens in %s\n", dump.written, tokens.size(), argv[2]);

    llama_batch_free(batch);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
