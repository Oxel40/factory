// m4-dump: run llama.cpp's CPU qwen4exp graph over a prompt and its greedy continuation, one token
// per llama_decode call, and write the tensors M4 is checked against, one directory per position:
//
//   m4-dump MODEL_SHARD_1 OUT_DIR PROMPT_TEXT N_GENERATE
//
// The prompt is tokenized by llama.cpp (no BOS, special tokens parsed). Each prompt token is
// decoded alone at its position; then the argmax of the last logits (the lowest id on a tie, as
// llama.cpp's greedy sampler) is appended and decoded, N_GENERATE times in all, stopping early at
// an end-of-generation token. The last generated token is not decoded: it is the answer of the
// last position.
//
// OUT_DIR/pos-P/ holds what fitness/holistic/m3/README.md describes for position P: hc_init.bin,
// l_last-N.bin, the ffn_moe_* routes, the ple_* stages and result_output.bin, with an index.tsv. OUT_DIR/tokens.txt
// lists the decoded token of every position, one per line as M3's; continuation.txt the generated
// ids, the same way; prompt.txt the prompt, and prompt_tokens.txt how many positions are prompt.
//
// One token per decode call, so the DeltaNet takes its recurrent step and not its chunked one,
// as the product does. Flash attention is off and the KV cache is F32, so attention is the
// non-flash graph tests/golden/gen/dense_attn.c records. This is the humans' tool
// (fitness/holistic/m4/README.md); it links llama.cpp from Strata's third_party and is never a
// build dependency of the product.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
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
        std::fprintf(stderr, "m4-dump: %s has type %s, not f32 or i32\n", t->name, ggml_type_name(t->type));
        return false;
    }
    const size_t n_bytes = ggml_nbytes(t);
    dump.staging.resize(n_bytes);
    ggml_backend_tensor_get(t, dump.staging.data(), 0, n_bytes);
    const std::string path = dump.dir + "/" + name + ".bin";
    std::FILE * out = std::fopen(path.c_str(), "wb");
    if (out == nullptr) {
        std::fprintf(stderr, "m4-dump: cannot write %s\n", path.c_str());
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
    if (dump.index != nullptr && !name.empty() && !write_tensor(dump, t, name)) std::exit(1);
    return true;
}

bool write_text(const std::string & path, const std::string & text) {
    std::FILE * out = std::fopen(path.c_str(), "wb");
    if (out == nullptr) return false;
    const bool wrote = std::fwrite(text.data(), 1, text.size(), out) == text.size();
    return std::fclose(out) == 0 && wrote;
}

std::string join(const std::vector<llama_token> & tokens) {
    std::string text;
    for (size_t i = 0; i < tokens.size(); ++i) {
        text += std::to_string(tokens[i]);
        text += "\n";
    }
    return text;
}

// Decodes one token at `pos`, writing its tensors into OUT_DIR/pos-P.
bool decode_at(llama_context * context, Dump & dump, const std::string & out, llama_token token, int pos) {
    dump.dir = out + "/pos-" + std::to_string(pos);
    if (mkdir(dump.dir.c_str(), 0755) != 0) {
        std::fprintf(stderr, "m4-dump: cannot create %s\n", dump.dir.c_str());
        return false;
    }
    dump.index = std::fopen((dump.dir + "/index.tsv").c_str(), "w");
    if (dump.index == nullptr) return false;
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.token[0] = token;
    batch.pos[0] = (llama_pos) pos;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;
    batch.n_tokens = 1;
    const bool decoded = llama_decode(context, batch) == 0;
    llama_batch_free(batch);
    std::fclose(dump.index);
    dump.index = nullptr;
    std::fprintf(stderr, "m4-dump: position %d token %d %s\n", pos, token, decoded ? "done" : "FAILED");
    return decoded;
}

// The lowest id among the largest logits, as llama.cpp's greedy sampler picks.
llama_token argmax(const float * logits, int32_t n_vocab) {
    llama_token best = 0;
    for (int32_t id = 1; id < n_vocab; ++id) {
        if (logits[id] > logits[best]) best = id;
    }
    return best;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: m4-dump MODEL_SHARD_1 OUT_DIR PROMPT_TEXT N_GENERATE\n");
        return 2;
    }
    const std::string out = argv[2];
    const std::string prompt = argv[3];
    const int n_generate = std::atoi(argv[4]);
    if (n_generate < 1) {
        std::fprintf(stderr, "m4-dump: N_GENERATE must be at least 1\n");
        return 2;
    }

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "m4-dump: cannot load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens(prompt.size() + 8);
    const int32_t n_prompt = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), tokens.data(),
                                            (int32_t) tokens.size(), false, true);
    if (n_prompt <= 0) {
        std::fprintf(stderr, "m4-dump: the prompt gives %d tokens\n", n_prompt);
        return 2;
    }
    tokens.resize(n_prompt);

    Dump dump;
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 512;
    // One token per decode, so a small batch only shrinks the buffers llama.cpp reserves (the
    // logits of n_batch outputs would be 0.5 GB at 512) and changes no arithmetic.
    context_params.n_batch = 16;
    context_params.n_ubatch = 16;
    context_params.n_threads = 8;
    context_params.n_threads_batch = 8;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    context_params.type_k = GGML_TYPE_F32;
    context_params.type_v = GGML_TYPE_F32;
    context_params.cb_eval = on_tensor;
    context_params.cb_eval_user_data = &dump;
    llama_context * context = llama_init_from_model(model, context_params);
    if (context == nullptr) {
        std::fprintf(stderr, "m4-dump: cannot create a context\n");
        return 1;
    }

    std::vector<llama_token> decoded;
    std::vector<llama_token> continuation;
    for (int32_t i = 0; i < n_prompt; ++i) {
        if (!decode_at(context, dump, out, tokens[i], (int) decoded.size())) return 1;
        decoded.push_back(tokens[i]);
    }
    for (int g = 0; g < n_generate; ++g) {
        const llama_token next = argmax(llama_get_logits_ith(context, -1), n_vocab);
        continuation.push_back(next);
        if (g + 1 == n_generate || llama_vocab_is_eog(vocab, next)) break;
        if (!decode_at(context, dump, out, next, (int) decoded.size())) return 1;
        decoded.push_back(next);
    }

    const bool wrote = write_text(out + "/prompt.txt", prompt) &&
                       write_text(out + "/prompt_tokens.txt", std::to_string(n_prompt) + "\n") &&
                       write_text(out + "/tokens.txt", join(decoded)) &&
                       write_text(out + "/continuation.txt", join(continuation));
    if (!wrote) {
        std::fprintf(stderr, "m4-dump: cannot write the token lists in %s\n", out.c_str());
        return 1;
    }
    std::printf("m4-dump: %zu positions (%d prompt), %zu tokens generated\n", decoded.size(), n_prompt,
                continuation.size());

    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
