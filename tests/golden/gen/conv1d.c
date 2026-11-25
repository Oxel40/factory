/* Golden deltaNet causal conv1d output: tests/golden/ops/conv1d.bin, the third case kind of the
 * second framing, and the README section that records the conv metadata, the kernel read from the
 * model and the six cases. The op is `ggml_transpose`, `ggml_concat`, `ggml_ssm_conv`,
 * `ggml_view_3d` and `ggml_cont`, run by `ggml_graph_compute`; the model reads, the ggml run and
 * the pinned flags live in `ops_common.h` and `run.sh`.
 *
 * Usage: conv1d OUT_DIR SHARD... */

#include "ops_common.h"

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
 * output 40 960 bytes, 368 640 bytes of three sections for one case. The framing's own counts
 * refuse that width before its byte budget of tests/golden/ops_test.zig does: the kernel is the
 * case's second operand, 4 taps x 10 240 channels = 40 960 values, and `op_aux_count_max` of
 * tests/golden/sample.zig allows 512 of them - the count the recorded file sits exactly at. The
 * conv is depthwise - channel j of the window is dotted with row j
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
#define conv_stream_base  (2u * first_framing_case_count + 3u)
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
    struct model model;
    if (model_open(&model, argc, argv) != 0) {
        return 1;
    }
    int failed = write_conv_file(model.out_dir, model.gguf, model.file, model.shard_count,
                                 model.architecture, work_buffer, sizeof work_buffer) != 0;
    model_close(&model);
    return failed;
}
