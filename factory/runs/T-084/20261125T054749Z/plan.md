PLAN
## T-084: Golden data for gated dense attention, one query token

## 1. Goal

One new golden file, `tests/golden/ops/dense_attn.bin`, holding three cases of the qwen4exp dense
attention core for one query token - masked softmax of `Q K^T * kq_scale` over the KV heads ggml
broadcasts to, multiplied by `V`, then gated by `sigmoid(gate)` - made by ggml's non-flash
`build_attn_mha` path, plus `tests/golden/dense_attn_test.zig`, which recomputes those cases and
states in its source which ggml paths produced which bytes.

## 2. Assumptions

- "The non-flash path of `build_attn_mha`" is reproduced node for node in the generator's own graph
  (the generator links ggml's op implementations, not llama.cpp), in the order
  `third_party/strata-llama/src/llama-graph.cpp:2591` (`build_attn_mha`) runs them for a dense
  attention call: `ggml_permute` of q, k, v (`:2609-2611`), `ggml_mul_mat(k, q)` (`:2660`),
  `ggml_prec_set_acc(kq, GGML_PREC_F32)` (`:2665`),
  `ggml_soft_max_ext(kq, kq_mask, kq_scale, hparams.f_max_alibi_bias)` (`:2694`) with
  `f_max_alibi_bias = 0.0f` and `sinks = nullptr` (`ggml_soft_max_add_sinks` at `:2695` adds
  nothing), `ggml_mul_mat(v, kq)` (`:2704`), `ggml_permute` back (`:2712`) and `ggml_cont_2d` of the
  result to `[n_embd_head*n_head, n_tokens] = [6144, 1]` (`:2714`). Outside `build_attn_mha` come
  `ggml_sigmoid(gate)` (`qwen4exp.cpp:849`) and `ggml_mul(cur, gate_sigmoid)` (`:852`). The dense
  qwen4exp call passes no `kq_b`, no sinks and no `v_mla` (`qwen4exp.cpp:843-845`), reaches the
  `llm_graph_input_attn_kv` overload of `build_attn` (`llama-graph.cpp:2839`, whose `build_attn_mha`
  call is at `:2887`) with `n_kv_max = 0`, and the generator builds the nodes of the branch the `else`
  of `:2615` (`const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;`) takes, at
  `:2659-2712`, directly.
- In this ggml and this strata the non-flash path applies the scale and the mask **once each**, both
  inside the softmax node: `ggml_soft_max_ext` carries `kq_scale` and the mask, and the kernel
  multiplies the row by `scale` (`ggml-cpu/ops.cpp:5647`) and then adds `slope*mask[i]` with
  `slope = 1.0f` because `max_bias = 0.0f` (`:5651-5655`). There is no separate `ggml_scale` or
  `ggml_add` node on this path, so the generator builds neither and the Zig test applies the scale
  and the mask in that order. The README says so in those words.
- `kq_scale` comes from `qwen4exp.cpp:838`: `1.0f / sqrtf(float(n_embd_head))` when the model's
  `f_attention_scale` is 0. For `n_embd_head = 256` that is exactly `0.0625f`, a power of two, so
  scaling is exact. The generator computes it from the model's own `attention.key_length` and
  refuses any other width.
- The gate is the model's full per-element vector, `n_head * n_embd_head = 6144` f32 values
  (`qwen4exp.cpp:816`: `gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens)`), not a
  per-head scalar. The attention output reaches `ggml_mul` as the same `[6144, 1]` 2-D tensor
  (`llama-graph.cpp:2714`), so the generator gives the gate tensor `[6144, 1]` as well and `ggml_mul`
  needs no broadcast; both orders are head-major, so element `h*256 + e` of one multiplies element
  `h*256 + e` of the other.
- `n_embd_head_k == n_embd_head_v == 256` (`qwen4exp.cpp:783-784` asserts it), so one K width serves
  K and V. The generator reads `qwen4exp.attention.head_count`, `qwen4exp.attention.head_count_kv`
  and `qwen4exp.attention.key_length` from the shards and refuses any value other than 24, 2, 256.
- "small `n_kv`, such as 7": `n_kv = 7` for two cases. Every case declares the same three counts,
  which is a choice of this generator, not a rule of the reader: `read_op_case` checks each header
  against the limits only (`tests/golden/sample.zig:346-349`). So every case holds 7 K rows and 7 V
  rows, and the `n_kv = 1` case declares `n_kv = 1` in its aux block and holds rows 1..6 as zero
  padding that no implementation may read.
- RoPE and RMSNorm of Q and K are inputs, not part of this op (their goldens are
  `mrope.bin`/`rms_norm.bin`); the case's operands are the post-norm, post-RoPE tensors, as the
  task states. `query_pos` is recorded as a value of the block anyway, so the README can state which
  position the case stands for and the mask's shape is explained.
- Bit-for-bit matching of the softmax is *not* claimed: the softmax's exp is ggml's `__m128`
  `ggml_v_expf` polynomial (`ggml-cpu/vec.cpp:552-559` is the `__SSE2__` branch `run.sh`'s flags
  select; `ggml_v_expf` at `ggml-cpu/vec.h:1278-1306`), while the gate's sigmoid is libm `expf`
  (`ggml-cpu/vec.h:936`). The test therefore compares with an ulp bound, pinned by equality to the
  worst difference it measures, and the generator records the same comparison in the README.

## 3. Files

| file | change | purpose |
| --- | --- | --- |
| `tests/golden/gen/dense_attn.c` | new, ~430 lines | the eighth generator: draws the operands, builds the graph above, writes `dense_attn.bin`, prints its README section (Appendix A) |
| `tests/golden/gen/run.sh` | `+3 -3` | `dense_attn` in the `ops_gen` array and in the second-framing README loop; the `op_id` row of the framing heredoc names the fifth kind (Appendix C) |
| `tests/golden/gen/ops_common.h` | unchanged | the new generator uses `model_open`, `meta_u32`, `rng_seed_stream`, `rng_fill`, `compute_graph`, `write_u32`, `same_values`, `model_close` and declares its own operand buffers, because `input[hidden_size]` is 2560 wide and this op needs 6144 |
| `tests/golden/ops/dense_attn.bin` | new, 307 380 bytes | three cases, `3 * (16 + 4 * (19_456 + 11 + 6_144))` bytes |
| `tests/golden/ops/README.md` | regenerated | the new section: the source line of every step, the measured head mapping, the exp comparison table, and the M3 serve-profile record |
| `tests/golden/dense_attn_test.zig` | new, ~330 lines | reads the file with `sample.op_cases`, recomputes each case, asserts the head mapping elementwise and pins the section (Appendix B) |
| `tests/golden/sample.zig` | `+4 -1` | `pub const op_id_dense_attn: u32 = 4;` and its comment; the framing comment that lists the four kinds becomes five |
| `tests/golden/ops_test.zig` | `+5 -3` | `@embedFile("ops/dense_attn.bin")`, its length assert, the total-budget line and the new README needles, as that file already does for the other six |
| `build.zig` | unchanged | `tests/golden/*_test.zig` are picked up by the existing golden test step; `zig build test` must find the new file without an edit |

## 4. Design

### 4.1 Case block (one framing, `op_id = 4`)

Second framing (`sample.OpCases`), one header per case: `op_id = 4`,
`element_count = attn_element_count = 19_456`, `aux_count = attn_aux_count = 11`,
`output_count = attn_output_values = 6_144`. The four scalars and the mask go in the aux section and
the four operand tensors in the elements section: `read_op_case` refuses `aux_count == 0` with
`EmptyOpCase` (`tests/golden/sample.zig:346`), so a case cannot put everything in the elements
section, and `op_aux_count_max = 512` (`:287`) cannot hold a KV tensor of 3584 values, so it cannot
hold everything either. `aux_bytes_per_value = 4` prices both the `int32_t` rows of the rope and
router kinds and the f32 rows of the conv kind (`:294`), so the 11 f32 values here need no change to
the framing. Element counts are at most `op_element_count_max = 99_584` (`:287`) and outputs at most
`op_output_count_max = 99_072`, both far above what this file declares.

```
#define attn_head_count      24u  /* qwen4exp.attention.head_count */
#define attn_kv_head_count    2u  /* qwen4exp.attention.head_count_kv */
#define attn_head_elements  256u  /* qwen4exp.attention.key_length == value_length */
#define attn_ratio           12u  /* attn_head_count / attn_kv_head_count */
#define attn_rows             7u  /* K and V rows one case holds, the largest n_kv here */
#define attn_scalars          4u  /* head_count, kv_head_count, n_kv, query_pos, as f32 */
#define attn_mask_values  attn_rows              /* 7 */
#define attn_aux_count  (attn_scalars + attn_mask_values)                    /* 11 */
#define attn_q_values  (attn_head_count * attn_head_elements)              /* 6144 */
#define attn_gate_values attn_q_values                                     /* 6144 */
#define attn_kv_values (attn_kv_head_count * attn_rows * attn_head_elements) /* 3584 */
#define attn_element_count (attn_q_values + attn_gate_values + 2 * attn_kv_values) /* 19456 */
#define attn_output_values attn_q_values                                   /* 6144 */
#define attn_case_count       3u  /* cases in the file, against op_case_count_max */
```

Block offsets, in f32 values (the same numbers the Zig test declares and asserts disjoint):

Two sections per case, in the order `read_op_case` slices them (`tests/golden/sample.zig:357-361`).
Offsets are in f32 values, and they are the numbers the Zig test declares and asserts disjoint.

| section | range | values | field | read as |
| --- | --- | --- | --- | --- |
| aux | `0..3` | 4 | scalars | `[0]` = 24 head count, `[1]` = 2 kv head count, `[2]` = `n_kv`, `[3]` = `query_pos` |
| aux | `4..10` | 7 | mask | `0.0f` for a visible row, `-INFINITY` for a hidden one |
| elements | `0..6143` | 6144 | Q | head-major: head `h` at `h*256` |
| elements | `6144..12287` | 6144 | gate | same head-major order |
| elements | `12288..15871` | 3584 | K | kv-head-major, then row, then element: `12288 + (j*7 + r)*256` |
| elements | `15872..19455` | 3584 | V | same order |

Postcondition the generator asserts, once per case: the number of values it wrote to the elements
section is `attn_element_count`, to the aux section `attn_aux_count`, and to the output section
`attn_output_values` - and the file length follows: `3 * (16 + 4 * (19_456 + 11 + 6_144)) =
307_380` bytes.

### 4.2 The three cases

| case | `n_kv` | `query_pos` | mask rows 0..6 | rows `n_kv..6` of K and V |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0 | all `0.0f` | zeros, not read |
| 1 | 7 | 6 | all `0.0f` | none - all seven read |
| 2 | 7 | 3 | `0.0f, 0.0f, 0.0f, 0.0f, -inf, -inf, -inf` | none - all seven present, 4 and 5 hidden |

Case 1 stands for decode at the last position (`query_pos` 6 of 7 rows, every key visible); case 2
for a mask hiding later tokens (the four earlier keys stay, the three later ones are `-INFINITY`).
Case 0's padding rows are zero, not `-INFINITY`: a reader that walked all 7 rows would add three
zero-score keys to the softmax and answer differently, which is what makes the case's `n_kv = 1`
claim checkable. `-INFINITY` is the model's mask fill (llama.cpp's attention mask fills masked rows
with `-INFINITY`; the value reaches the row through `ggml_add` and the softmax kernel, and the
kernel's `assert(!isnan(wp[i]))` of `ggml-cpu/ops.cpp:5663-5667` stays live because a row with any
visible key has a finite `max`).

### 4.3 Generator functions (`tests/golden/gen/dense_attn.c`)

```c
/* one case's graph: returns 0 and fills `out` with attn_output_values values */
static int graph_attention(struct ggml_context * ctx, uint32_t n_kv, const float * q,
                           const float * gate, const float * k, const float * v,
                           const float * mask, float kq_scale, float * out);
/* the head mapping measured from ggml, not assumed: fills reads[h] with the kv head ggml read */
static int measure_head_map(uint32_t * reads, uint32_t rows);
/* the ulp difference of a plain-expf reference against ggml's own output */
static double largest_ulp_difference(const float * got, const float * ref, uint32_t count);
/* the reference: plain f32 dots, the softmax recipe of ggml-cpu/ops.cpp:5645-5685 with expf */
static void reference_attention(const float * q, const float * k, const float * v,
        const float * mask, const float * gate, uint32_t n_kv, float kq_scale, float * out);
```

`graph_attention` builds, in this order, the nodes of the model's dense non-flash path:

```c
struct ggml_tensor * q_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, attn_head_elements,
                                              attn_head_count, 1);            /* [256, 24, 1] */
struct ggml_tensor * k_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, attn_head_elements,
                                              n_kv, attn_kv_head_count, 1);   /* [256, n_kv, 2, 1] */
struct ggml_tensor * v_t = /* same ne as k_t */;
struct ggml_tensor * gate_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, attn_q_values, 1);
struct ggml_tensor * mask_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, 1, 1);
q_t = ggml_permute(ctx, q_t, 0, 2, 1, 3);      /* [256, 1, 24, 1]  llama-graph.cpp:2609 */
k_t = ggml_permute(ctx, k_t, 0, 2, 1, 3);      /* [256, n_kv, 2, 1] :2610 */
v_t = ggml_permute(ctx, v_t, 0, 2, 1, 3);      /* :2611 */
struct ggml_tensor * kq = ggml_mul_mat(ctx, k_t, q_t);   /* [n_kv, 1, 24, 1], ggml.c:3348  :2660 */
ggml_prec_set_acc(kq, GGML_PREC_F32);                     /* :2665 */
kq = ggml_soft_max_ext(ctx, kq, mask_t, kq_scale, 0.0f);  /* :2694, max_bias 0, no sinks */
struct ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);    /* [256, 1, 24, 1]                :2704 */
struct ggml_tensor * attn = ggml_permute(ctx, kqv, 0, 2, 1, 3);   /* [256, 24, 1]           :2712 */
attn = ggml_cont_2d(ctx, attn, attn->ne[0]*attn->ne[1], attn->ne[2]); /* [6144, 1]          :2714 */
struct ggml_tensor * gated = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate_t)); /* qwen4exp.cpp:849,852 */
```
then `compute_graph(ctx, gated, work_buffer, sizeof work_buffer, &values)` (the helper
`ops_common.h:302` already uses for every other generator, one thread) and `memcpy` the
`attn_output_values` values into `out`. Precondition it asserts: `n_kv >= 1 && n_kv <= attn_rows`,
and that the mask holds at least one `0.0f` in `0..n_kv-1`.

`mask_t` is a `[n_kv, 1, 1]` f32 tensor. The model's mask for the KV-cache path comes from
`build_attn_inp_kq_mask` (`llama-graph.cpp:2821`), is f32 because flash attention is off (`:2733`,
`const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;`) and holds one row of
key values per query row - the no-cache case makes it `[n_tokens, n_tokens, 1, 1]` (`:2736`).
`ggml_soft_max_impl` asks for exactly `mask->ne[0] == a->ne[0]` (the key count) and
`mask->ne[1] >= a->ne[1]` (one query row), and the spread over the 24 score rows happens in the
kernel, which indexes the mask as `i11*nb11 + i12*nb12 + i13*nb13` with `i12 = i02 % ne12` and
`ne12 = 1` (`ggml-cpu/ops.cpp:5632, 5645-5655`).

### 4.4 The head mapping, measured

`ggml_mul_mat` builds its result as `{ a->ne[1], b->ne[1], b->ne[2], b->ne[3] }`
(`ggml.c:3348`), so `mul_mat(k, q)` over `k = [256, n_kv, 2, 1]` and `q = [256, 1, 24, 1]` is
`[n_kv, 1, 24, 1]`: 24 score rows over 2 key tensors. `ggml_can_mul_mat` (`ggml.c:3333-3338`)
accepts that only because `b->ne[2] % a->ne[2] == 0`, and the CPU kernel turns that divisibility
into the mapping: `r2 = ne12 / ne02` and `i02 = i12 / r2` (`ggml-cpu/ggml-cpu.c:1186-1187, 1221`),
so query head `h` reads kv head `h / 12`; the same division appears in the llamafile branch
(`:1298, 1308`), which these flags do not compile - `printf '\n' | zig cc <cflags> -E -dM -` defines
no `GGML_USE_LLAMAFILE` and defines `__SSE2__ 1`, which is the check `run.sh` already runs for the
SIMD macros. The same holds for the second `mul_mat(v, kq)`.

`measure_head_map` does not assume that division. It runs the graph once with a probe fixture - `K`
all `0.0f` (so every score is `0.0f` and every softmax row uniform, whatever `Q` is), the mask all
`0.0f`, the gate all `1.0f`, `V` of kv head 0 all `1.0f` and of kv head 1 all `2.0f` - and
classifies each head's 256-value output vector by comparing it elementwise, with `same_values`
(`ops_common.h:565`), against the two probe vectors of the heads that read kv 0 and kv 1
(head 0 and head 12 of the fixture, whose tag is known from `V`'s own values). It asserts that
every head matched one of the two vectors, that `reads[h]` is in `0..1`, and that the two groups
are exactly `0..11` and `12..23`; the README prints the 24 numbers as one line
`head 0..11 -> kv 0, head 12..23 -> kv 1` plus the largest and smallest group size, so the table is
output, not prose.

Postcondition the Zig test asserts (`§7` item 6): for case 1, whose `K` and `V` rows are all
distinct, `out(h*256 + e)` is within the bound of a recomputation over kv head `h/12` **and** more
than the bound away from a recomputation over kv head `1 - h/12`, for every `h` and every `e`.

### 4.5 What the Zig test recomputes

```zig
/// Test helper: the model's dense non-flash attention for one query token, plain f32.
fn referenceCase(case: sample.OpCase, out: *AttnOutputs) void;
```
over `case.input` and `case.aux` with `compare.f32_at`, with
`kq_scale = 1.0 / @sqrt(@as(f32, attn_head_elements))` and, per head `h` over
`kv = h / attn_ratio`:
1. `score[r] = dot(q_head, k[kv][r])` - a plain in-order f32 dot, the value the `kq` node of
   `llama-graph.cpp:2660` holds;
2. `score[r] = score[r] * kq_scale + mask[r]`, in that order: the kernel multiplies by `scale`
   (`ggml-cpu/ops.cpp:5647`) and then adds `slope*mask[i]` with `slope = 1.0f` (`:5651-5655`);
3. `max = max(score)` (`ggml_vec_max_f32` of `ops.cpp:5668`); `w[r] = @exp(score[r] - max)` and the
   row sum accumulated as `f64` in the same call (`ggml_float sum = ggml_vec_soft_max_f32(...)` of
   `ops.cpp:5675`, whose `__SSE2__` branch at `ggml-cpu/vec.cpp:552-559` sums a `__m128` and then adds
   the tail in scalar order); the kernel then divides in `ggml_float` (`sum = 1.0/sum;`, `:5682`) and
   converts once, through the `float` parameter of `ggml_vec_scale_f32` (`:5683`), so the test uses
   `inv = @as(f32, 1.0 / sum_f64)`;
4. `attn[e] = sum_r (w[r]*inv) * v[kv][r][e]` in plain f32 - the kernel has already put `inv` into
   `w` (`:5683`), and `ggml_mul_mat(v, kq)` of `llama-graph.cpp:2704` then takes that dot;
5. `out = attn * (1.0 / (1.0 + @exp(-gate)))` (`ggml-cpu/vec.h:936`, reached from
   `qwen4exp.cpp:849`).

Container-scope constants it pins: `attn_ratio = 12`, `attn_rows = 7`, `attn_element_count = 19_456`,
`attn_aux_count = 11`,
`attn_output_values = 6_144`, the six block offsets of `§4.1`, and `dense_attn_ulp_max`, the worst
difference the test measures (set from its own first run, `§6` step 4, and kept as an equality
assert, `assert(worst == dense_attn_ulp_max)`).

### 4.6 What the README records for M3 (serve profile)

The new section ends with a `Serve profile (M3)` table, printed from these greps, each cited as
`file:line` in the printed text:

| fact | source |
| --- | --- |
| the profile asks for an int8 KV cache: `"--kv", "int8"` | `strata-iq3_s.json`, the serve args of the `hip` backend profile |
| the engine really started with it: `--kv int8` | `strata-iq3_s.log`, the recorded command line |
| `--kv` is a program option parsed there | `src/program/generate.cpp:3731` |
| its value reaches the KV-cache types and the QSA int8 path | `src/program/generate.cpp:4718-4731` (`qsa_set_kv_int8(o.kv == "int8")`) |
| a llama.cpp context defaults its K and V cache to `GGML_TYPE_F16` | `third_party/strata-llama/src/llama-context.cpp:3672-3673` |
| it defaults flash attention to `LLAMA_FLASH_ATTN_TYPE_AUTO` | `third_party/strata-llama/src/llama-context.cpp:3661` |
| a quantized V cache with flash attention off is refused, and AUTO turns it on | `third_party/strata-llama/src/llama-context.cpp:3732-3738` |

The printed sentence states the consequence the task asks for: with `--kv int8` the V cache is
quantized, so the AUTO default turns flash attention **on** - which is why this golden is the
*non-flash* path: it is the path the M3 op is ported against (f32 K and V, one query token), not
the path that profile's graph takes. `§6` step 5 says: run those greps, paste their output into the
generator's `printf` lines, and keep every number in the table from the greps, not from memory.

## 5. Template

`tests/golden/gen/gdn_step.c` (T-082's generator) is the structure to copy: `model_open`, the
per-case loop that draws operands from a stream of its own, `ggml_new_tensor_*` + the model's nodes,
`compute_graph`, `write_u32` of the header, the three sections, then the README block with a
`### Cases` table and one line per measured value. `tests/golden/gdn_step_test.zig` is the test
structure to copy: `@embedFile`, the framing call
(`sample.OpCases.init(bytes, sample.op_id_dense_attn)` and `walk.next()`),
container-scope constants, a `comptime` block asserting the block map, and one test per property. Its
`ulp` helper is `compare.ulp` in `tests/golden/compare.zig` - use it, do not write another.

## 6. Steps

1. Write `tests/golden/gen/dense_attn.c` (Appendix A). Run `bash -n tests/golden/gen/run.sh` and
   compile the generator alone to see it parse:
   `zig cc -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off
   -I"$ggml/src" -I"$ggml/include" -I"$ggml/src/ggml-cpu" -D_GNU_SOURCE -DGGML_CPU_GENERIC -UNDEBUG
   tests/golden/gen/dense_attn.c $build/*.o $build/cpu/*.o -o $build/dense_attn -lm -lc++
   -Wl,--gc-sections`, with `$ggml` and `$build` as `run.sh` sets them.
2. Add `dense_attn` to `ops_gen` and to the second-framing loop, and widen the framing heredoc's
   `op_id` row (Appendix C). Check: `grep -n dense_attn tests/golden/gen/run.sh` prints 3 lines.
3. `bash tests/golden/gen/run.sh` twice; `git status --short tests/golden/ops/` after each run must
   show `dense_attn.bin` and no other `M`. Check: `wc -c tests/golden/ops/dense_attn.bin` prints
   `307380`, and `sha256sum` of the two runs agree.
4. Write `tests/golden/dense_attn_test.zig` (Appendix B) with `dense_attn_ulp_max = 0`; run
   `zig build test` and read the failure message, which prints `worst`. Set
   `dense_attn_ulp_max` to that number, keep `assert(worst == dense_attn_ulp_max)`, and paste the
   same number into the test's comment next to the constant. Check: `zig build test` exits 0.
5. Check every printed number in the new README section against the greps of `§4.6` and the source
   lines of `§4.3`: for each `file:line` in the section, `sed -n 'Np' <file>` must print the line the
   sentence names. Check: `grep -c 'llama-graph.cpp:2' tests/golden/ops/README.md` is at least 6.
6. `zig fmt --check src tests`, `fitness/run.sh . "$TMPDIR/fit"`, and read
   `"$TMPDIR/fit"/*.json` for `no-vacuous-asserts` and the counts of `§8`.

## 7. Tests

`tests/golden/dense_attn_test.zig` (each name is the `test "..."` string):

1. `"the file is three cases of the second framing's fifth kind"` - `sample.OpCases.init(bytes,
   sample.op_id_dense_attn)` and three `next()` calls return three cases, and a fourth returns
   `null`; each case's `element_count`, `aux_count` and `output_count` equal `attn_element_count`,
   `attn_aux_count` and `attn_output_values` (`19_456`, `11`, `6_144`), and
   `bytes.len == 3 * (16 + 4 * (attn_element_count + attn_aux_count + attn_output_values)) =
   307_380`. Negative space, each one a header the test builds in its own buffer, not the file:
   `OpCases.init(bytes, sample.op_id_dense_attn + 1)` then `next()` answers `error.UnknownOp`
   (`sample.zig:342`); a header with `aux_count = 0` answers `EmptyOpCase` (`:346`) - the reason the
   block is split; `element_count = 99_585` answers `TooManyOpElements` (`:347`);
   `aux_count = 513` answers `TooManyOpAuxValues` (`:348`); and a buffer of four whole cases answers
   `OpCaseCountTooLarge` (`:400`), which is what pins `attn_case_count = 3` *at* the limit
   `op_case_count_max` rather than under it.
2. `comptime` block - the block map is the map: `attn_q_offset == 0`, `attn_gate_offset == 6144`,
   `attn_k_offset == 12288`, `attn_v_offset == 15872`, `attn_v_offset + attn_kv_values ==
   attn_element_count`, and each range ends before the next begins (`assert(attn_gate_offset +
   attn_gate_values == attn_k_offset)`); in the aux section `attn_mask_offset == attn_scalars` and
   `attn_mask_offset + attn_mask_values == attn_aux_count`; and
   `attn_element_count <= sample.op_element_count_max`, `attn_aux_count <= sample.op_aux_count_max`,
   `attn_output_values <= sample.op_output_count_max`, `attn_case_count == 3`.
   These are fixture-shape asserts: they read the constants, and step 4's length assert reads the
   file, so the two together fire when a range or a case count moves.
3. `"each case declares the heads, the rows and the position it is run at"` - for case `i`,
   `aux[attn_scalar_head_count] == 24`, `[attn_scalar_kv_head_count] == 2`,
   `aux[attn_scalar_n_kv]` is `1, 7, 7` in order, and `aux[attn_scalar_query_pos]` is `0, 6, 3` in
   order - read with `compare.f32_at(case.aux, index)`, the helper `ops_test.zig:46` already names. A header that lay out the block another way fails here before any value is compared.
4. `"the padding rows of the one-key case are zeros and the case names its own n_kv"` - case 0:
   `n_kv == 1`; every value of `K` and `V` from row 1 on is `0.0` (a loop with a counter asserted to
   cover `6 * 2 * 256` values). The negative space is the reader: the exact comparison of `§5`
   item 5 for case 0 passes only when the sum runs over the 1 declared row, so a reader that walked
   `attn_rows` rows gets 7 keys, three of them score 0, and the case fails.
5. `"a mask of minus infinity removes its rows from the weights"` - case 2's mask holds `0.0f` in
   rows 0..3 and `-INFINITY` in rows 4..6 (asserted on the file's own f32 values with
   `std.math.isInf` and the sign), and the recomputed `w[r]` for rows 4..6 is `0` while rows 0..3 are
   `> 0` and sum with `inv` to a row weight of sum 1 within the bound. Case 1's mask is all `0.0f`
   with all 7 rows visible: the same weight assert runs with 7 non-zero weights, so the mask guard is
   pinned from both sides of the bound (4 visible, 7 visible, and 1 visible in case 0).
6. `"query head h reads kv head h/12, for every element"` - for case 1: each `out[h*256+e]` is within
   `dense_attn_ulp_max` of the value recomputed from kv head `h / attn_ratio`, and is more than
   `dense_attn_ulp_max` away from the value recomputed from kv head `attn_kv_head_count - 1 -
   h / attn_ratio`; the second half is the negative space, and it is what separates `h/12` from
   `h%2`, from `h/13`, from "both heads at once". Also asserts the two halves of the group: head 0
   and head 11 share a kv head, head 11 and head 12 do not.
7. `"the gate is applied elementwise as sigmoid"` - for case 1, `out[i] / (attn[i])` equals
   `1/(1 + exp(-gate[i]))` within the bound for every `i`, and the 6144 gate values are not constant
   (`gate[0] != gate[1]` and the largest minus smallest exceeds 1.0): a test that assumed a constant
   gate would pass with the gate ignored.
8. `"the whole case is recomputed exactly where the arithmetic is exact, and within the recorded ulp
   difference where it is not"` - per case, `worst = max ulp(out, recomputed)`;
   `assert(worst == dense_attn_ulp_max)` (the bound *is* the measured worst, not a slack pin) and
   `assert(dense_attn_ulp_max >= 1)` because the softmax's exp is a polynomial and an exact match
   would mean the README's exp table is a lie.
9. `"the file's three cases disagree with each other"` - `out` of case 1 differs from case 0 and
   case 2 at some index (guards against a generator that wrote one case three times), and their
   operand blocks differ at some index.
10. README needles, each `std.mem.indexOf` on `@embedFile("ops/README.md")`, verbatim from the
    regenerated file: `"## Dense attention (the second framing's fifth case kind)"`, the section's
    case-table row `| dense_attn.bin |`, `"head 0..11 -> kv 0, head 12..23 -> kv 1"`,
    `"llama-graph.cpp:2660"`, `"llama-graph.cpp:2694"`, `"qwen4exp.cpp:852"`,
    `"ggml-cpu/ggml-cpu.c:1186"`, `"GGML_TYPE_F16"`, `"--kv int8"`, `"flash attention"`, and the
    section's recorded exp-comparison heading. Order is pinned by offsets, the way `ops_test.zig`
    does: `rope_section < step_section < attn_section`, so moving the new program along `run.sh`'s
    loop moves the last assert.
11. `tests/golden/ops_test.zig`: its length assert gains
    `assert(dense_attn_bin.len == 307_380);`, its total gains `total += dense_attn_bin.len;` and its
    needles gain `"dense_attn.bin"`; `assert(total < op_file_bytes_max)` then holds at
    `2 391 716 < 4 194 304`.

## 8. Fitness risks

- `referenced-files` / `registered-files`: the new `.c` and `.bin` are not Zig; `dense_attn_test.zig`
  must be reachable from the golden test step the way `gdn_step_test.zig` is (the step adds
  `tests/golden/*_test.zig` files - `build.zig` unchanged only if that is a glob; if it lists them,
  `build.zig` gains one line, and `§3`'s `build.zig` row then becomes `+1`).
- `tests` grows by the number of `test` declarations in the new file (10 named tests above), so the
  count never shrinks. `assert_density`: the new file must carry at least two asserts per test
  function and none of them a restatement; the `comptime` block's map asserts are shape asserts on
  constants, and the file-length assert reads the fixture. `no-vacuous-asserts` gate: `assert(worst
  == dense_attn_ulp_max)` fires when the arithmetic moves; the range asserts in the `comptime` block
  compare offsets against offsets (they fire if a range moves), and no assert compares a constant
  with itself.
- `line_length_max` 100: the long `printf` lines of the README block are the risk; break them the way
  `gdn_step.c` does. `fn_lines_max` 70: `graph_attention` and `reference_attention` are the two that
  could pass it - split the reference into `reference_scores` and `reference_weights` if so.
- `usize_count` (44 at T-083): the new test declares its offsets as `usize` because they index
  slices. Keep the count of new `usize` mentions to the offsets the framing already uses as `usize`
  and give the widths in the constants as `u32` (`attn_element_count: u32`), matching `gdn_step_test`.
- Determinism of the golden bytes: the generator runs one graph per case through `compute_graph`
  (one thread, `ops_common.h:302`), draws every operand from a `splitmix64` stream of its own, and
  writes only f32 K and V - no flash path, no fused node, no `GGML_CPY` of f16. `run.sh` twice must
  print identical hashes (`§6` step 3).
- `mutation_ok`: the pass plants on changed lines outside `test`, `comptime` and `/// Test helper`
  bodies. The framing's counts live in `sample.zig`, which this task only gains a constant in, so
  planted mutants will be few; the two things a plant can reach in the new test are container-scope
  constants (`attn_ratio`, `dense_attn_ulp_max`, the offsets) and `§7` items 6 and 8 name the literal
  each one is pinned against, and `§7` item 2 says the offsets are pinned in a `comptime` block,
  which the tool does not plant in - the build rejects a moved offset, no test kills it.
- Prediction below is counted from the tree by the commands in the block's comment, not by
  `fitness/run.sh`, which was not run in this session.

```fitness-prediction
{"files": 50, "tests": 397, "loc": 21150, "fn_lines_max": 65, "line_length_max": 100,
 "asserts": 500, "assert_density": 2.02, "usize_count": 56, "todo_count": 0,
 "vacuous_asserts": 0, "swallowed_errors": 0, "unreferenced_files": 0, "unregistered_files": 0,
 "layer_violations": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "mutation_ok": 1, "fuzz_ok": 1}
```
`files` counts one new `.zig` under `tests/`; `tests` is 387 today plus 10 new declarations; `loc`
is today's 20 429 plus the ~430 lines of the new `.c` (the analyzer's `loc` includes `tests/`'s Zig
and the new generator's C, so it moves up); `fn_lines_max` and `usize_count` unchanged unless the new
test's offsets push `usize_count` - that one is a guess, the rest are counts. `fuzz_edges` is left
out: it moves with the fuzzer, not with this change.

## 9. Out of scope

- No product code: nothing under `src/` changes, and no `src/ops/attention.zig` is started.
- Do not touch the framing limits (`sample.op_element_count_max`, `op_aux_count_max`,
  `op_output_count_max`, `op_case_count_max`), `op_file_bytes_max` in `ops_test.zig`, or the
  `OpCases` walk itself; `sample.zig` gains only `op_id_dense_attn` and a comment.
- One golden file. No `dense_attn2.bin`, no multi-token case, no `n_kv` above 7, no second `op_id`,
  no f16 or quantized K/V case (M4 flash attention is its own task), no QSA top-k case.
- Do not link llama.cpp or call `build_attn_mha` from the generator; the generator builds the nodes
  the model builds and links only the ggml files `run.sh` already compiles. No new file in
  `run.sh`'s compile lists, no new `-D` flag, no change to `cflags`.
- No mutation run over all of `src/` or all of `tests/`; the round's own pass is enough. Do not
  write a report file other than the round's own.
- No RMSNorm or RoPE in the graph (they have their goldens), no output projection `wo`, no
  `kq_bias`, no sinks, no soft-capping, no ALiBi (`max_bias = 0.0f` stays).

## Appendix A: `tests/golden/gen/dense_attn.c`

The file the implementer types, in the shape of `tests/golden/gen/gdn_step.c` (its includes, its
`main` that opens the model, loops the cases, and prints its README block). Not compiled in this
session - `§6` steps 1 and 3 compile and run it, and step 4 turns its output into the Zig constants.

```c
/* tests/golden/gen/dense_attn.c - golden data for the dense attention core of the qwen4exp model:
 * masked softmax of Q K^T * kq_scale over the KV heads ggml broadcasts to, times V, times
 * sigmoid(gate), for one query token. The model's dense attention is
 * third_party/strata-llama/src/models/qwen4exp.cpp:775-853: the branch it takes is the dense one,
 * qwen4exp.cpp:786 (`const bool qsa = mctx_hyb->get_idx() != nullptr && ...` - the indexer is null
 * in the graph this golden reproduces), and its scale is qwen4exp.cpp:838. The attention body is
 * llm_graph_context::build_attn_mha (third_party/strata-llama/src/llama-graph.cpp:2591) called from
 * the KV-cache overload of build_attn (llama-graph.cpp:2839, the call at :2887) with n_kv_max = 0,
 * so the graph is the non-flash one, the else-branch at llama-graph.cpp:2659-2712. The gate is
 * qwen4exp.cpp:816 (ggml_cont_2d of the second half of the Q projection, [6144, n_tokens]) and the
 * gate is applied at qwen4exp.cpp:849 and :852.
 *
 * RoPE and RMSNorm of Q and K are inputs of this op, not part of it: those goldens are mrope.bin
 * and rms_norm.bin. The case's operands are the post-norm, post-RoPE tensors.
 *
 * The K and V the graph reads are f32. The M3 serve profile asks for an int8 KV cache
 * (strata-iq3_s.json, `--kv int8`), which is quantized, and a quantized V cache turns flash
 * attention on (third_party/strata-llama/src/llama-context.cpp:3732-3738). That profile is
 * recorded at the end of the README section; the bytes here are the non-flash path, the one M3
 * ports.
 */

#include "ops_common.h"

/* the dense attention layer of qwen4exp, read from the shards and refused otherwise */
#define attn_head_count      24u  /* qwen4exp.attention.head_count */
#define attn_kv_head_count    2u  /* qwen4exp.attention.head_count_kv */
#define attn_head_elements  256u  /* qwen4exp.attention.key_length == value_length */
#define attn_ratio           12u  /* attn_head_count / attn_kv_head_count */
#define attn_rows             7u  /* K and V rows one case holds; the largest n_kv here */
#define attn_scalars          4u  /* head count, kv head count, n_kv, query position */
#define attn_mask_values  attn_rows
#define attn_aux_count  (attn_scalars + attn_mask_values)                 /* 11 values */
#define attn_q_values  (attn_head_count * attn_head_elements)              /* 6144 */
#define attn_gate_values attn_q_values                                     /* 6144 */
#define attn_kv_values (attn_kv_head_count * attn_rows * attn_head_elements) /* 3584 */
#define attn_element_count (attn_q_values + attn_gate_values + 2 * attn_kv_values) /* 19456 */
#define attn_output_values attn_q_values                                   /* 6144 */
#define attn_case_count       3u  /* cases in the file; op_case_count_max is 3 */

/* element offsets of the input section, head-major for Q and the gate, kv-head-major then row
 * then element for K and V; the Zig test declares the same six numbers */
#define attn_q_offset          0u
#define attn_gate_offset  attn_q_offset + attn_q_values               /* 6144 */
#define attn_k_offset    attn_gate_offset + attn_gate_values          /* 12288 */
#define attn_v_offset    attn_k_offset + attn_kv_values               /* 15872 */

/* the aux section: four scalars, then the mask */
#define attn_scalar_head_count      0u
#define attn_scalar_kv_head_count   1u
#define attn_scalar_n_kv            2u
#define attn_scalar_query_pos       3u
#define attn_mask_offset  attn_scalars                                /* 4 */

/* one operand pool per drawn tensor, so the case's operands are drawn in the order the README
 * lists them and each keeps its own splitmix64 stream (ops_common.h) */
#define attn_stream_base  0x9E3779B970000000ull
#define attn_scale_lo     (-8.0f)
#define attn_scale_hi     8.0f

/* the three cases: rows the mask hides, and the position the query stands at */
static const struct attn_case {
    uint32_t n_kv;
    uint32_t query_pos;
    uint32_t hidden_from;   /* mask rows hidden_from..attn_rows-1 are -INFINITY, the rest 0.0f */
} attn_cases[attn_case_count] = {
    { 1u, 0u, 7u },  /* one key, nothing hidden; rows 1..6 are zero padding no reader may use */
    { 7u, 6u, 7u },  /* seven keys, the query at the last position, nothing hidden */
    { 7u, 3u, 4u },  /* the query at position 3: rows 4, 5 and 6 are hidden by the mask */
};

static float attn_input[attn_element_count];
static float attn_aux[attn_aux_count];
static float attn_out[attn_output_values];
static float attn_ref[attn_output_values];
static float attn_work[context_bytes / sizeof(float)];

/* the model's dense non-flash attention as a graph, one query token. The nodes and their order are
 * llama-graph.cpp:2609-2611, 2660, 2665, 2694, 2704, 2712, 2714 and qwen4exp.cpp:849, 852. */
static int graph_attention(struct ggml_context * ctx, uint32_t n_kv, float kq_scale,
                           const float * q, const float * gate, const float * k, const float * v,
                           const float * mask, float * out) {
    assert(n_kv >= 1u && n_kv <= attn_rows);
    struct ggml_tensor * q_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, attn_head_elements,
                                                  attn_head_count, 1u);      /* [256, 24, 1] */
    struct ggml_tensor * k_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, attn_head_elements,
                                                  n_kv, attn_kv_head_count, 1u); /* [256, n, 2, 1] */
    struct ggml_tensor * v_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, attn_head_elements,
                                                  n_kv, attn_kv_head_count, 1u);
    struct ggml_tensor * gate_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, attn_q_values, 1u);
    struct ggml_tensor * mask_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, 1u, 1u);
    q_t = ggml_permute(ctx, q_t, 0, 2, 1, 3);   /* [256, 1, 24, 1]: build_attn_mha :2609 */
    k_t = ggml_permute(ctx, k_t, 0, 2, 1, 3);   /* [256, n, 2, 1]:                 :2610 */
    v_t = ggml_permute(ctx, v_t, 0, 2, 1, 3);   /*                                 :2611 */
    struct ggml_tensor * kq = ggml_mul_mat(ctx, k_t, q_t);   /* [n, 1, 24, 1]      :2660 */
    ggml_prec_set_acc(kq, GGML_PREC_F32);                    /* accumulate in f32  :2665 */
    kq = ggml_soft_max_ext(ctx, kq, mask_t, kq_scale, 0.0f); /* scale, mask, exp, sum
                                                              * :2694 with f_max_alibi_bias 0 */
    struct ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);   /* [256, 1, 24, 1]    :2704 */
    struct ggml_tensor * attn = ggml_permute(ctx, kqv, 0, 2, 1, 3);   /* [256,24,1]:2712 */
    attn = ggml_cont_2d(ctx, attn, attn->ne[0]*attn->ne[1], attn->ne[2]); /* [6144,1]:2714 */
    struct ggml_tensor * gated = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate_t)); /* :849, :852 */
    if (compute_graph(ctx, gated, attn_work, sizeof attn_work, attn_out) != 0) return 1;
    memcpy(out, attn_out, sizeof attn_out);
    return 0;
}
```

`main` then does, per case: read `qwen4exp.attention.head_count`, `head_count_kv` and `key_length`
with `meta_u32` and `assert` each against the three constants above; draw the four operand tensors
with `rng_seed_stream(rng_u64, attn_stream_base + 4u*case_index + operand_index)` and `rng_fill`
over `[attn_scale_lo, attn_scale_hi]` (the same two helpers `gdn_step.c` uses); zero the padding rows
of K and V beyond `n_kv`; write the four scalars and the mask into `attn_aux`; call
`graph_attention`; and write header, input, aux and output with `write_u32` and `fwrite` exactly as
`gdn_step.c` does. Then, before the README block:

```c
/* the head mapping, measured rather than assumed. K is zero, so every score is 0.0f and every
 * softmax row is uniform whatever Q is; the gate is 1.0f so every head is scaled by the same
 * sigmoid(1.0f); V of kv head 0 is all 1.0f and of kv head 1 all 2.0f. A head that read kv head 0
 * answers a vector equal to head 0's, and one that read kv head 1 a vector equal to head 12's. */
static int measure_head_map(uint32_t * reads, uint32_t rows);
```

`measure_head_map` asserts that each head's vector matches one of those two under `same_values`
(`ops_common.h:565`), that the two groups are `0..11` and `12..23`, and that the mean answer of a
group is closer to its tag (1.0 or 2.0) than to the other; `reads[h]` is what the README prints.

`reference_attention` recomputes the case in plain C on the same operands - the in-order f32 dot,
then `score*scale`, `score += mask`, the row max, `expf(score - max)`, a `double` row sum, `1.0/sum`
in `double` then one conversion to `float`, the `V` dot, and `1.0f/(1.0f + expf(-gate))` - the
kernel's recipe of `ggml-cpu/ops.cpp:5647, 5655, 5668, 5675, 5682-5683` with libm `expf` in place of
ggml's `ggml_v_expf` (`ggml-cpu/vec.h:1278-1306`, reached through the `__SSE2__` branch of
`ggml_vec_soft_max_f32` at `ggml-cpu/vec.cpp:552-559`). `largest_ulp_difference` returns the worst
ulp distance over the 6144 values, and the README table prints one row per case
(`case`, `n_kv`, `largest ulp difference`, `values that differ`). The gate's own sigmoid is libm
`expf` in ggml too (`ggml-cpu/vec.h:936`), so a difference that comes only from the gate would be
zero - the table's numbers are the softmax's polynomial against `expf`.

The README block the program prints starts
`## Dense attention (the second framing's fifth case kind)` and carries: the tensor names
(`q`, `gate`, `k`, `v`, `mask`), the per-case `n_kv` and `query_pos`, the two sections' counts
(`19456`, `11`, `6144`), the measured head-map line
`head 0..11 -> kv 0, head 12..23 -> kv 1`, the source line of every step
(`llama-graph.cpp:2609`, `:2610`, `:2611`, `:2660`, `:2665`, `:2694`, `:2704`, `:2712`, `:2714`,
`qwen4exp.cpp:816`, `:838`, `:849`, `:852`, `ggml.c:3337`, `ggml.c:3348`,
`ggml-cpu/ggml-cpu.c:1186`, `:1221`, `ggml-cpu/ops.cpp:5647`, `:5655`, `:5675`,
`ggml-cpu/vec.cpp:552`), the exp-comparison table, and the serve-profile rows of `§4.6`.

## Appendix B: `tests/golden/dense_attn_test.zig`

Shape copied from `tests/golden/gdn_step_test.zig`: `@embedFile`, container-scope constants, a
`comptime` block for the fixture map, one `test` per property, `sample.OpCases` for the walk and
`compare.f32_at` / `compare.ulp` for the values. Not compiled in this session.

```zig
//! Golden data for the dense attention core of the qwen4exp model, one query token: the masked
//! softmax of Q K^T * kq_scale over the KV heads ggml broadcasts to, times V, times sigmoid(gate).
const std = @import("std");
const assert = std.debug.assert;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const sample = @import("sample.zig");
const compare = @import("compare.zig");

const dense_attn_bin = @embedFile("ops/dense_attn.bin");
const ops_readme = @embedFile("ops/README.md");

const attn_head_count: u32 = 24;
const attn_kv_head_count: u32 = 2;
const attn_head_elements: u32 = 256;
const attn_ratio: u32 = attn_head_count / attn_kv_head_count; // 12
const attn_rows: u32 = 7;
const attn_scalars: u32 = 4;
const attn_mask_values: u32 = attn_rows;
const attn_aux_count: u32 = attn_scalars + attn_mask_values; // 11
const attn_q_values: u32 = attn_head_count * attn_head_elements; // 6144
const attn_gate_values: u32 = attn_q_values;
const attn_kv_values: u32 = attn_kv_head_count * attn_rows * attn_head_elements; // 3584
const attn_element_count: u32 = attn_q_values + attn_gate_values + 2 * attn_kv_values; // 19456
const attn_output_values: u32 = attn_q_values;
const attn_case_count: u32 = 3;

const attn_q_offset: usize = 0;
const attn_gate_offset: usize = attn_q_offset + attn_q_values; // 6144
const attn_k_offset: usize = attn_gate_offset + attn_gate_values; // 12288
const attn_v_offset: usize = attn_k_offset + attn_kv_values; // 15872
const attn_mask_offset: usize = attn_scalars; // 4, in the aux section

/// Largest ulp difference this file's recomputation measures against the recorded bytes. It is the
/// measurement, not a slack: the last assert of the case test keeps it equal. The softmax's exp is
/// ggml's `__m128` polynomial (`ggml-cpu/vec.cpp:552-559` of `ggml_vec_soft_max_f32`), so this is
/// above zero; the gate's sigmoid is libm `expf` in ggml too (`ggml-cpu/vec.h:936`).
const dense_attn_ulp_max: u32 = 0; // set to the `worst` the first run prints (S6 step 4)

comptime {
    assert(attn_q_offset + attn_q_values == attn_gate_offset);
    assert(attn_gate_offset + attn_gate_values == attn_k_offset);
    assert(attn_k_offset + attn_kv_values == attn_v_offset);
    assert(attn_v_offset + attn_kv_values == attn_element_count);
    assert(attn_mask_offset + attn_mask_values == attn_aux_count);
    assert(attn_element_count <= sample.op_element_count_max);
    assert(attn_aux_count <= sample.op_aux_count_max);
    assert(attn_output_values <= sample.op_output_count_max);
    assert(attn_case_count == 3 and attn_case_count <= sample.op_case_count_max);
}

/// Test helper: the kq_scale of `qwen4exp.cpp:838` for this head width, and it is exact here
/// because 256 is a power of two.
const kq_scale: f32 = 1.0 / @sqrt(@as(f32, attn_head_elements));

/// Test helper: the model's dense non-flash attention for one case, plain f32, reading the case's
/// own `n_kv`. Order of the steps: the `kq` dot of `llama-graph.cpp:2660`, the kernel's scale and
/// mask (`ggml-cpu/ops.cpp:5647`, `:5655`), its max, exp and double sum (`:5668`, `:5675`), its
/// `1.0/sum` in double then one conversion (`:5682-5683`), the `kqv` dot (`:2704`) and the gate
/// (`qwen4exp.cpp:849`, `ggml-cpu/vec.h:936`).
fn referenceCase(case: sample.OpCase, kv_of_head: u32, out: *[attn_output_values]f32) void { ... }
```

`referenceCase` is one loop over heads (`h` in `0..24`) and, for head `h`, over the `n_kv` rows read
from `case.input[attn_k_offset + (kv_of_head*attn_rows + r)*attn_head_elements ..]`; `§4.5` is its
body. The tests are `§7` items 1 to 10. The `worst` value item 8 prints on failure is
`{d}`-formatted from `dense_attn_ulp_max`'s comparison, which is where step 4's number comes from.

## Appendix C: `run.sh`, `sample.zig`, `ops_test.zig`

`tests/golden/gen/run.sh` (base: 310 lines). Three changed lines; every other line stays.

```diff
@@ -102,7 +102,7 @@ rm -rf "$out_dir" && mkdir -p "$out_dir"
 # every generator writes its own output file under $ops, so the files are removed first
 # (rm -rf "$out_dir" above), and one program that wrote to the wrong name would leave a
 # golden missing rather than stale.
-ops_gen=(rms_norm matvec swiglu rope mrope router conv1d gdn_step)
+ops_gen=(rms_norm matvec swiglu rope mrope router conv1d gdn_step dense_attn)
 for program in "${ops_gen[@]}"; do
     zig cc $cflags "-I$gen" "$gen/$program.c" $build/*.o $build/cpu/*.o -o "$build/$program" \\
         $link 2>"$log_dir/$program-compile.log" || die "compiling the generator $program"
@@ -193,7 +193,7 @@ printf '| --- | --- | --- | --- |\\n'
-printf '| `op_id` | `u32` | the kind of case; `0` is mRoPE, `1` is the MoE router, `2` is the causal conv1d and `3` is the DeltaNet recurrent step, the four kinds this framing holds |\\n'
+printf '| `op_id` | `u32` | the kind of case; `0` is mRoPE, `1` is the MoE router, `2` is the causal conv1d, `3` is the DeltaNet recurrent step and `4` is the dense gated attention, the five kinds this framing holds |\\n'
@@ -302,7 +302,7 @@ for program in rope mrope router conv1d gdn_step; do
-for program in rope mrope router conv1d gdn_step; do
+for program in rope mrope router conv1d gdn_step dense_attn; do
     "$build/$program" >> "$ops/README.md" || die "appending the $program section of the README"
 done
```

`tests/golden/sample.zig`, after `op_id_mrope` at `:281` - the file names the four kinds in the
comment above that constant, and it becomes five:

```zig
pub const op_id_router: u32 = 1;
pub const op_id_conv1d: u32 = 2;
pub const op_id_delta_net_step: u32 = 3;
/// The fifth kind of case this framing holds: the dense gated attention of the qwen4exp model, one
/// query token. Its three cases are `tests/golden/ops/dense_attn.bin`.
pub const op_id_dense_attn: u32 = 4;
```

(The names and order of the three constants above are what the base file holds; the new one goes at
the end of that group, before `op_element_count_max` at `:287`. Grep `op_id_` in the file before
placing it, and keep the comment's count in step with the group - the comment that lists the kinds
is one owner of that count, `§7` item 10's needle for `op_id` is another.)

`tests/golden/ops_test.zig`: add `const dense_attn_bin = @embedFile("ops/dense_attn.bin");` beside
the other six (`:40`-ish, where `conv1d_bin` and `gdn_step_bin` are declared),
`assert(dense_attn_bin.len == 307_380);` in the `comptime` block after `gdn_step_bin`'s (`:70`),
`total += dense_attn_bin.len;` in the budget sum (with the comment above it, `:176-179`, naming the
new file's bytes), the two needles `"dense_attn.bin"` and `"Dense attention"` in the README test, and
the order assert of `§7` item 10 over the three section offsets. The budget comment at `:33-38`
gains the eighth file's bytes; `2 391 716 < 4 194 304` holds.
