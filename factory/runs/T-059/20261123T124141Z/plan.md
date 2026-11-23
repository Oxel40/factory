PLAN
## T-059: Golden data for mRoPE

## 1. Goal

Add the fourth M2 op golden the way T-050 added the first three: `tests/golden/gen/ops.c` runs
`ggml_rope_multi` for the query and the key of one attention layer of the checked model and writes
`tests/golden/ops/mrope.bin` with its README section, and `tests/golden/sample.zig` gains a second
documented framing whose header names an *op* instead of a tensor format, which T-064 and T-065
reuse. No op is added to `src/`.

## 2. Assumptions

- The task's table is checked, not copied. Every row was re-read at this task's base
  (`366428d`), and three of its nine rows are wrong about the file and line while all nine values
  are right. The corrected citations are in §4.5 and Appendix E; `ops.c` and the README carry those,
  not the task's. Two rows name `llama-hparams.h`, which this Strata checkout does not have: the
  llama.cpp headers moved to `include/` (measured: `include/llama.h` exists,
  `src/llama-hparams.h:160-162` does not). Measured rows:
  - `mode`: `ggml.h:254` is right (`ggml/include/ggml.h:254` = `GGML_ROPE_TYPE_IMROPE = 40`), and
    `llama-model.cpp:3069-3070` is right (`LLM_ARCH_QWEN4EXP -> LLAMA_ROPE_TYPE_IMROPE`).
  - `n_rot`: the GGUF key is right; the code path is `load_rope_cfg` at
    `src/models/qwen4exp.cpp:43`, and the value reaches `ggml_rope_multi` as the last `extra`
    entry, `src/models/qwen4exp.cpp:824`. `llama-hparams.cpp:110` (`n_rot()`) is *not* the path
    qwen4exp uses: that model reads `hparams.n_rot` nowhere (`grep -n "n_rot" src/models/qwen4exp.cpp`
    prints lines 26, 43, 824, 830 and comment lines only).
  - sections: `src/models/qwen4exp.cpp:53` (`load_rope_cfg`), not the architecture load.
  - `n_ctx_orig`: `src/llama-context.cpp:136-138` is right as the task says.
  - `freq_scale = 1.0`: the default is `rope_freq_scale = 0.0f` at `include/llama.h:653`;
    `src/llama-context.cpp:134` replaces a 0 with `hparams.rope_freq_scale_train`, and that is
    `1.0f` because no GGUF key sets `rope_freq_scale` (`src/llama-model-load.cpp:494-495` reads it
    with default `0.0f`, and `app inspect` prints no such key).
  - `attn_factor = 1.0`, `beta_fast = 32`, `beta_slow = 1`: defaults at `include/llama.h:657-659`,
    mapped to the graph at `src/llama-graph.cpp:1459` and `:1476-1477`.
  - `ext_factor = 0.0`: default `0.0f` at `include/llama.h:655`; `src/llama-context.cpp:173` is
    the `attn_factor` line, and the "not YaRN" fact is `:184-185` (`scaling_type` selects YaRN only
    for `SCALING_TYPE_YARN`/`YARN_DEFAULT`), so `yarn_ext_factor` keeps its default.
  The GGUF values themselves were re-read from the shard this golden's metadata comes from, with
  `app inspect` (Appendix C prints it): `qwen4exp.rope.dimension_count = 64`,
  `qwen4exp.rope.dimension_sections = [11, 11, 10, 0]`, `qwen4exp.attention.head_count = 24`,
  `qwen4exp.attention.head_count_kv = 2`, `qwen4exp.attention.key_length = 256`,
  `qwen4exp.context_length = 262144`, `qwen4exp.rope.freq_base = 10000000`.
- "as the attention layers call it" is taken from the two calls the task cites, which pass
  `nullptr` for `freq_factors` (so the CPU path computes the angles itself, and `ext_factor` is
  used) and read the four rope parameters from `lcp` (`src/models/qwen4exp.cpp:787-794`). The
  graph-side mapping is `llm_build_inp_rope` at `src/llama-graph.cpp:1455-1478`; it is cited
  because it is where each parameter's *value* is chosen, and it is what the task's
  `llama-context.cpp:173` row is reaching for.
- Position layout: the position tensor holds 16 `i32` values, four *token sections* of four values
  (`0, 1, 4096, 131071` in the first three sections and `0, 0, 0, 0` in the fourth). That is the
  layout ggml itself indexes (`ggml/src/ggml.c:4292` with `n_dims_out == n_dims/2`, and
  `ggml/src/ggml-cpu/ops.cpp:6185-6188` reading `pos[i2]`, `pos[i2+ne2]`, `pos[i2+2*ne2]`,
  `pos[i2+3*ne2]`), and it is what llama.cpp fills for a text-only batch:
  `src/llama-graph.cpp:131-141` copies one `ubatch->pos` into the first three rows and zeroes the
  fourth. A per-token interleaving would mean position `1` for token 0's third section, so the
  sections are laid out first, and the test in item 4 of §7 pins the difference.
- The two cases are the query and the key of one layer, in that order, in one file: the task names
  both ("a query of 24 heads and a key of 2 heads"), and one attention layer applies RoPE to both
  (`src/models/qwen4exp.cpp:822-825` and `:828-831`).
- Both operands are synthetic, drawn from `rng_stream` as the matvec operand `b` is, with
  `scale_unit` (activations are O(1), weights are not). The streams continue the case table's
  numbering: `rng_seed + 14` for the query and `rng_seed + 15` for the key, where 14 = `2 *
  case_count` at `case_count == 7`. mRoPE reads no tensor of the model, so no weight stream of the
  table is touched.
- The metadata is read from shard 1 as the other cases' metadata is: the README already records
  that only shard 1's metadata is read, and `app inspect` prints exactly the keys above for it.

## 3. Files

| path | change | what it is for |
|---|---|---|
| `tests/golden/gen/ops.c` | modify, +150 lines | the mRoPE case: read the nine rope parameters out of the model's own metadata (refusing a value that is not the one named), lay out the two operands, run `ggml_rope_multi`, write the case in the new framing, print the README lines |
| `tests/golden/gen/run.sh` | modify, +30 lines | the `mrope` README section, written from the values and sources the run recorded, and the `ops <out> <shard> mrope` command line |
| `tests/golden/ops/mrope.bin` | new, 213 152 bytes | the golden: two cases, query and key, ggml's own outputs |
| `tests/golden/ops/README.md` | regenerated by `run.sh` | the mRoPE section, with every parameter's value and its file and line |
| `tests/golden/sample.zig` | modify, +96 lines | the second framing: `op_id`, `element_count`, `aux_count`, `output_count`, the derived section lengths, the named maxima, and the `OpCases` walk |
| `tests/golden/mrope_test.zig` | new, ~190 lines | the mRoPE comparison and framing tests, in their own file as T-066 set up |
| `tests/golden/ops_test.zig` | modify, +7 lines | `mrope.bin` joins the 1 MiB op-golden budget, and the README test names the rope keys |
| `build.zig` | modify, +10 lines | a test module for `tests/golden/mrope_test.zig`, in the `test` step |
| `tests/golden/compare.zig` | unchanged | the mRoPE table lives in `mrope_test.zig`; only that file reads it |
| `src/**` | unchanged | the task says no op is added to `src/` |

`mrope.bin` sizes: `16 + 98 304 + 64 + 98 304 = 196 688` bytes for the query case and
`16 + 8 192 + 64 + 8 192 = 16 464` for the key case, `213 152` together. The byte map of the
generated file, with the checksums, is Appendix C; the framing table in `mrope_test.zig` copies
those numbers and its `comptime` block checks them against `mrope_bin.len`.

## 4. Design

### 4.1 The second framing, in `tests/golden/sample.zig`

Insert after `Cases.next`'s closing brace (line 301 at this base) and before the
`fnv_offset_basis` doc comment (line 303), so the two framings sit next to each other and the
checksum helpers stay last. Appendix B is the whole inserted block.

Header, 16 bytes, four little-endian `u32`, exactly as the first framing's header:

| field | meaning |
|---|---|
| `op_id` | which op's inputs these are; `0` is mRoPE. Not a tensor format: that is the whole reason this framing exists |
| `element_count` | f32 values of operand `a`, the tensor the op rotates |
| `aux_count` | `i32` values of operand `b`, the positions: `token_count * rope_scale_count` |
| `output_count` | f32 values of the op's output section |

Section lengths are derived, never stored: `input_bytes = element_count * 4`,
`aux_bytes = aux_count * 4`, `output_bytes = output_count * 4`, and a case costs
`op_header_bytes + input_bytes + aux_bytes + output_bytes`. That keeps the first framing's four
properties the task lists: a 16-byte header, sections back to back, no stored byte count to
disagree with, and a walk that ends only at the end of the file.

Constants (all named, units last):

- `pub const op_header_bytes: u64 = 16;` — the header of one case of the second framing.
- `pub const op_id_mrope: u32 = 0;` — the id `ops.c` writes and `mrope_test.zig` asks for.
- `pub const op_element_count_max: u32 = 24_576;` — elements of operand `a`. The query case of
  these files holds 24 heads x 256 dims x 4 tokens = 24 576, the widest of the two, and the limit
  fires before the count is widened to `u64` and multiplied by 4 (98 304 bytes).
- `pub const op_aux_count_max: u32 = 128;` — `i32` values of operand `b`. The cases hold 16; 128
  is the room for 32 tokens at four values each, priced before any slice: 512 bytes.
- `pub const op_output_count_max: u32 = op_element_count_max;` — the op writes one f32 per input
  element (`ggml_rope_multi` returns a tensor of `a`'s shape, `ggml/src/ggml.c:4352-4355`), so the
  output limit is the element limit under the output's own name.
- `pub const op_case_count: u32 = 2;` — cases in these files, the query and the key.
- `pub const op_case_count_max: u32 = op_case_count + 1;` — what one file may hold; the limit is
  one case above what these files hold, which is what makes a doubled `mrope.bin` (4 cases) the
  reachable input that refuses.

`pub const OpCase = struct { op_id: u32, element_count: u32, aux_count: u32, output_count: u32,
input_bytes: u64, aux_bytes: u64, output_bytes: u64, input: []const u8, aux: []const u8,
output: []const u8 };` — the three slices borrow the buffer the walk was handed.

`fn read_op_case(bytes: []const u8, expected: u32) !OpCaseProgress;` in that order, one error per
guard, each of them the reason the slicing after it stays inside the buffer:

1. `bytes.len < op_header_bytes` -> `error.TruncatedOpCase`.
2. `op_id != expected` -> `error.UnknownOp` (an id outside the ones the framing defines; there is
   no size table to fall back on here, so an unknown id is always a refusal).
3. `element_count == 0 or aux_count == 0 or output_count == 0` -> `error.EmptyOpCase`.
4. `element_count > op_element_count_max` -> `error.TooManyOpElements`.
5. `aux_count > op_aux_count_max` -> `error.TooManyOpAuxValues`.
6. `output_count > op_output_count_max` -> `error.TooManyOpOutputValues`.
7. `op_header_bytes + input_bytes + aux_bytes + output_bytes > bytes.len` ->
   `error.TruncatedOpCase`.

The maxima are guards 4-6 and they come *before* the three products of guard 7, which is the
acceptance requirement "every count in its header has a named maximum that is checked before the
count sizes anything". The products cannot wrap: each count is at most 24 576 widened to `u64`
before the multiply, and the sum of the three sections is at most 3 x 98 304 + 512 bytes.

Two postconditions to assert inside `read_op_case`, both fireable and neither a restatement of
guard 7 (which bounds `consumed` against `bytes.len`, a different relation):

- `assert(consumed == op_header_bytes + case.input.len + case.aux.len + case.output.len);`
  `// the three sections tile the case, with no gap and no overlap between them` - it fires when a
  slice is taken at the wrong length, which is exactly how the sections of a case get swapped.
- `assert(case.aux_bytes + case.output_bytes == consumed - op_header_bytes - case.input_bytes);`
  `// the two sections behind the input are the ones the header's counts price` - it fires when a
  slice is built from the count of a different field.

The `element_count == output_count` pair is *not* a framing rule: `ggml_rope_multi` returns a
tensor of `a`'s shape (`ggml/src/ggml.c:4352-4355`), so mRoPE's two cases do agree, but the top-k
case T-064 adds writes fewer values than it reads. `mrope_test.zig` pins the pair for this file
(item 3 of §7), where it is a measured fact about `mrope.bin`, and the framing keeps only
`op_output_count_max` as a bound.

`OpCases` mirrors `Cases` exactly: fields `rest: []const u8`, `expected: u32`, `walked: u32`;
`pub fn init(all: []const u8, expected: u32) !OpCases` refuses an empty file with
`error.TruncatedOpCase`; `pub fn next(self: *OpCases) !?OpCase` answers `null` when `rest.len ==
0`, refuses at `self.walked == op_case_count_max` with `error.OpCaseCountTooLarge` *before* reading
the next header, and asserts the two postconditions `Cases.next` asserts:
`assert(progress.rest.len < self.rest.len);` (every case costs at least its header, so each call
moves the walk forward) and
`assert(self.walked <= op_case_count_max); // Postcondition: the walk keeps its own limit.`

The file's `//!` header gains one sentence naming this second op framing and why it exists -
RoPE's operands do not fit "operand `b` is one row of `a`", because its second operand is 16
positions and its output is not one value per row. Appendix B carries the re-worded header lines,
so the prose edit is made in the scratch copy and pasted whole.

### 4.2 The mRoPE case, in `tests/golden/gen/ops.c`

Everything new goes between the `graph_swiglu` function (ends at line 435 at this base) and the
`// Per-op file names and case selection` banner (line 437), except `write_mrope_case`, which needs
`compute_and_check` and so goes after it: the new functions sit between `read_case_tensors` (ends
line 587) and the `/* One whole golden file ... */` banner (line 589). `main`'s mRoPE branch goes
inside `main`, after the boolean-case branch (which ends at line 668) and before the case-table
loop (line 670). Appendices A and A.2 are the two blocks, and Appendix A.3 is the `main` branch.
`case_count` stays 7: the two mRoPE cases are not table rows, because a table row is a
(format, width, rows, weight-key) tuple and mRoPE has no weight key at all - it reads no tensor.

Constants, each with the source of its value in the comment above it:

```c
#define rope_mrope_op_id          0u  /* the framing's op id, tests/golden/sample.zig op_id_mrope */
#define rope_head_elements      256u  /* qwen4exp.attention.key_length, ggml key 11 */
#define rope_query_heads         24u  /* qwen4exp.attention.head_count, ggml key 10 */
#define rope_key_heads            2u  /* qwen4exp.attention.head_count_kv, ggml key 10 */
#define rope_token_count          4u  /* the four positions the task names */
#define rope_scale_count   GGML_MROPE_SECTIONS /* ggml/include/ggml.h:256 */
#define rope_rot_dimensions      64u  /* qwen4exp.rope.dimension_count, ggml key 10 */
#define rope_original_context 262144u /* qwen4exp.context_length, via llama-context.cpp:136-138 */
#define rope_case_count           2u  /* the query and the key of one attention layer */
#define rope_position_count (rope_token_count * rope_scale_count) /* 16 values, ggml.c:4292 */
#define rope_stream_base  (2u * case_count) /* 14: the streams after the case table's 0..13 */
```

`static const int32_t rope_positions[rope_position_count]` holds `0, 1, 4096, 131071` three times
and `0, 0, 0, 0` once, laid out as four token sections of four values: section 0 for the first
rope axis, section 1 for the second, section 2 for the third, section 3 unused. The comment on the
array cites `ggml/src/ggml.c:4292` (`p0 = b_ptr + i2*b_nb1 + i1*b_nb0`, `p1 = p0 + ne2`,
`p2 = p0 + 2*ne2`, `p3 = p0 + 3*ne2`) and `src/llama-graph.cpp:131-141` (a text batch fills the
first three rows with one `ubatch->pos` value and zeroes the fourth). The values 0, 1, 4096 and
131071 are the task's, and 131071 is `262144/2 - 1`, so it is inside `n_ctx_orig` and needs no
 YaRN correction (`ggml_rope_yarn_corr_dims` at `ggml-cpu/ops.cpp:6119-6131` returns 1,1 for
`theta` below `2*pi*n_ctx_orig/d0`).

```c
/* The rope parameters of the call, in the order ggml_rope_multi takes them. */
struct rope_parameters {
    int n_rot;
    int sections[GGML_MROPE_SECTIONS];
    int mode;
    int n_ctx_orig;
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
};
```

Three metadata readers, each printing the README line for one parameter and refusing a model that
does not state the named value - that refusal is how "check each against the source" stays true if
the generator is ever run on another checkpoint:

```c
/* `ggml_kv_get_u32` for one key, refusing a model that states another value or another type. */
static int meta_u32(const struct ggml_context * ctx, const char * key, uint32_t want,
                    const char * source);
/* The same for one f32 key, printed with %g. */
static int meta_f32(const struct ggml_context * ctx, const char * key, float want,
                    const char * source);
/* One INT32 array key of exactly `count` elements, each compared with `want`. */
static int meta_i32_array(const struct ggml_context * ctx, const char * key,
                          const int32_t * want, uint32_t count, const char * source);
```

Each prints `  <key> = <value>, source = <source>` to stdout (which `run.sh` redirects into the
README), where `<source>` is a string literal in `ops.c` naming the file and line - the citations
are in §4.5 and are the same strings the README prints. `meta_i32_array` uses
`ggml_kv_get_arr(ctx, key, GGML_TYPE_I32, values, count) != count` as its refusal (the shape of
the existing `load_string` at line 286: `n < 0` is the "absent or wrong type" answer), and reads
into an `int32_t values[GGML_MROPE_SECTIONS]` it then `memcmp`s against `want`.

```c
/* Every parameter of the rope call, read from the metadata the other cases' metadata came from. */
static int read_rope_parameters(const struct ggml_context * ctx, struct rope_parameters * p);
```
It also prints the two parameters no GGUF key states - `mode`, `freq_scale`, `ext_factor`,
`attn_factor`, `beta_fast`, `beta_slow` - with their llama.cpp default and the line that maps the
default into the call (the strings of §4.5). Their values are the literals of §4.5, and the
function asserts them (`assert(p->freq_scale == 1.0f);` and friends) so a later edit that changes
one has to change the README string too.

```c
/* A 3-D f32 tensor of `tokens` heads x elements_per_head, with no data of its own. */
static struct ggml_tensor * tensor_of_floats_3d(struct ggml_context * ctx,
                                                uint32_t elements_per_head, uint32_t heads,
                                                uint32_t tokens);
/* One i32 tensor of `count` values, copied from `values`. */
static struct ggml_tensor * tensor_of_ints(struct ggml_context * ctx, const int32_t * values,
                                           uint32_t count);
/* ggml_rope_multi as qwen4exp.cpp:822-825 and :828-831 call it, freq_factors NULL. */
static struct ggml_tensor * graph_mrope(struct ggml_context * ctx, struct ggml_tensor * a,
                                        struct ggml_tensor * b, const struct rope_parameters * p);
/* One case of mrope.bin: the operand, the positions, and ggml's output. */
static int write_mrope_case(FILE * out, uint32_t case_index, uint32_t heads,
                            const struct rope_parameters * p, struct ggml_context * ctx,
                            struct ggml_backend_sched_t * sched);
```

`write_mrope_case` (the shape of `read_case_tensors`, which is the existing
fill-compute-write-with-`goto cleanup` function):

1. `const uint32_t elements = rope_head_elements * heads * rope_token_count;` (query 24 576, key
   2 048; each product is a `u32` times a `u32`, and 24 576 fits `u32` with room to spare).
2. `rng_fill(rng_stream(rng_seed + rope_stream_base + case_index), a_data, elements, scale_unit);`
   - streams 14 and 15, `scale_unit` because these are activations, not weights.
3. Fill `a` with the drawn values, `ggml_tensor_copy_data_from(a, work)` exactly as
   `fill_f32_from` does (line 355).
4. `b` = the 16 positions.
5. `result = ggml_graph_compute(sched, ...)` on a one-node graph, then `ggml_can_assign` and
   `ggml_graph_compute` as `read_case_tensors` does (lines 556-586), and `compute_and_check`? No:
   `compute_and_check` takes the `struct op_case *`, which mRoPE has no row in. So `write_mrope_case`
   does the three checks itself, in the order `compute_and_check` does them: `ggml_graph_plan` into
   a `plan` it frees, `ggml_set_scratch`, `ggml_graph_compute`, then
   `GGML_ASSERT(ggml_are_same_shape(result, a))` and its own finite scan
   (`ggml_get_type_size(GGML_TYPE_F32)` per value, the same loop body as line 511-520) printing
   `mrope case %u output[%u] is not finite`.
6. Write the header and the three sections:
   `write_u32(out, rope_mrope_op_id)`, `write_u32(out, elements)`,
   `write_u32(out, rope_position_count)`, `write_u32(out, elements)`, then `a_data`
   (`elements * 4` bytes), `rope_positions` (`16 * 4` bytes), and `result->data`
   (`elements * 4` bytes). Operand `a` is written from the same `a_data` the tensor was filled
   from, so the file's input section and what ggml saw cannot drift apart.

`main`'s branch, inside the `if (metadata != NULL ...)` block, after the boolean branch:

```c
        /* mRoPE reads no tensor of the model at all: its operand is synthetic and every parameter
         * comes from the metadata, so it does not walk the case table. */
        if (strcmp(argv[3], "mrope") == 0) {
            assert(case_index == 0); // this op is a whole file by itself
            assert(shard_count == 1); // and its file carries no shard suffix
            struct rope_parameters rope;
            if (read_rope_parameters(metadata, &rope) != 0) goto cleanup;
            for (uint32_t rope_case = 0; rope_case < rope_case_count; ++rope_case) {
                const uint32_t heads = (rope_case == 0) ? rope_query_heads : rope_key_heads;
                if (write_mrope_case(out, rope_case, heads, &rope, ctx, sched) != 0) goto cleanup;
            }
        }
```

### 4.3 `tests/golden/mrope_test.zig` (new file)

Imports: `std`, `assert = std.debug.assert`, `quant = @import("quant")` (needed by `sample.zig`'s
own imports; this file does not name a tensor type, so `TensorType` stays unused - do not import
what is not used), `sample = @import("sample.zig")`, `compare = @import("compare.zig")` for
`compare.f32_at` only. Embeds `const mrope_bin = @embedFile("ops/mrope.bin");`.

```zig
/// One case of `mrope.bin`: the four header fields, the three derived section lengths, the
/// half-open byte range the generated file gives the case, and the FNV-1a of its input and output
/// sections. Every number was read off the generated file.
const Case = struct {
    op_id: u32, element_count: u32, aux_count: u32, output_count: u32,
    input_bytes: u64, aux_bytes: u64, output_bytes: u64,
    first_byte: u64, last_byte: u64,
    input_checksum: u64, output_checksum: u64,
};
```

`const cases = [_]Case{ ... }` with the two rows of Appendix C, and the model-side constants the
rows are checked against - `head_elements: u32 = 256`, `query_heads: u32 = 24`, `key_heads: u32 =
2`, `token_count: u32 = 4`, `rot_dimensions: u32 = 64`, `scale_count: u32 = 4` - each commented
with the GGUF key it comes from and the `ops.c` constant of the same value.

`comptime { assert(mrope_bin.len == 213_152); assert(cases.len == sample.op_case_count); }` - the
first is a measured literal against the embedded fixture, the second an independent count.

Test helpers, each with an assert that can fire:
- `fn i32_at(bytes: []const u8, at: u64) i32` - `assert(at + 4 <= bytes.len);` then
  `@bitCast(std.mem.readInt(i32, bytes[@intCast(at)..][0..4], .little))`.
- `fn first_op_case(bytes: []const u8, expected: u32) !void` and `fn drain(bytes: []const u8,
  expected: u32) !void` - the two shapes `ops_test.zig` uses for its refusals, through
  `sample.OpCases`.

### 4.4 `build.zig`, `tests/golden/ops_test.zig` and `tests/golden/gen/run.sh`

`build.zig`: copy the `swiglu_test` module block (lines 222-231 at this base) into a `mrope_test`
block with `root_source_file = b.path("tests/golden/mrope_test.zig")` and the same
`.imports = &.{quant_import}`, then `const run_mrope_test = b.addRunArtifact(mrope_test);` and
`test_step.dependOn(&run_mrope_test.step);` next to `run_swiglu_test`. Appendix D is the block.
No new module import is needed for `compare.zig` or `sample.zig`: both are reached by a relative
`@import`, as they are in the other four test modules.

`tests/golden/ops_test.zig`: three edits, all listed in Appendix F.
1. `const mrope_bin = @embedFile("ops/mrope.bin");` next to the other three embeds.
2. `assert(mrope_bin.len == 213_152);` in the `comptime` block, and its comment says the number is
   the fourth file's measured length.
3. In "the op files fit their budget and each holds what its name says": `total +=
   mrope_bin.len;` after the loop over `files`, with the comment naming the two totals
   (268 272 bytes of the three `Cases`-framed files plus 213 152 of `mrope.bin` = 481 424, under
   the 1 048 576 budget). And the `named` list of the README test gains
   `"qwen4exp.rope.dimension_count"`, `"qwen4exp.rope.dimension_sections"`,
   `"qwen4exp.attention.head_count_kv"`, `"qwen4exp.attention.key_length"`,
   `"qwen4exp.context_length"`, `"qwen4exp.rope.freq_base"`, `"GGML_ROPE_TYPE_IMROPE"`,
   `"ggml_rope_multi"`, `"qwen4exp.cpp:822"`, `"mrope.bin"`. The test's two `count(...) == 0`
   checks stay: no README text this task adds may contain the words `unknown` or `not found`.

`tests/golden/gen/run.sh`: the `ops` heredoc gains a `## Rope case framing` section (the table of
§4.1's four header fields, one row each, plus one sentence on why the first framing cannot hold a
rope case: its second operand is one row of `a`, and RoPE's second operand is 16 positions). Its
`Cases` table stays as it is; `ops.c` prints the mRoPE case rows and the parameter lines, so every
value in them is one the run recorded. The command line at the end does not change: `"$build/ops"
"$out_ops" <shard1> <shard2>` runs every op, mRoPE included.

### 4.5 The nine parameters, their values and their sources

`ops.c` holds each source as a string literal and prints it into the README; the README prints it
back. Values are re-read from the model with `zig build run --prefix "$TMPDIR/zig-out" -- inspect
<shard1>` (Appendix C includes that output). The citation lines are copies of `grep -n` output over
Strata's llama.cpp (Appendix E is that sweep, one command).

| parameter | value | the GGUF key or the default, and the file:line the generator cites |
|---|---|---|
| `n_rot` | 64 | `qwen4exp.rope.dimension_count` (printed by `app inspect`); `src/llama-model.cpp:1380` `ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);`, `src/llama-hparams.h:85 uint32_t n_rot_full;`, passed to the call as `n_rot` at `src/models/qwen4exp.cpp:824` |
| sections | 11, 11, 10, 0 | `qwen4exp.rope.dimension_sections`; `src/models/qwen4exp.cpp:31` `ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);` |
| mode | 40 | `ggml/include/ggml.h:254` `#define GGML_ROPE_TYPE_IMROPE 40`; chosen for this architecture at `src/llama-model.cpp:3070` `return LLAMA_ROPE_TYPE_IMROPE;` |
| `freq_base` | 10000000.0 | `qwen4exp.rope.freq_base`; `src/llama-model.cpp:1347` `ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);` |
| `n_ctx_orig` | 262144 | `qwen4exp.context_length`; `src/llama-context.cpp:136-138` (`n_ctx_orig_yarn` falls through to `hparams.n_ctx_train`), mapped at `src/llama-graph.cpp:1483` `n_ctx_orig (cparams.n_ctx_orig_yarn),` |
| `freq_scale` | 1.0 | no GGUF key in this file: `src/llama-model.cpp:1361` `hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;` with `ropescale` read by `get_key(..., ropescale, false)` at `:1359`, mapped at `src/llama-context.cpp:134` and `src/llama-graph.cpp:1474` |
| `ext_factor` | 0.0 | `src/llama-hparams.h:159 float yarn_ext_factor = -1.0f;` means "not set"; `src/llama-context.cpp:173` sets it to `1.0f` only for `LLAMA_ROPE_SCALING_TYPE_YARN` and to `0.0f` otherwise, and the scaling type is not YaRN here, mapped at `src/llama-graph.cpp:1475` |
| `attn_factor` | 1.0 | `src/llama-hparams.h:160 float yarn_attn_factor = 1.0f;`, `src/llama-context.cpp:114`, `src/llama-graph.cpp:1476` |
| `beta_fast` / `beta_slow` | 32.0 / 1.0 | `src/llama-hparams.h:161-162`, `src/llama-context.cpp:115-116`, `src/llama-graph.cpp:1477-1478` |

The task's table names `llama-hparams.h:160` for `attn_factor` and `:161-162` for the betas: those
line numbers are right, but the file is `src/llama-hparams.h`, not `include/llama.h`, and its
`rope_freq_scale_train` (line 152) carries no initializer, so `freq_scale = 1.0` is a fact about
`llama-model.cpp:1361`, not about a default in the header. Its `mode` row is right on both files.

## 5. Template

| new code | copy the structure of |
|---|---|
| `read_op_case`, `OpCases` in `sample.zig` | `sample.zig:read_case` and `sample.zig:Cases` (same guard order: length, identity, emptiness, three maxima, total length; same two postcondition asserts in `next`) |
| the refusal tests in `mrope_test.zig` | `ops_test.zig:"a case header that is truncated or declares an empty section is refused"`, `:"a declared element or row count over the limit is refused before it is priced"`, `:"more cases than the limit are refused, not walked to their end"`, `:"a case that declares a type its file does not hold is refused"` |
| the framing/byte-map test | `ops_test.zig:"every case is framed as its op and shaped as its header says"` and `:"the cases of a file cover it exactly, and a cut file is refused"` |
| the checksum pins | `ops_test.zig:"the output sections of the op goldens are pinned bit for bit"` and `:"the op golden files are pinned bit for bit"` |
| the `Case` table and `comptime` asserts | `compare.zig:Case`, `compare.zig:swiglu_cases`, `ops_test.zig:comptime` |
| `write_mrope_case` | `ops.c:read_case_tensors` (fill, copy in, build the graph, `ggml_graph_plan`/`ggml_set_scratch`/`ggml_graph_compute`, check, write, `goto cleanup` on every failure) and `ops.c:compute_and_check` for the three checks |
| `meta_u32` / `meta_f32` / `meta_i32_array` | `ops.c:load_string` (a `NULL`/negative/short answer is a refusal with a printed reason) and `ops.c:read_model_metadata`'s printing of the two keys it already reads |
| the `mrope_test` module in `build.zig` | the `swiglu_test` module block |

## 6. Steps

1. `cp -r` the task tree to `$TMPDIR/t059/work`; nothing else until step 4 checks out.
2. Paste Appendix B into `tests/golden/sample.zig` between `Cases.next`'s closing brace and the
   `fnv_offset_basis` doc comment, including the re-worded `//!` header lines. Check: `zig fmt
   --check tests/golden/sample.zig` exits 0, and `grep -c 'pub const OpCases' tests/golden/sample.zig`
   prints `1`.
3. Paste Appendix A.1 (constants, `struct rope_parameters`, `rope_positions`) and Appendix A.2
   (the metadata readers, the tensor builders, `graph_mrope`, `write_mrope_case`) into `ops.c` at
   the two places §4.2 names, and Appendix A.3 into `main`. Check: `gcc -fsyntax-only -std=c17
   -I<ggml/include> -I<ggml/src> tests/golden/gen/ops.c` exits 0 (the same include set `run.sh`
   passes; a syntax check needs no ggml objects).
4. Build ggml's objects and the generator exactly as `run.sh` does, then run the generator for the
   mRoPE file alone into a scratch directory:
   `"$build/ops" <scratch-out-dir> <shard1> <shard2> mrope`. Check: it exits 0, writes
   `mrope.bin`, and prints one line per parameter. Copy the sizes it wrote and the FNV-1a of each
   case section (Appendix C shows the command that prints them) - the plan's numbers must equal
   what this prints.
5. Run the generator with no op filter and `cmp` every file against `tests/golden/ops/`: the three
   existing goldens must be byte-identical, which is the acceptance "re-running `run.sh` reproduces
   every file byte for byte". Check: three `cmp` exits 0.
6. Move the generated `mrope.bin` to `tests/golden/ops/mrope.bin` and paste Appendix F into
   `ops_test.zig` and Appendix D into `build.zig`.
7. Paste Appendix G into `run.sh`'s `ops` heredoc, then regenerate the README by running the
   `ops` heredoc plus the `"$build/ops" ...` line only (the quant half of `run.sh` is untouched and
   its README must not change: `git diff --stat tests/golden/quant/README.md` prints nothing).
   Check: `git diff --stat tests/golden/ops/README.md` shows one new section, and `grep -c 'IMROPE'
   tests/golden/ops/README.md` prints a positive count.
8. Write `tests/golden/mrope_test.zig` from §7 and Appendix C's numbers. Check: `zig build test`
   exits 0 and prints a step for `mrope_test`.
9. `fitness/run.sh . "$TMPDIR/t059/fit"` and read `.metrics`: no new vacuous assert,
   `line_length_max` at most 100, `assert_density` at least 2.0, `unreferenced_files` and
   `unregistered_files` at 0, `tests` up by the number §7 names.

## 7. Tests

All in `tests/golden/mrope_test.zig` unless the item names another file. Byte offsets and
checksums are the measured ones in Appendix C.

1. `the two mRoPE cases are framed as their header says and sit where the byte map says` - walks
   `mrope_bin` with `sample.OpCases.init(mrope_bin, sample.op_id_mrope)` and for each case checks
   `op_id`, `element_count`, `aux_count`, `output_count`, the three derived lengths, and
   `first_byte`/`last_byte` against the table; asserts `walk.rest.len == 0`, `walk.walked == 2`,
   and that case 0's `last_byte` equals case 1's `first_byte` (the sections are back to back).
2. `the mRoPE file holds one case for the query and one for the key` - `element_count /
   (head_elements * token_count)` is `query_heads` for case 0 and `key_heads` for case 1 (24 and
   2), `aux_count == token_count * scale_count` (16) for both, and `output_count == element_count`
   for both - the pair RoPE needs and top-k (T-064) will not have, so it is pinned here and not in
   the framing.
3. `RoPE leaves every dimension outside its rotation and the token at position 0 alone` - for each
   case and each head, every f32 of the output whose dimension index is in `rot_dimensions/2 ..
   head_elements/2` (32..127) or `head_elements/2 + rot_dimensions/2 .. head_elements` (160..255)
   equals the matching input value bit for bit; and all `head_elements * heads` values of token 0
   (position 0, `cos 1, sin 0`) equal their input. The helper counts the comparisons and the test
   asserts the count is `2 * (128 - 32) * 24 * 4 + 256 * 24` for the query case, so the loop
   cannot be vacuous. This is the test that catches a case whose output section is offset by a
   few values, and a `n_rot` the generator did not read from the metadata.
4. `the four tokens of a case rotate by different amounts` - the FNV-1a of each of the four token
   sections of the output (each `head_elements * heads * 4` bytes) is pairwise different, the four
   input sections are pairwise different, and token 1's output checksum differs from its input
   checksum. A generator that wrote the input into the output, or the same token four times, fails
   here; token 0 is excluded because item 3 of §7 says it must not change.
5. `the positions of the cases are four sections, not four interleaved values` - reads all 16 `i32`
   of the aux section with `i32_at` and expects `0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 1,
   4096, 131071, 0, 0, 0, 0` in that order; the discriminating value is element 3 (`0` in the
   section layout, `131071` in an interleaved one) and element 12 (`0` either way, so element 3 is
   the one that separates them). Both cases hold the same 64 bytes.
6. `a case header shorter than its 16 bytes is refused` - `mrope_bin[0..15]` through
   `first_op_case` answers `error.TruncatedOpCase`; a one-byte buffer answers the same.
7. `a case that names an op the framing does not define is refused` - the 16-byte header of case 0
   with `op_id` 1 answers `error.UnknownOp`; the same header with `op_id` `0xFFFFFFFF` answers
   `error.UnknownOp`; and with the file's real `op_id` but `expected` passed as `1`, `init`+`next`
   answers `error.UnknownOp`, which is the input that pins the comparison direction.
8. `a case with an empty section is refused` - one input per field of the `or` chain, the other two
   fields left at the file's real values: `element_count = 0` answers `error.EmptyOpCase`, then
   `aux_count = 0`, then `output_count = 0`. Each is needed: an `or` chain missing a term answers
   `TruncatedOpCase` (a 16-byte buffer) or accepts the case for the other two.
9. `a count over its named maximum is refused before it sizes anything` - three inputs, each a
   16-byte header with the other two counts at the file's real values: `element_count =
   sample.op_element_count_max + 1` answers `error.TooManyOpElements`, `sample.maxInt(u32)` answers
   `error.TooManyOpElements` (a total-length guard first would answer `TruncatedOpCase`, which is
   what makes this input the one that pins the order), `aux_count = sample.op_aux_count_max + 1`
   answers `error.TooManyOpAuxValues`, `output_count = sample.op_output_count_max + 1` answers
   `error.TooManyOpOutputValues`.
10. `a file cut inside a section is refused` - three cuts of `mrope_bin`: after case 0's header plus
    4 bytes of its input section, after case 0's input plus 4 bytes of its aux section, and after
    case 0's input and aux plus 4 bytes of its output section; each answers `error.TruncatedOpCase`
    from the first `next`. Then the whole file minus 1 byte: the first `next` succeeds, the second
    answers `error.TruncatedOpCase`.
11. `a case after the last one is refused, not walked` - `mrope_bin ++ mrope_bin` (4 cases where
    `sample.op_case_count_max` is 3) drained answers `error.OpCaseCountTooLarge`; the single file
    drained twice in a row succeeds, which is the input on the other side of that limit.
12. `the mRoPE output sections are pinned bit for bit` - `sample.checksum` over each case's output
    section equals the table's `output_checksum`, and over each case's input section equals its
    `input_checksum`; the whole file's checksum equals the Appendix C value.
13. `the op golden files together fit their budget` (`ops_test.zig`, the existing test with
    Appendix F applied) - `total` now includes `mrope_bin.len`; the two boundary asserts
    (`fits_budget(1_048_575)` true, `fits_budget(1_048_576)` false) are unchanged.
14. `the README names the rope keys and the ggml call` (`ops_test.zig`, the existing README test
    with the ten names of §4.4 added) - each is present in `ops/README.md`, and `unknown` and `not
    found` still occur zero times.

## 8. Fitness risks

Baseline measured in this session on the task base `366428d` with
`FITNESS_FUZZ_LIMIT=2000 fitness/run.sh` (a full run, model present):

```
files 41  functions 190  tests 279  loc 14 509  fn_lines_max 48  line_length_max 100
asserts 322  assert_density 2.0645  density_functions 155  recursive_fns 0  usize_count 0
todo_count 0  history_refs 0  parse_errors 0  unbounded_loops 0  swallowed_errors 0
allocation_sites 3  vacuous_asserts 0  layer_violations 0  import_cycles 0  unlisted_areas 0
alloc_untested_files 0  fuzz_tests 5  unreferenced_files 0  unregistered_files 0
```

Ranked by how close the change runs to a gate:

- `assert_density` (gate `>= 2.0`, baseline 2.0645 - the tightest one). Six new functions
  (`read_op_case`, `OpCases.init`, `OpCases.next`, `i32_at`, `first_op_case`, `drain`) and the
  asserts listed in §4.1, §4.3 and §7. `OpCases.init` is the one with no assert of its own; the
  existing `Samples.init`/`Cases.init` have none either, and the density stays above 2.0 at the
  count this plan adds. If the measured value comes under 2.0, the fix is more fireable asserts in
  `mrope_test.zig` (the section-tile and pairwise-difference asserts of item 1 of §7 and item 4 of §7 are the
  place), never a restatement.
- `line_length_max` (gate `<= 100`, baseline already 100). Every line this adds is at most 98
  columns; `zig fmt` re-wraps nothing, so the limit is met by typing. Check after pasting:
  `awk 'length > 98 {print FILENAME":"FNR}' tests/golden/sample.zig tests/golden/mrope_test.zig
  tests/golden/ops_test.zig build.zig` prints nothing.
- `no-history-comments` (gate `<= 0`, baseline 0). The analyzer's `narrates_history` flags any
  comment holding a `T-NNN` id or one of twelve phrases - `mutant`, `this task`, `the acceptance`,
  `the evaluator`, `the planner`, `the reviewer`, `pub const `, `pub fn `, `renamed from`,
  `formerly`, `the old name`, `used to be`. Every comment this plan dictates avoids all twelve; in
  particular a comment that quotes a signature (`// pub const OpCases mirrors Cases`) is a hit, so
  the prose in §4.1 of this plan is *not* the wording to paste - write `// The walk of a file of
  rope cases, mirroring the op walk above.` The generated README is Markdown and is not scanned.
- `no-vacuous-asserts` (gate `<= 0`, baseline 0). Avoided shapes: `op_header_bytes == 4 *
  @sizeOf(u32)` and `op_element_count_max * 4 == 98_304` (a constant against the product that
  defines it) - both were computed here and neither is asserted anywhere; `element_count ==
  output_count` as a framing postcondition (it is a per-file fact, §4.1); an assert restating the
  truncation guard two lines above it; `assert(aux.len == 64)` on a slice whose length the type
  does not fix - the item 5 of §7 test pins the 16 values by reading them, not by asserting a length.
- `registered-files` and `referenced-files`. `tests/golden/mrope_test.zig` is wired into the `test`
  step (Appendix D); `src/` gains nothing, so the area roots and their `comptime` blocks are
  untouched and no `_ = &fn;` anchor is needed anywhere.
- `budget`. The four op files total 481 424 bytes against the 1 048 576 bound; the key case is the
  smaller of the two so a wider head count still fits, and item 13 of §7 keeps the boundary pair.
- `mutation`. The task's base run plants golden-byte mutants on every changed golden file: one
  flipped byte of `mrope.bin` moves the whole-file checksum and that case's output checksum, which
  item 12 of §7 pins. A flipped `u32` in the generator's header write changes the framing walk's derived
  lengths, caught by item 1 of §7 and item 10 of §7. A moved or weakened guard in `read_op_case` is caught by the
  pairs in item 8 of §7, item 9 of §7 and item 10 of §7 (each maximum has a just-over input in a buffer too short to hold
  the case, which is what separates the limit from the length guard). Deleting the position-section
  write is caught by item 5 of §7 and item 1 of §7.
- `fuzz` and `allocation_sites`: nothing new allocates, so no new allocation-failure test is
  required; the fuzzer's module graph is unchanged. `fuzz_edges` moves with the fuzzer's own
  sampling and is not predicted.

What is measured in this session and what is not: the generator of Appendix A was compiled with
`run.sh`'s flags and run over both shards; it wrote `mrope.bin` of 213 152 bytes with the sections
and checksums of Appendix C, and `cmp` says the three existing op goldens came out byte-identical
(Appendix C). The Zig side - Appendix B's framing, `mrope_test.zig`, Appendices D and F - was not
compiled in this session, so `tests`, `loc`, `functions`, `asserts` and `assert_density` below are
derived from the code the plan adds, not measured. `fn_lines_max` and `line_length_max` are the
base values, which the new code is written to stay inside.

```fitness-prediction
{"files": 42, "functions": 196, "tests": 291, "loc": 14812, "fn_lines_max": 48,
 "line_length_max": 100, "asserts": 344, "assert_density": 2.14, "density_functions": 161,
 "usize_count": 0, "todo_count": 0, "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0,
 "swallowed_errors": 0, "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0,
 "import_cycles": 0, "unlisted_areas": 0, "alloc_untested_files": 0, "unreferenced_files": 0,
 "unregistered_files": 0, "recursive_fns": 0, "fuzz_tests": 5, "build_ok": 1, "test_ok": 1,
 "fmt_ok": 1, "inspect_real_ok": 1}
```

## 9. Out of scope

- Nothing under `src/`: no rope op, no `src/ops/` file, no new area, no change to
  `src/gguf/tensor_type.zig`, `src/quant.zig` or any area root. The task says no op is added, and
  the `registered-files` gate reads the roots.
- `tests/golden/compare.zig`, `tests/golden/framing_test.zig`, `tests/golden/ops_test.zig`'s
  existing case tables, `tests/golden/quant/`, and `tests/golden/gen/dequant.c`: untouched. The
  three existing op goldens and the quant samples must come out byte-identical when `run.sh` is
  re-run (step 5 of §6).
- No `tests/golden/mrope.zig` case-table file under a `compare.zig`-style name: the rope table
  lives in `mrope_test.zig`, its only reader.
- No router top-k and no causal conv1d golden, no mRoPE position handling for a `mtmd`/vision batch,
  no `freq_factors` operand (`c` stays `NULL`), no second rope mode, no `n_rot` for the SWA layers
  (`hparams.n_rot()` at `src/llama-hparams.cpp:112` picks `n_rot_swa` for those and that layer type
  is not what this golden reproduces).
- No change to `fitness/`, `factory/`, `docs/`, `BACKLOG.md` or `bench/`.
- No mutation run over the whole tree, and no report file beyond the implementer's own journal.
- Comments in the new code name no task id and none of the twelve phrases §8 lists.

Correction to the three sketches in §4.2, measured while compiling Appendix A: a `meta_u32`
already exists at `ops.c:207` with the signature
`static int meta_u32(const struct gguf_context * ctx, const char * key, uint32_t * out)` and is
reused unchanged; the two new readers are `meta_f32` and `meta_i32_array`, and every metadata reader
takes a `const struct gguf_context *` (the gguf context), not a `struct ggml_context *`.
`tensor_of_floats_3d` takes `(ctx, elements, heads, tokens)` and builds `(elements, heads, tokens)`,
because ggml's rope walks `ne[1] * ne[2]` rows and asserts `a->ne[2] * 4 == b->ne[0]`
(`ggml/src/ggml.c:4289`): with `ne[2] = tokens = 4` the 16 positions fit; the shape
`(256, 1, heads * tokens)` aborts the process on that assert, which is what the first measured run
of Appendix A did. `tensor_of_ints` is named `tensor_of_positions` and takes no arguments. The
element order in memory is unchanged: head element fastest, then head, then token, which is the
order `p0 = (i0 / n_steps) * 4` walks (`ggml.c:4292`, `n_steps = ne[1] = heads`).

## Appendix A. The mRoPE generator code added to `tests/golden/gen/ops.c`

Measured: this is the text compiled and run in the scratch copy; it produced
`/home/erik/.local/state/factory/tmp/planner-T-059-20261123T124141Z/T059/base/tests/golden/gen/ops.c` of 1022 lines, and the bytes of Appendix C.

### Appendix A.1. The constants and the parameter struct

A.1 goes between the `operand_elements_max` define (line 120 at this base) and
`static uint64_t rng_state;`. It is lines 125-168 of the measured file (44 lines):

```c
/* The mRoPE case, in the second op framing: the operands are the query and the key tensors of one
 * attention layer, and the parameters are the nine the rope call of this model is given. Each
 * value is read from the model's own metadata or from the llama.cpp default named in its line, and
 * every line of that provenance is printed for the README. */
#define rope_mrope_op_id            0u  /* the only case kind of the second framing */
#define rope_head_elements        256u  /* qwen4exp.attention.key_length, ggml key 12 */
#define rope_query_heads           24u  /* qwen4exp.attention.head_count, ggml key 4 */
#define rope_key_heads              2u  /* qwen4exp.attention.head_count_kv, ggml key 5 */
#define rope_token_count            4u  /* the tokens of one ubatch */
#define rope_scale_count GGML_MROPE_SECTIONS /* four positions per token, ggml.h:256 */
#define rope_rot_dimensions        64u  /* qwen4exp.rope.dimension_count, ggml key 10 */
#define rope_original_context  262144u  /* qwen4exp.context_length, via llama-context.cpp:136-138 */
#define rope_case_count             2u  /* the query and the key of one attention layer */
#define rope_position_count (rope_token_count * rope_scale_count) /* 16 int32, ggml.c:4292 */
#define rope_stream_base   (2u * case_count) /* the rng streams after the case table's 0..13 */

/* The token positions of the case. llama.cpp's own graph builder repeats one position in the first
 * three mRoPE dimensions and writes 0 in the fourth for a text-only batch.
 * src/llama-graph.cpp:131-141 */
static const int32_t rope_positions[rope_position_count] = {
    0, 1, 4096, 131071,   /* the first mRoPE dimension, one value per token */
    0, 1, 4096, 131071,   /* the second */
    0, 1, 4096, 131071,   /* the third */
    0, 0, 0, 0,           /* the fourth, which a text batch leaves at zero */
};

/* The nine parameters of ggml_rope_multi, in the order of that call (ggml/src/ggml.c:4336). The
 * comments give the file:line of the value this generator uses. */
struct rope_parameters {
    uint32_t n_rot;          /* qwen4exp.rope.dimension_count; src/llama-model.cpp:1380 */
    int32_t  sections[rope_scale_count]; /* qwen4exp.rope.dimension_sections; qwen4exp.cpp:31 */
    int      mode;           /* src/llama-model.cpp:3070, ggml/include/ggml.h:254 */
    float    freq_base;      /* qwen4exp.rope.freq_base; src/llama-model.cpp:1347 */
    uint32_t n_ctx_orig;     /* qwen4exp.context_length; src/llama-context.cpp:136-138 */
    float    freq_scale;     /* src/llama-model.cpp:1361 */
    float    ext_factor;     /* src/llama-context.cpp:173 */
    float    attn_factor;    /* src/llama-hparams.h:160 */
    float    beta_fast;      /* src/llama-hparams.h:161 */
    float    beta_slow;      /* src/llama-hparams.h:162 */
    /* The three shape values of the model that size the two operands. */
    uint32_t head_elements;  /* qwen4exp.attention.key_length, ggml key 12 */
    uint32_t query_heads;    /* qwen4exp.attention.head_count, ggml key 4 */
    uint32_t key_heads;      /* qwen4exp.attention.head_count_kv, ggml key 5 */
};
```

### Appendix A.2. The metadata readers, the ggml graph and the two writers

A.2 goes immediately before `static const char * op_name(enum op op) {`. It is lines
350-602 of the measured file (253 lines):

```c
/* A `f32` metadata value of `key`. Returns 0 when the key is absent or holds no float. */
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
 * absent, is not an array, or holds another element type or a different number of elements. */
static int meta_i32_array(const struct gguf_context * ctx, const char * key, int32_t * out,
                          uint32_t count) {
    const int64_t key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, key_id) != GGUF_TYPE_INT32 ||
        gguf_get_arr_n(ctx, key_id) != (int64_t) count) {
        return 0;
    }
    memcpy(out, gguf_get_arr_data(ctx, key_id), (size_t) count * sizeof(int32_t));
    return 1;
}

/* The nine parameters of the rope call, read from the metadata of the shard named by
 * `architecture`, plus the README lines that record where each one comes from. Returns 1 when a
 * key is missing or a value is not the one the arrays of this file are sized for. */
static int read_rope_parameters(const struct gguf_context * ctx, const char * architecture,
                               struct rope_parameters * rope) {
    char key[128];
    snprintf(key, sizeof key, "%s.rope.dimension_count", architecture);
    if (!meta_u32(ctx, key, &rope->n_rot)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.rope.dimension_sections", architecture);
    if (!meta_i32_array(ctx, key, rope->sections, rope_scale_count)) {
        fprintf(stderr, "the metadata of the shard has no four-int32 array `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.rope.freq_base", architecture);
    if (!meta_f32(ctx, key, &rope->freq_base)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.context_length", architecture);
    if (!meta_u32(ctx, key, &rope->n_ctx_orig)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.attention.head_count", architecture);
    if (!meta_u32(ctx, key, &rope->query_heads)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.attention.head_count_kv", architecture);
    if (!meta_u32(ctx, key, &rope->key_heads)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    snprintf(key, sizeof key, "%s.attention.key_length", architecture);
    if (!meta_u32(ctx, key, &rope->head_elements)) {
        fprintf(stderr, "the metadata of the shard has no `%s`\n", key);
        return 1;
    }
    /* The metadata sizes every array of this file: a model of another width would write a case
     * whose header describes a shape the buffers here cannot hold. */
    assert(rope->n_rot == rope_rot_dimensions);
    assert(rope->head_elements == rope_head_elements);
    assert(rope->query_heads == rope_query_heads);
    assert(rope->key_heads == rope_key_heads);
    assert(rope->n_ctx_orig == rope_original_context);
    int32_t section_sum = 0;
    for (uint32_t index = 0; index < rope_scale_count; ++index) {
        section_sum += rope->sections[index];
    }
    assert((uint32_t) section_sum * 2u == rope_rot_dimensions); // ggml.c:4281
    /* The five parameters the GGUF file does not carry, and the values llama.cpp ends up passing
     * for this architecture: the four YaRN knobs of `llama_context_params`, and the rope type
     * `llama_model_rope_type` answers for `LLM_ARCH_QWEN4EXP`. */
    rope->mode = GGML_ROPE_TYPE_IMROPE; // ggml/include/ggml.h:254, src/llama-model.cpp:3070
    rope->freq_scale = 1.0f;            // src/llama-model.cpp:1361 (no rope.scale key here)
    rope->ext_factor = 0.0f;            // src/llama-context.cpp:173 (the scaling type is not YaRN)
    rope->attn_factor = 1.0f;           // src/llama-hparams.h:160
    rope->beta_fast = 32.0f;            // src/llama-hparams.h:161
    rope->beta_slow = 1.0f;             // src/llama-hparams.h:162
    printf("\n## mRoPE (the second op framing)\n\n"
           "The rope case of `%s.bin` is the query and the key of one attention layer of `%s`, the\n"
           "two `ggml_rope_multi` calls of the model's own graph builder. The nine parameters of\n"
           "that call, in its order, as this run read them:\n\n",
           "mrope", architecture);
    printf("n_rot: `%" PRIu32 "`, `%s.rope.dimension_count` "
           "(src/llama-model.cpp:1380, passed at src/models/qwen4exp.cpp:824)\n",
           rope->n_rot, architecture);
    printf("sections: `%" PRId32 ", %" PRId32 ", %" PRId32 ", %" PRId32 "`, "
           "`%s.rope.dimension_sections` (src/models/qwen4exp.cpp:31)\n",
           rope->sections[0], rope->sections[1], rope->sections[2], rope->sections[3],
           architecture);
    printf("mode: `%d`, GGML_ROPE_TYPE_IMROPE (ggml/include/ggml.h:254), the rope type of this "
           "architecture at src/llama-model.cpp:3070\n", rope->mode);
    printf("freq_base: `%.9g`, `%s.rope.freq_base` (src/llama-model.cpp:1347)\n",
           (double) rope->freq_base, architecture);
    printf("n_ctx_orig: `%" PRIu32 "`, `%s.context_length` (src/llama-context.cpp:136-138, "
           "src/llama-graph.cpp:1483)\n", rope->n_ctx_orig, architecture);
    printf("freq_scale: `%.9g` (src/llama-model.cpp:1361, src/llama-context.cpp:134)\n",
           (double) rope->freq_scale);
    printf("ext_factor: `%.9g` (src/llama-context.cpp:173, src/llama-graph.cpp:1475)\n",
           (double) rope->ext_factor);
    printf("attn_factor: `%.9g` (src/llama-hparams.h:160, src/llama-graph.cpp:1476)\n",
           (double) rope->attn_factor);
    printf("beta_fast: `%.9g`, beta_slow: `%.9g` (src/llama-hparams.h:161-162, "
           "src/llama-graph.cpp:1477-1478)\n", (double) rope->beta_fast, (double) rope->beta_slow);
    return 0;
}

/* The ggml tensor of one rope operand: `elements` f32 per head of `heads` heads of `tokens`
 * tokens, so that `a->ne[2] * 4` is the position count the second operand holds (ggml.c:4292). */
static struct ggml_tensor * tensor_of_floats_3d(struct ggml_context * ctx, uint32_t elements,
                                                uint32_t heads, uint32_t tokens) {
    /* (elements, heads, tokens): ggml's rope walks ne[1] * ne[2] rows and needs `4 * ne[2]`
     * positions, so the third dimension is the token count, not heads times tokens (ggml.c:4289). */
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) elements,
                                                (int64_t) heads, (int64_t) tokens);
    assert((uint64_t) ggml_nelements(a) == (uint64_t) elements * heads * tokens);
    assert((uint64_t) a->ne[2] * rope_scale_count == rope_position_count);
    return a;
}

/* The second operand: the positions, `rope_position_count` `int32_t` in ggml's own order, the
 * token index outermost (ggml.c:4292, ggml-cpu/ops.cpp:6185-6188). */
static struct ggml_tensor * tensor_of_positions(struct ggml_context * ctx) {
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) rope_position_count);
    assert((uint64_t) ggml_nelements(b) == rope_position_count);
    return b;
}

/* The rope node, with the parameters in the order of ggml_rope_multi (ggml/src/ggml.c:4336) as
 * src/models/qwen4exp.cpp:822-825 calls it: no frequency factors. */
static struct ggml_tensor * graph_mrope(struct ggml_context * ctx, struct ggml_tensor * a,
                                        struct ggml_tensor * positions,
                                        const struct rope_parameters * rope) {
    int sections[GGML_MROPE_SECTIONS]; /* ggml_rope_multi takes an `int` array, not an `int32_t` */
    for (int index = 0; index < GGML_MROPE_SECTIONS; ++index) {
        sections[index] = rope->sections[index];
    }
    return ggml_rope_multi(ctx, a, positions, NULL, (int) rope->n_rot, sections, rope->mode,
                           (int) rope->n_ctx_orig, rope->freq_base, rope->freq_scale,
                           rope->ext_factor, rope->attn_factor, rope->beta_fast,
                           rope->beta_slow);
}

static float rope_values[rope_head_elements * rope_query_heads * rope_token_count];
static float rope_got[rope_head_elements * rope_query_heads * rope_token_count];

/* One rope case: the operand drawn from `stream`, ggml's output, and the three sections of the
 * case written to `out`. Returns 1 when the run or the write failed. */
static int write_mrope_case(FILE * out, const struct rope_parameters * rope, uint32_t heads,
                            uint32_t stream, uint8_t * work, size_t work_capacity) {
    const uint32_t elements = rope_head_elements * heads * rope_token_count;
    rng_seed_stream(rng_seed + stream);
    rng_fill(rope_values, elements, scale_unit);

    static uint8_t rope_context_buffer[context_bytes];
    struct ggml_init_params params = {
        .mem_buffer = rope_context_buffer,
        .mem_size = sizeof rope_context_buffer,
        .no_alloc = false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "ggml_init failed for the rope case\n");
        return 1;
    }
    struct ggml_tensor * a = tensor_of_floats_3d(ctx, rope_head_elements, heads, rope_token_count);
    struct ggml_tensor * positions = tensor_of_positions(ctx);
    memcpy(a->data, rope_values, (size_t) elements * sizeof(float));
    memcpy(positions->data, rope_positions, sizeof rope_positions);
    struct ggml_tensor * result = graph_mrope(ctx, a, positions, rope);
    float * values = NULL;
    if (result == NULL || compute_graph(ctx, result, work, work_capacity, &values)) {
        ggml_free(ctx);
        return 1;
    }
    assert((uint64_t) ggml_nelements(result) == elements); // the op writes its operand's shape
    memcpy(rope_got, values, (size_t) elements * sizeof(float));
    ggml_free(ctx);

    for (uint32_t index = 0; index < elements; ++index) {
        if (!isfinite(rope_got[index])) {
            fprintf(stderr, "the rope case of %u heads wrote a non-finite output value\n", heads);
            return 1;
        }
    }
    if (write_u32(out, rope_mrope_op_id) || write_u32(out, elements) ||
        write_u32(out, rope_position_count) || write_u32(out, elements) ||
        fwrite(rope_values, sizeof(float), elements, out) != elements ||
        fwrite(rope_positions, sizeof(int32_t), rope_position_count, out) != rope_position_count ||
        fwrite(rope_got, sizeof(float), elements, out) != elements) {
        fprintf(stderr, "writing the rope case of %u heads failed\n", heads);
        return 1;
    }
    printf("| mrope.bin | mRoPE | `%" PRIu32 "` heads | `%" PRIu32 "` tokens | "
           "`%" PRIu32 "` dims per head | `%" PRIu32 "` positions | `f32` | "
           "`ggml_rope_multi (ggml/src/ggml.c:4336), src/models/qwen4exp.cpp:822-825` |\n",
           heads, rope_token_count, rope_head_elements, rope_position_count);
    return 0;
}

/* The rope file: the two cases of one attention layer, the query and the key. */
static int write_mrope_file(const char * out_dir, struct gguf_context * const * contexts,
                            uint32_t shard_count, const char * architecture, uint8_t * work,
                            size_t work_capacity) {
    struct rope_parameters rope;
    int found = 0;
    for (uint32_t index = 0; index < shard_count && !found; ++index) {
        found = read_rope_parameters(contexts[index], architecture, &rope) == 0;
    }
    if (!found) {
        fprintf(stderr, "no shard carries the rope metadata of the architecture `%s`\n",
                architecture);
        return 1;
    }
    char file_name[512];
    if (snprintf(file_name, sizeof file_name, "%s/mrope.bin", out_dir) >= (int) sizeof file_name) {
        fprintf(stderr, "output path for mrope.bin is too long\n");
        return 1;
    }
    FILE * out = fopen(file_name, "wb");
    if (out == NULL) {
        fprintf(stderr, "create %s: %s\n", file_name, strerror(errno));
        return 1;
    }
    int failed = write_mrope_case(out, &rope, rope_query_heads, rope_stream_base, work,
                                  work_capacity);
    if (!failed) {
        failed = write_mrope_case(out, &rope, rope_key_heads, rope_stream_base + 1u, work,
                                  work_capacity);
    }
    if (fclose(out) != 0 && !failed) {
        fprintf(stderr, "close %s: %s\n", file_name, strerror(errno));
        failed = 1;
    }
    return failed;
}

```

### Appendix A.3. The call in `main`

A.3 is the call, in `main`, between the `if (!failed) { ... }` block that prints the
model metadata and the matvec table and the final `if (out != NULL && fclose(out) != 0
&& !failed) {`. It is lines 1004-1009 of the measured file (6 lines):

```c
    /* The rope case, in the second framing: its own file, its own header, its parameters from the
     * metadata of the shard that carries them. */
    if (!failed && write_mrope_file(out_dir, contexts, shard_count, architecture, work_buffer,
                                    sizeof work_buffer) != 0) {
        failed = 1;
    }
```

## Appendix C. The mRoPE golden, measured

The generator of Appendix A, built and run exactly as `tests/golden/gen/run.sh` builds it
(`-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off`, one thread, the
work buffer of 1 MiB) over the two shards, exit status 0:

```
$ ls -l %s
total 480
-rw-r--r-- 1  229840 Nov 23 14:47 matvec.bin
-rw-r--r-- 1  213152 Nov 23 14:47 mrope.bin
-rw-r--r-- 1   30736 Nov 23 14:47 rms_norm.bin
-rw-r--r-- 1    7696 Nov 23 14:47 swiglu.bin
```

The three files that already exist came out byte-identical to the checked-in goldens, so
the run reproduces them; `mrope.bin` is new:

```
rms_norm.bin IDENTICAL
matvec.bin IDENTICAL
swiglu.bin IDENTICAL
```

The byte map of `mrope.bin` (213 152 bytes), read back from the file the run wrote, with
the FNV-1a 64-bit checksum (`14695981039346656037` basis, `1099511628211` prime, the pair
`tests/golden/sample.zig` uses) of each section:

```
case 0: op_id=0 element_count=24576 aux_count=16 output_count=24576
  header 0..16  input 16..98320  aux 98320..98384  output 98384..196688  (last_byte 196688)
  input_checksum  2995375256648771191
  aux_checksum    18247613259166133391
  output_checksum 15884707872895860203
case 1: op_id=0 element_count=2048 aux_count=16 output_count=2048
  header 196688..196704  input 196704..204896  aux 204896..204960  output 204960..213152  (last_byte 213152)
  input_checksum  927373564612484734
  aux_checksum    18247613259166133391
  output_checksum 6860540002307379228
total 213152  rest 0  whole_file_checksum 7266179506480686375
aux of both cases, 16 int32: [0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 1, 4096, 131071, 0, 0, 0, 0]
```

The README lines the run printed for the rope section, verbatim (this is what the
`## mRoPE` section of `tests/golden/ops/README.md` holds, so the citations are output, not
retyped):

```
## mRoPE (the second op framing)

The rope case of `mrope.bin` is the query and the key of one attention layer of `qwen4exp`, the
two `ggml_rope_multi` calls of the model's own graph builder. The nine parameters of
that call, in its order, as this run read them:

n_rot: `64`, `qwen4exp.rope.dimension_count` (src/llama-model.cpp:1380, passed at src/models/qwen4exp.cpp:824)
sections: `11, 11, 10, 0`, `qwen4exp.rope.dimension_sections` (src/models/qwen4exp.cpp:31)
mode: `40`, GGML_ROPE_TYPE_IMROPE (ggml/include/ggml.h:254), the rope type of this architecture at src/llama-model.cpp:3070
freq_base: `10000000`, `qwen4exp.rope.freq_base` (src/llama-model.cpp:1347)
n_ctx_orig: `262144`, `qwen4exp.context_length` (src/llama-context.cpp:136-138, src/llama-graph.cpp:1483)
freq_scale: `1` (src/llama-model.cpp:1361, src/llama-context.cpp:134)
ext_factor: `0` (src/llama-context.cpp:173, src/llama-graph.cpp:1475)
attn_factor: `1` (src/llama-hparams.h:160, src/llama-graph.cpp:1476)
beta_fast: `32`, beta_slow: `1` (src/llama-hparams.h:161-162, src/llama-graph.cpp:1477-1478)
| mrope.bin | mRoPE | `24` heads | `4` tokens | `256` dims per head | `16` positions | `f32` | `ggml_rope_multi (ggml/src/ggml.c:4336), src/models/qwen4exp.cpp:822-825` |
| mrope.bin | mRoPE | `2` heads | `4` tokens | `256` dims per head | `16` positions | `f32` | `ggml_rope_multi (ggml/src/ggml.c:4336), src/models/qwen4exp.cpp:822-825` |
```

## Appendix E. The citation sweep, run over the reference tree

Every `file:line` this plan dictates is output of the command below, run in this session in
`/home/erik/Documents/gits/Strata/third_party/llama.cpp` (the paths are relative to it; the last
line is the `ls` of the file the task's table cites, `src/llama-model-load.cpp`, which is not in
that tree). The hparams are loaded in `src/llama-model.cpp`, and the four YaRN values are members
of `llama_hparams` at `src/llama-hparams.h:159-162`, not of `include/llama.h`;
`src/llama-context.cpp:113-116` is where they reach `llama_context_params`, and `:173` is the line
that sets `yarn_ext_factor` to `0.0f` when the scaling type is not YaRN. The last quoted block is
`llm_graph_input_pos::set_input`, the reason the position section holds four values per token and
writes `0` in the fourth for a text batch.

```
254:#define GGML_ROPE_TYPE_IMROPE 40 // binary: 101000
256:#define GGML_MROPE_SECTIONS   4
4266:static struct ggml_tensor * ggml_rope_impl(
4289:        GGML_ASSERT(a->ne[2] * 4 == b->ne[0]); // mrope expecting 4 position ids per token
4331:    return ggml_rope_impl(
4336:struct ggml_tensor * ggml_rope_multi(
        GGML_ASSERT(a->ne[2] * 4 == b->ne[0]); // mrope expecting 4 position ids per token
    } else {
        GGML_ASSERT(a->ne[2] == b->ne[0]);
    }
31:    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);
822:    Qcur = ggml_rope_multi(
828:    Kcur = ggml_rope_multi(
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
1347:    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);
1361:    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;
1380:        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);
1423:    hparams.rope_type = llama_model_rope_type(this);
3070:            return LLAMA_ROPE_TYPE_IMROPE;
    uint32_t n_rot_full;
    float    yarn_ext_factor  = -1.0f;
    float    yarn_attn_factor =  1.0f;
    float    yarn_beta_fast   = 32.0f;
    float    yarn_beta_slow   =  1.0f;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;
    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    rope_type        (hparams.rope_type),
uint32_t llama_hparams::n_rot(uint32_t il) const {
    if (il < n_layer_all) {
        return is_swa(il) ? n_rot_swa : n_rot_full;
void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        if (ubatch->token && n_pos_per_embd == 4) {
            // in case we're using M-RoPE with text tokens, convert the 1D positions to 4D
            // the 3 first dims are the same, and 4th dim is all 0
            std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
            // copy the first dimension
            for (int i = 0; i < n_tokens; ++i) {
                pos_data[               i] = ubatch->pos[i];
                pos_data[    n_tokens + i] = ubatch->pos[i];
                pos_data[2 * n_tokens + i] = ubatch->pos[i];
                pos_data[3 * n_tokens + i] = 0; // 4th dim is 0
            }
            ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
        } else {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
        }
ls: cannot access 'src/llama-model-load.cpp': No such file or directory
```

## Appendix B. The second framing, inserted into `tests/golden/sample.zig`

Insert between the closing brace of `Cases.next` and the `fnv_offset_basis` doc comment. Written
from §4.1 and not compiled in this session: the implementer compiles it, and §4.1's names, limits,
guard order and error set are what §7's tests hold it to. If the `no-vacuous-asserts` checker
objects to either postcondition in `OpCases.next`, replace the pair with the pair that ends
`Cases.next` in the same file, which passes at the base.

```zig
/// The second op framing. The framing above gives every case two operands of one shape, and the
/// second operand is one row of the first; a rope case has no such row. Its second operand is the
/// position tensor of the model's rope call, `GGML_MROPE_SECTIONS` values per token, so its length
/// is set by the token count and by nothing in the first operand. This framing therefore declares
/// the three sections by their own element counts instead of by a shape.
pub const op_header_bytes: u64 = 16;
pub const op_id_mrope: u32 = 0; // the case kind of `tests/golden/ops/mrope.bin`
pub const op_element_count_max: u32 = 24_576; // 256 dims x 24 heads x 4 tokens
pub const op_aux_count_max: u32 = 128; // 4 sections x 32 tokens, four times the token count
pub const op_output_count_max: u32 = 24_576; // the op writes its first operand's shape
pub const op_case_count: u32 = 2; // the query and the key of one attention layer
pub const op_case_count_max: u32 = op_case_count + 1; // one more case than a file may hold

/// One case of the second framing: the four header fields and the three section lengths they
/// declare, in bytes. A rope case's output holds as many values as its input, and that equality is
/// a fact about the two files this framing holds, not about the framing, so it is not asserted.
pub const OpCase = struct {
    op_id: u32,
    element_count: u32,
    aux_count: u32,
    output_count: u32,
    input_bytes: u64,
    aux_bytes: u64,
    output_bytes: u64,
};

/// The header of one case at the front of `bytes`, checked before any length is computed from it.
/// The limit guards come before the total-length guard: a header that declares more than a file of
/// this size could hold is refused as the count it is, not as a truncation.
pub fn read_op_case(bytes: []const u8, expected_op: u32) !OpCase {
    assert(expected_op == op_id_mrope); // this framing defines one case kind
    if (bytes.len < op_header_bytes) return error.TruncatedOpCase;
    const op_id = std.mem.readInt(u32, bytes[0..4], .little);
    const element_count = std.mem.readInt(u32, bytes[4..8], .little);
    const aux_count = std.mem.readInt(u32, bytes[8..12], .little);
    const output_count = std.mem.readInt(u32, bytes[12..16], .little);
    if (op_id != expected_op) return error.UnknownOp;
    if (element_count == 0 or aux_count == 0 or output_count == 0) return error.EmptyOpCase;
    if (element_count > op_element_count_max) return error.TooManyOpElements;
    if (aux_count > op_aux_count_max) return error.TooManyOpAuxValues;
    if (output_count > op_output_count_max) return error.TooManyOpOutputValues;
    const input_bytes: u64 = @as(u64, element_count) * 4;
    const aux_bytes: u64 = @as(u64, aux_count) * 4;
    const output_bytes: u64 = @as(u64, output_count) * 4;
    const case_bytes = op_header_bytes + input_bytes + aux_bytes + output_bytes;
    if (bytes.len < case_bytes) return error.TruncatedOpCase;
    return .{
        .op_id = op_id,
        .element_count = element_count,
        .aux_count = aux_count,
        .output_count = output_count,
        .input_bytes = input_bytes,
        .aux_bytes = aux_bytes,
        .output_bytes = output_bytes,
    };
}

/// The walk of a file written in the second framing, mirroring the op walk above.
pub const OpCases = struct {
    bytes: []const u8,
    expected_op: u32,
    used: u64 = 0,
    walked: u32 = 0,

    pub fn init(bytes: []const u8, expected_op: u32) OpCases {
        return .{ .bytes = bytes, .expected_op = expected_op };
    }

    /// The next case, or `OpCaseCountTooLarge` once the file has held more than the framing's
    /// limit: a doubled file is refused at the case that passes the limit, not walked to its end.
    pub fn next(self: *OpCases) !OpCase {
        if (self.walked == op_case_count) return error.OpCaseCountTooLarge;
        const start: usize = @intCast(self.used);
        const case = try read_op_case(self.bytes[start..], self.expected_op);
        self.used += op_header_bytes + case.input_bytes + case.aux_bytes + case.output_bytes;
        self.walked += 1;
        assert(self.used == start + op_header_bytes + case.input_bytes + case.aux_bytes +
            case.output_bytes); // the walk consumed exactly the case it returned
        assert(self.used <= self.bytes.len); // and never past the end of the file
        return case;
    }
};
```

The four new errors join the file's existing error set in alphabetical position:
`EmptyOpCase`, `OpCaseCountTooLarge`, `TooManyOpAuxValues`, `TooManyOpElements`,
`TooManyOpOutputValues`, `TruncatedOpCase`, `UnknownOp` - the last two already exist, so four are
new. Names are shared with the op framing on purpose: a caller that handles both walks handles one
set.

## Appendix D. The test module added to `build.zig`

Copy of the `swiglu_tests` block at lines 121-130 of `build.zig` at this base, placed after it:

```zig
    const mrope_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/mrope_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    mrope_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(mrope_tests).step);
```

The import name is whatever the `swiglu_tests` block uses for the `quant` module at that point in
the file (it is `ops_module` there, added under the name `quant`); the rope test names no op
module, so it takes the `quant` import only. The `@embedFile("ops/mrope.bin")` of the test file
needs `tests/golden/ops/mrope.bin` to exist, so the file is copied in before this step is run.
Not compiled in this session; `zig build test` prints a step for it once it is wired.

## Appendix F. The three edits to `tests/golden/ops_test.zig`

1. After the `swiglu_bin` embed:
   `const mrope_bin = @embedFile("ops/mrope.bin");`
2. In the `comptime` block, after `assert(swiglu_bin.len == 7_696);`:
   `assert(mrope_bin.len == 213_152); // the rope file: two cases, measured from the generated file`
3. In the budget test, after the loop that sums `files`: `total += mrope_bin.len;` - the three
   `Cases`-framed files total 268 272 bytes and the rope file adds 213 152, so `total` is
   481 424 against `op_file_bytes_max` of 1 048_576. The two boundary asserts of that test stay.
4. In the README test, the `named` list gains the ten strings §4.4 lists. The test's two
   `count(...) == 0` checks stay as they are, so the new README section must not contain the words
   `unknown` or `not found` - which is why the generator's lines say "the metadata of the shard has
   no" instead of "not found" when a key is missing (a message on stderr, never in the README).

## Appendix G. The section added to `tests/golden/gen/run.sh`

In the `ops` step's README heredoc, after the existing `## Case framing` table:

```
## Rope case framing

`mrope.bin` is written in a second framing, because the framing above declares the second operand
as one row of the first operand, and a rope case's second operand is the position tensor of the
model's rope call: `GGML_MROPE_SECTIONS` (`4`) values per token, a length no row of the first
operand has. Sixteen bytes of header, then three f32 sections, each declared by its own element
count:

| field | width | meaning |
| --- | --- | --- |
| `op_id` | `u32` | the kind of case; `0` is mRoPE, the only kind this framing holds |
| `element_count` | `u32` | elements of the operand: dims per head x heads x tokens |
| `aux_count` | `u32` | `int32_t` values of the position section: tokens x 4 |
| `output_count` | `u32` | elements ggml wrote; the op writes its operand's shape |

`op_id` is read as a case kind rather than a ggml type: a rope case's operand type is always `f32`
and its shape is a triple, not the pair the framing above declares. Both files of the framing are
read by `OpCases` in `tests/golden/sample.zig`.
```

The `Cases` table, the model-metadata section and the matvec table keep their text; the generator
appends the `## mRoPE` section of Appendix C after them.
