PLAN
## T-104: The attention mixer for one token

## 1. Goal

Port `llama_model_qwen4exp::graph::build_layer_attn` (`src/models/qwen4exp.cpp`) for one token at
position 0 as its own mixer in `src/model/attention.zig`: q/k/v projections, per-head q and k
RMSNorm, partial mRoPE, dense attention over a caller-owned KV cache, output gate and output
projection. Wiring into `layer.zig` and `app forward` is T-139; this task ships the mixer and its
unit tests.

## 2. Assumptions

- "Partial mRoPE" is the reference's own condition: rotate the first `rope_dimension_count` (64) of
  the 256 elements of a head and copy the rest, which is what `ops.mrope` does when its `n_rot` is
  smaller than the head width it is handed.
- The gate half of `attn_q.weight` is the **second** half of every head's row: ggml builds `q` as
  view `{n_embd_head, n_head}` at offset 0 of a `2*n_embd` output and the gate as the same view at
  offset `n_embd`, so head `h`'s query is columns `h*key_len .. (h+1)*key_len` and its gate the same
  columns of the upper half. `weights.bind_attention` already asserts `attn_q_columns == 2 *
  attn_out_rows`.
- The KV cache is stored in the layout `ops.attention` reads: per KV head, one row of `key_len`
  (resp. `value_len`) elements per cached token. It has a fixed row count the caller chooses; the
  mask the caller hands the mixer has one value per cache row, so a row not yet written stays hidden
  by a `-inf` there. A `score + (-inf)` weight is exactly zero, so attending over hidden rows cannot
  change the answer.
- The attention scale `1/sqrt(head_elements)` is a step argument, like the RMSNorm epsilon: the
  reference reads it from `hparams.f_attention_scale` and the config area owns that key.
- mRoPE section ids for one token are `[4]i32`, the op's own type; the reference passes all four of
  a token's ids, and which one a pair uses follows the section widths.
- The cache lives in its own caller-owned memory, separate from the per-step buffer memory: a run
  keeps the cache across tokens while `Buffers` is per-layer scratch.
- `src/model/weights.zig` needs no new field: `bind_attention` already binds q, k, v, o, the two
  norms and `v_weight`.

## 3. Files

- `src/model/attention.zig` (new): the mixer. `Shape` (counts derived from `weights.Derived`),
  `Error`, `Buffers` (one caller-owned run of f32 carved into the step's views), `Cache` (the
  caller-owned KV cache: keys, values, its score scratch, row count, rows written),
  `shape`, `cache_elements`, `rope_parameters`, `step`, and the unit tests with their synthetic
  fixtures.
- `src/model.zig`: register the new file in the test block so its tests run
  (`registered-files`/`referenced-files`).
- No other file changes. `src/cli/`, `src/model/layer.zig` and `src/model/forward.zig` are untouched,
  so `forward_layers` stays 36 and an `.attention` block still answers `MixerNotBuilt`.

## 4. Design

`Shape` (all `u64`, counts of f32 elements unless the name says otherwise): `embd`, `q_columns`,
`kv_columns`, `v_columns`, `out_rows`, `head_elements`, `query_heads`, `kv_heads`, `row_elements`
(widest projection input row, `max(embd, out_rows)`), `total_elements` (`Buffers.from_slice`'s
exact length). `shape(derived: *const weights.Derived) Shape` derives `head_elements = key_len`
(asserting `key_len == value_len`, the reference's own `GGML_ASSERT`), `kv_heads = kv_columns /
key_len`, `query_heads = out_rows / value_len`, and asserts `q_columns == 2 * out_rows` (the gated
QKV) plus that each division is exact.

`Error = error{ NoMemory, BufferLengthMismatch, CacheLengthMismatch, CacheFull, MaskLengthMismatch,
RopeSectionInvalid, RopeBeyondHead }`.

`Buffers` fields, in carve order, each a `[]f32`: `q_full` (`q_columns`), `gate` (`out_rows`), `q`
(`out_rows`, normalized), `q_turned` (`out_rows`, `q` after mRoPE), `k` (`kv_columns`, normalized),
`v` (`v_columns`), `q_norm_weight` (`head_elements`, `attn_q_norm` dequantized), `k_norm_weight`
(`head_elements`), `attn` (`out_rows`, the gated attention answer), `input_row` (`row_elements`,
`matvec`'s f32-as-bytes input row), `out` (`embd`). `part_count` is `@typeInfo(Buffers)`'s field
count and `parts_of` mirrors it with an assert per length, as `delta_net` does.

Revised during the build: the draft had no `q_turned` and turned `q` in place, which Zig 0.17
forbids — `ops.rope.mrope` opens with `@memcpy(out, x)`, and `@memcpy` panics when its arguments
alias. The eleventh view holds the turned query, and the key needs no view of its own because
mRoPE writes it as it lands in the cache.

`Cache` fields: `keys` (`kv_heads * rows * key_len`), `values` (`kv_heads * rows * value_len`),
`scores` (`rows`, the attention scratch), `rows` (u64 capacity), `written` (u64 rows appended).
`cache_elements(s: *const Shape, rows: u64) u64` prices them; `Cache.from_slice(memory, s, rows)`
refuses a memory of any other length.

`rope_parameters(config: *const model_config.Config) Error!ops_rope.Parameters` maps
`rope_dimension_count` → `n_rot`, `rope_dimension_sections` → `sections`, `rope_freq_base` →
`freq_base`, `context_length` → `n_ctx_orig`, and the nine-argument defaults the M3 golden record
for `qwen4exp` (`freq_scale` 1, `ext_factor` 0, `attn_factor` 1, `beta_fast` 32, `beta_slow` 1).
It refuses a negative section (`RopeSectionInvalid`, before the `i32` → `u32` cast) and a
`rope_dimension_count` past `attention_key_length` (`RopeBeyondHead`, the condition the reference
tests before it calls rope at all).

`step(b: *Buffers, s: *const Shape, mixer: *const weights.Attention, cache: *Cache,
rope: ops_rope.Parameters, positions: [4]i32, mask: []const f32, scale: f32, epsilon: f32,
input: []const f32) !void`, in the reference's order:

1. guards: `input.len == embd`, `mask.len == cache.rows` (`MaskLengthMismatch`),
   `cache.written < cache.rows` (`CacheFull`); `epsilon > 0.0` and `scale > 0.0` asserted.
2. `project(b.q_full, mixer.q, input)` — `q_columns` rows of `embd` elements.
3. `split_norm_query(b, s, epsilon)`: per query head, `rms_norm(b.q[h*he..], b.q_full[h*he..],
   b.q_norm_weight, epsilon)` and `@memcpy(b.gate[h*he..],` the `he` elements after that head's
   query in `q_full`)`; then `mrope(b.q_turned, b.q, head_elements, positions, rope)` over all query
   heads at once.
4. `project(b.k, mixer.k, input)`, `project(b.v, mixer.v, input)`; `norm_key` runs `rms_norm` in
   place over `b.k` per KV head; `cache_token` per KV head calls `mrope` with the cache row
   `(head, written)` as its output and `@memcpy`s the value row into the cache.
5. `cache.written += 1`.
6. `ops_attention.attention(b.attn, b.q, b.gate, cache.keys, cache.values, mask, cache.scores,
   scale, head_elements)`.
7. `project(b.out, mixer.out, b.attn)`.

`project(out: []f32, tensor: Tensor, x: []const f32, row: []f32) !void` is the `delta_net` helper:
it asserts one output value per tensor row and one input value per row element, then calls
`ops_matvec.matvec(out, tensor, 0, x, std.mem.sliceAsBytes(row))`.
`dequantize_vector(tensor: Tensor, dest: []f32) !void` dequantizes a `{columns, 1}` tensor whole.

Invariants asserted at every head walk: the head's slice end is inside the vector, and the number of
heads times `head_elements` equals the vector length. The two in-place calls (`rms_norm` over one
head of `b.k`, `mrope` over `b.q`) are safe because both read a pair or an element before writing it,
and `mrope` copies `x` to `out` before rotating disjoint pairs; the comment says so.

Revised during the build: only the `rms_norm` over `b.k` is in place. The copied sentence is true of
`mrope`, but the `@memcpy` it copies with refuses an `out` that aliases `x`, so no `mrope` call here
shares them — one writes `b.q_turned`, the other a cache row.
`comptime { _ = &step; }` anchors the entry point until T-139 calls it, as `delta_net` does.

## 5. Template

`src/model/delta_net.zig` — `Shape` / `shape` / `Buffers` + `part_count` + `parts_of` + `Cursor` /
`from_slice` / `project` / `dequantize_whole` / the per-head loop of `normalize_qk` / the
`comptime { _ = &step; }` anchor / the synthetic GGUF fixture helpers `tensor_bytes`, `tensor_of`,
`fixture`, and its error-path and gate-effect tests.

## 6. Steps

1. New file: doc comment naming `src/models/qwen4exp.cpp`, `build_layer_attn`; imports; `Shape`,
   `Error`, `shape`. Register in `src/model.zig`. Check: `zig build test` green, `tests` count
   unchanged.
2. `Buffers`, `part_count`, `parts_of`, `Cursor`, `from_slice`, `Cache`, `cache_elements`. Check:
   `zig build test` green with the length tests of step 5 already in place.
3. `rope_parameters`. Check: green with its mapping and refusal tests.
4. `project`, `dequantize_vector`, `split_norm_query`, `norm_key`, `cache_token`, `step` + anchor.
   Check:
   `zig build test` green, `fn_lines_max` unchanged at 65 (every new function under 70 lines).
5. Fixtures and the tests of §7. Check: `zig build test` prints one more test block per §7 case and
   exits 0.
6. `zig fmt src build.zig`, `zig build`, `zig build test`,
   `fitness/run.sh`; then `mutate.sh` against `b6391d5b048bcbd0d4ddb3d711b663f36bda718a` and kill or
   claim every survivor. Check: every gate passes, `surviving_mutants` 0.

## 7. Tests

All in `src/model/attention.zig`, on two synthetic GGUFs whose `Derived` gives `embd` 3 and rows of
exact-integer F32 weights: `small`, `head_elements` 4 with one query head and one KV head
(`attn_q.weight` 8x3, `attn_k`/`attn_v` 4x3, `attn_out` 3x4, both norms 4x1), and `wide`,
`head_elements` 2 with four query heads and two KV heads (q 16x3, k/v 4x3, out 3x8, norms 2x1). The
rows are chosen so no two heads read the same elements and the two norm rows scale by position.

- `shape reads the head counts the projections divide into` — both fixtures' `head_elements`,
  `query_heads`, `kv_heads`, `row_elements` and `total_elements` (47 and 71) as literals.
- `Buffers carves exactly the run it was given` — every view's length, the carve walking the buffer
  in order (`out` starts 44 values in), and `BufferLengthMismatch` for one value short and one long
  of each fixture's `total_elements`.
- `cache_elements prices the two blocks and the score scratch` — 9 for one row of `small`, 18 for two
  rows of `wide`, a `Cache` of another length refused, and `rows` 0 refused.
- `rope_parameters maps the rope metadata the config reads` — every field of the op's `Parameters`,
  sections read in order from a config whose four widths are all different.
- `rope_parameters refuses metadata no head can hold` — a negative section is `RopeSectionInvalid`
  and `rope_dimension_count` past `attention_key_length` is `RopeBeyondHead`.
- `one token through one query head and one KV head` — one step at position 0, every stage pinned by
  literals: `q_full` (8), `gate` (the upper half), the normalized `k` and `q` (4 each), the cache's
  key row (position 0 turns nothing) and value row, `attn` (4) and `out` (3).
- `a position past zero turns the query and the key the cache holds` — positions `{3,0,0,0}`: `q_turned`
  and the cached key equal `rms_norm` then `ops.mrope` run by hand from the projection, and both moved
  from their position-0 literals.
- `four query heads and two KV heads, normed, turned, cached and attended` — the whole mixer against
  the ops it composes, run by hand from the fixture tensors: three projections, one `rms_norm` per
  head, the split into query and gate, both mRoPEs, the attention over the one visible row and the
  output projection, each compared with the mixer's own buffer.
- `the mask reads the cache in row order, and -inf hides a row` — a 2-row cache, two tokens: the
  second step's `attn` equals `ops.attention` run by hand over row 0 with mask `{0}`; with mask
  `{-inf, 0}` the same token answers what it answers through a one-row cache; the two masks answer
  differently.
- `the turned query is the one the attention scores, over two visible rows` — with mask `{0, 0}` the
  answer equals the hand-run attention over `q_turned`, and handing it the unturned `q` answers
  elsewhere (one visible row weights 1 whatever the query is).
- `a full cache, a mask of the wrong length and a short buffer refuse the token` — `CacheFull` on the
  second token of a 1-row cache, `MaskLengthMismatch` for a mask with a row too many and for the
  empty mask, `written` still 0 after both, `BufferLengthMismatch` one value short, and
  `CacheLengthMismatch` for a run priced for a different row count.
- `two tokens fill a two-head cache, one row per head` — rows 0 and 1 of both KV-head blocks: each of
  the four key rows equals that token's projection, normed and then turned, and each value row the
  projection copied.

Revised during the build, four drafted cases were not shipped as drafted: the real-model `Derived`
row of the shape test (the second fixture covers multi-head division instead), the zero-gate fixture
of `the output gate scales the attention answer` (the gate's sigmoid is pinned in `attn`'s literals
and in the mask test's hand-run attention instead), the NaN-prefill case of `every view of a step is
written`, and the prefilled unwritten slot (the two-token cache test pins the append offset instead).

## 8. Fitness risks

Gates from `fitness/manifest.json` with the base run's numbers (`fitness/run.sh` on the tree at
`b6391d5b`, `/home/erik/.local/state/factory/tmp/builder-20261204T032842Z/fb/fitness.json`):

- `assertion-density` (`density_asserts / density_functions >= 2`): base 996 / 497 =
  2.004024144869215; measured on the shipped tree 1049 / 516 = 2.0329457364341086.
- `tests-never-shrink`: base 726, `no_decrease`; measured 738, the twelve blocks §7 names.
- `comment-ratio <= 0.307`: base 0.304; the file keeps one doc comment per public declaration and a
  `why` only where the arithmetic is not obvious.
- `line-citations no_increase`: base 100 — the new file cites `src/models/qwen4exp.cpp` and
  `build_layer_attn` by name, never `file:NNN`. Same for `citations-bad` (base 0).
- `pub-undocumented no_increase`: base 20 — every `pub` item here is documented.
- `function-length` (`fn_lines_max <= 70`): base 65, measured 65. `line-length` (`<= 100`): base 100,
  measured 100 — `zig fmt` wraps nothing, so each line was kept under 100 columns by hand.
- `referenced-files` / `registered-files`: 0 and 0 measured; the file is registered in `src/model.zig`.
- `forward-layers-m3` (`forward_layers` 36) and every `golden-*` gate: measured 36 and green, no
  product or golden file changed.
- `mutation-runs` / `no-surviving-mutants`: `mutate.sh` against `b6391d5b048b`, 43 of 43 mutants
  killed, 5 did not compile, 0 survived; 48 of 141 generated mutants were reached, so the classes it
  did not reach were hand-planted — nine plants in the mixer's own lines (cache row offset, gate read
  from the query half, head stride, every head reading head 0's key, the wrong norm weight, the output
  projection reading the gate, values copied from the key, sections reversed, the unturned query
  scored) all killed.

```fitness-prediction
{"alloc_untested_files":0,"allocation_sites":14,"assert_density":2.0329457364341086,"asserts":1078,"build_ok":1,"citations_bad":0,"comment_ratio":0.303,"density_asserts":1049,"density_functions":516,"dependencies":0,"doc_lines_deleted":null,"files":83,"fmt_ok":1,"fn_lines_max":65,"forward_layers":36,"forward_ok":1,"forward_rel_l2_layer0":7.955551070242233e-08,"forward_routes_matched":0,"functions":656,"fuzz_edges":846,"fuzz_ok":1,"fuzz_tests":6,"golden_regen_ok":1,"guarded_asserts":0,"history_refs":0,"import_cycles":0,"inspect_real_ok":1,"layer_violations":0,"line_citations":100,"line_length_max":100,"loc":39278,"mutation_ok":null,"parse_errors":0,"pub_undocumented":20,"recursive_fns":0,"swallowed_errors":0,"symbols_bad":0,"test_ok":1,"test_releasesafe_ok":1,"tests":738,"todo_count":0,"unbounded_loops":0,"unlisted_areas":0,"unreferenced_files":0,"unregistered_files":0,"usize_count":0,"vacuous_asserts":0}
```

## 9. Out of scope

- Wiring the mixer into `layer.zig`, `forward.zig` or any `src/cli/` command (T-139), so
  `app forward --check` still refuses an attention block with `MixerNotBuilt` and
  `forward_layers` stays 36.
- Multi-token batches, the `llm_get_ubatch_for_causal` reordering, the MTP layers 48/49, NR
  (`nope_dim`/`pe_dim`) splitting, logit soft-cap, QSA top-k sparsity, and the `v_weight` tensor
  (bound but unused by the reference's dense path).
- A KV cache that grows or rewrites the model's `Derived`; the row count here is chosen by the caller
  at construction.
- `ffn_gate_inp` / KV-head sub-selectors, and any per-head score caching.
