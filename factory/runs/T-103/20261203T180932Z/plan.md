PLAN
## T-103: PLE injection

## 1. Goal

Port `build_inp_ple` and `build_ple` of `src/models/qwen4exp.cpp` for one token at position 0:
gather the token's PLE n-gram rows, compute key/value/gate, the three grouped norms and the
dilated conv over a zero history, and add the result to the wide residual before the first mix of
every layer `config_rules.injects_ple` selects.

## 2. Assumptions

- One token, no predecessors: `set_input` pads the absent (k)-gram tokens with row 0, and the conv
  history `hist = (conv_kernel - 1) * ple_ngram_size = 9` columns are zeros. The conv tap `k` reads
  column `hist - (kern-1-k)*dil` back, so every tap but the newest reads a zero column and the
  dilation cannot change the answer for one token; the conv is the newest tap alone.
- The gathered row is read once per walk, not once per PLE layer, as the graph builds `ple_emb`
  once per ubatch. Bytes of the PLE shard one token reads: `head_count` rows of
  `per_layer_token_embd.weight` = 16 x 90 = **1440 bytes** for this model. Measured: shard 2's one
  tensor info is `per_layer_token_embd.weight`, dims `[160, 320001536]`, type id 20 = `.iq4_nl`,
  data offset 0; `.iq4_nl` is 18 bytes per 32 elements (`src/gguf/tensor_type.zig` size table), so
  one 160-element row is 5 blocks = 90 bytes. The whole table is 28,800,138,240 bytes, so one token
  reads 0.0000050 % of it.
- `query` is the wide residual itself (`grouped_norm(hidden, ple_norm_query)`), read before the
  injection is added; `hidden` is the wide residual in `[stream][embd]` order, which is ggml's
  `ne0`-fastest layout, so no transpose.
- The final add is `hidden + (gated + conv_out)` in that association, and `conv_out` already has
  `ggml_silu` applied.
- The score's scale is `1.0f / sqrtf((float) n_embd)` computed in f32 (the graph's op parameter),
  applied to the f32 narrowing of the `ggml_float` row sum: narrow, then multiply in f32.
- `silu` keeps `@exp` and the gate's `sigmoid` keeps `ops/exp.zig`'s `expf`, the split
  `src/ops/hyper.zig` states: the recorded `ggml_silu` is the `ggml_v_silu` SIMD path, the recorded
  `ggml_sigmoid` is the scalar `expf`.
- No new validation of `ple_dim * head_count == embedding_length`: `matvec` already refuses the
  mismatch with `VectorLengthMismatch`, and `config.zig`'s `validate` owns the PLE counts.
- The row indices stay `u32`, the type `ple_rows.token_rows` writes; `ple_rows_min` is what the
  binder priced the table's row count with, so every index it returns names a row the file holds.

## 3. Files

- `src/ops/ple_score.zig` (new): the per-stream dot of the normalized key and query, scaled by
  `1/sqrt(n_embd)` -- the `ggml_mul` + `ggml_sum_rows` + `ggml_scale` chain of `build_ple`.
- `src/ops/ple_conv.zig` (new): the newest tap of the dilated depthwise conv, then `ggml_silu`,
  over one token with a zero history.
- `src/ops/ple_rows.zig` (modify): two tests for the one-token case (no predecessors), and a doc
  line for what the model hands it. No code change.
- `src/ops.zig` (modify): register and re-export the two new ops.
- `src/model/ple.zig` (new): `Shape`, `Buffers`, `Run`, `row_indices` (config to row list),
  `gather` (table rows into one `ple_emb` row), `inject` (the whole `build_ple` body over the wide
  residual).
- `src/model/layer.zig` (modify): `step` takes `ple: ?*model_ple.Run`; when `layer.ple` is present
  the stage runs before the first mix. Its header note about the missing injection goes.
- `src/model/testing.zig` (modify): `tiny_ple`, a `weights.Derived` fixture with the PLE counts.
- `src/model.zig` (modify): name `model/ple.zig` and `model/ple_test.zig` in the area's test block.
- `src/model/layer.zig` tests (same file): two tests for the injection's place in the layer.
- `src/cli/forward.zig` (modify): `Ple_run` in `Runs`, `ple_run` allocation, one gather per walk,
  and the run handed to `layer.step` for the blocks that have a PLE mix.
- `src/cli/forward_test.zig` (modify): the allocation-failure test of `ple_run`, and the walk
  fixture gains the PLE tensors and metadata so the gather and the injection run end to end.
- `tests/equivalent_mutants.jsonl` (append if any equivalent mutant is found).

## 4. Design

```zig
// src/ops/ple_score.zig
pub const Error = error{ StreamCountInvalid, ScoreShapeInvalid };
pub fn score(scores: []f32, key: []const f32, query: []const f32, stream_count: u32) Error!void
```
`scores.len == stream_count`, `query.len == key.len`, `key.len != 0`, `key.len % stream_count == 0`
(errors for the two counts that come from metadata, asserts for the lengths the caller owns). Per
stream of `width = key.len / stream_count`: `var sum: f64` over `@as(f64, key[i] * query[i])` (the
product in f32, the accumulator `ggml_float`), then `@floatCast(sum) * scale` with
`scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)))`. Asserts: the three length relations,
and `width > 0`.

```zig
// src/ops/ple_conv.zig
pub const kernel_taps_max: u32 = 16;
pub fn conv_newest_tap(conv: []f32, value: []const f32, kernel: []const f32, taps: u32) !void
```
Error `KernelWidthInvalid` for `taps == 0 or taps > kernel_taps_max` (same shape as
`ops/conv1d.zig`: `taps` comes from metadata and the guard precedes the `- 1`). Asserts:
`conv.len == value.len`, `value.len > 0`, `kernel.len == value.len * taps`. Body, channel `c`:
`conv[c] = silu(value[c] * kernel[c * taps + taps - 1])`, `silu(x) = x / (1.0 + @exp(-x))`. The
kernel's column `k` is `kernel[c*taps + k]`, the element `k*nb[0] + c*nb[1]` of the stored
`[conv_kernel, hc_dim]` weight.

```zig
// src/model/ple.zig
pub const Shape = struct { embd, streams, hc_dim, head_width, heads, taps, row_elements, total_elements: u64 };
pub fn shape(derived: *const weights.Derived) Shape
pub const Error = error{ NoMemory, BufferLengthMismatch, TableMissing };
pub const Buffers = struct {           // carved from one caller-owned run, `from_slice`
    emb: []f32,      // one gathered table row: heads * head_width = embd
    key: []f32,      // hc_dim, the raw projection
    query: []f32,    // hc_dim, the normalized wide residual
    normed: []f32,   // hc_dim, the normalized key, and later the normalized gated value
    value: []f32,    // embd
    gated: []f32,    // hc_dim
    conv: []f32,     // hc_dim, the conv answer with `silu` applied
    weight: []f32,   // hc_dim, one norm weight dequantized at a time
    kernel: []f32,   // taps * hc_dim, the conv weight dequantized
    scores: []f32,   // streams
    gate: []f32,     // streams
    input_row: []f32,// one matvec's quantized input row, four bytes an element
};
pub const Run = struct { shape: Shape, buffers: Buffers };
pub fn row_indices(config: *const model_config.Config, token: u64, rows: []u32) ops_ple_rows.Error!void
pub fn gather(table: Tensor, rows: []const u32, head_width: u64, emb: []f32) quant.Error!void
pub fn inject(run: *Run, mix: *const weights.Ple_mix, wide: []f32, eps: f32) !void
```

`row_indices` hands `ple_rows.token_rows` `predecessors = &.{}` -- one token, nothing before it --
and the config's own multipliers/offsets/vocab sizes. Asserts: `rows.len == config.ple.head_count`,
`config.ple.head_count > 0`.

`gather` dequantizes row `rows[head]` of the table into `emb[head*head_width ..]`, one call per
head: asserts `emb.len == rows.len * head_width`, `rows.len > 0`, and
`table.info.dimensions[0] == head_width`. A row index past the table answers
`RowOutOfRange` from `dequantize_rows`, which is what a table smaller than the config priced says.

`inject` order, exactly the graph's: `matvec(key, ple_key, emb)`, `matvec(value, ple_value, emb)`,
`grouped_norm(query, wide, w_norm_query)`, `grouped_norm(normed, key, w_norm_key)`,
`score(scores, normed, query, streams)`, `ple_gate(gate, scores)`,
`gated[s*embd + i] = value[i] * gate[s]`, `grouped_norm(normed, gated, w_norm_conv)`,
`conv_newest_tap(conv, normed, kernel, taps)`, and last
`wide[s*embd + i] = wide[s*embd + i] + (gated[s*embd + i] + conv[s*embd + i])`.
Asserts: `wide.len == hc_dim`, the two norm weights' row width `== hc_dim`, the conv weight's
dimensions `[taps, hc_dim]`, `inject.info.dimensions[1] == streams`, `emb.len == heads*head_width`.
The injection is unconditional -- the caller only hands it a layer `injects_ple` selected, and
`layer.ple` is bound exactly when the file carries the six PLE tensors.

```zig
// src/cli/forward.zig
const Ple_run = struct { run: model_ple.Run, memory: []f32 };
fn ple_run(gpa: std.mem.Allocator, derived: *const model_weights.Derived) !Ple_run
```
`Runs` gains `ple: ?Ple_run`, `walk_runs` allocates it only when `derived.ple_dim != 0`, and
`check_model` calls `row_indices` + `gather` once after `init_wide_residual`, before the walk.
`block_checkpoint` and `block_diffs` pass `ple: ?*model_ple.Run` to `layer.step`.

Invariants to assert: the carve covers the whole run (`cursor.at == memory.len`), no view is empty,
and in `step`, `assert((layer.ple != null) == (ple != null))` -- a PLE layer with no run and a run
with no PLE layer are both bugs.

## 5. Template

`src/model/delta_net.zig` (`Shape`, `Buffers.from_slice`, `zero_state`, its `silu` and its
allocation-failure test) for the new `src/model/ple.zig`; `src/ops/conv1d.zig` for the new
`src/ops/ple_conv.zig`; `src/ops/hyper.zig:grouped_norm` for the score's accumulator and scale;
`src/cli/forward.zig:mixer_run` for `ple_run`.

## 6. Steps

1. `src/ops/ple_score.zig` + its tests. Check: `timeout 900 zig build test` green, the new tests run.
2. `src/ops/ple_conv.zig` + its tests; register both new ops in `src/ops.zig`. Check: `zig build
   test`, `referenced-files` and `registered-files` gates pass.
3. Two `src/ops/ple_rows.zig` tests for the one-token, no-history case. Check: their expected row
   list is the config's own arithmetic, printed by the same fixture table.
4. `src/model/ple.zig` (`shape`, `Buffers`, `from_slice`, `row_indices`, `gather`, `inject`) +
   `src/model/ple_test.zig`; name it in `src/model.zig`; add `tiny_ple` to `src/model/testing.zig`.
   Check: `zig build test`; the inject test's expected wide residual is hand-computed from the
   synthetic tensors.
5. `src/model/layer.zig`: the new `ple` parameter and the call before the first mix; two tests.
   Check: `zig build test` green, `layer.step`'s callers still compile.
6. `src/cli/forward.zig`: `Ple_run`, `ple_run`, `Runs.ple`, the gather, the pass-through.
   Check: `zig build test`; then the real command
   `zig build run --prefix "$TMPDIR/zig-out" -- forward --check /home/erik/.local/share/factory/reference/m3`
   and its per-layer numbers against the base capture below.
7. `src/cli/forward_test.zig`: `ple_run` allocation-failure test; PLE tensors and metadata in the
   walk fixture, with the zero-weight case keeping every existing expected line and one non-zero
   case showing the layer line move.
8. `zig fmt src build.zig`, `fitness/run.sh`, then `mutate.sh` over the changed files against
   `b6efc049`; kill survivors or claim equivalents. Re-paste the fence below from that run.

Base capture of the same command at `b6efc049` (4 of the 48 lines, and the route count):

```
input max_abs 0 rel_l2 0
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
layer 1 max_abs 0.24712564889341593 rel_l2 0.44154735825959807
layer 2 max_abs 0.24673720262944698 rel_l2 0.3699504237558603
routes: 48, matching the capture in order: 0
```

Block 1 is the only PLE layer of this model (`qwen4exp.ple.layers = [1]`), so the change is measured
by block 1's and block 2's numbers moving inside the README's 2e-2 and by the routes turning to
`match`.

## 7. Tests

`src/ops/ple_score.zig`:
- `the score is the f32 narrowing of the f64 row sum, scaled in f32` -- key row
  `0x4c31565e, 0x3fe81824, 0x3f5cfcbf`, query row all ones, width 3: the score is `0x4bccc586`,
  where summing in f32 answers `0x4bccc585`.
- `the scale multiplies the narrowed sum, not each term` -- key `16.427109, 76.59114, 27.544235`,
  query `1, 1, 1` (signs as searched): expected `0x424a8db6`, folding the scale into the f64
  accumulator answers `0x424a8db7`, folding it into each f32 product answers `0xc00e0476` at that
  fixture's other case. Both mutants die on these two patterns.
- `one stream's dot reads its own elements only` -- two streams of three, stream 1 built so a dot
  that ran over the whole `hc_dim` row answers a different value than stream 1's own dot.
- `the scale is one over the root of one stream's width` -- width 4 against the `hc_dim` of 8:
  the expected pattern is `1/sqrt(4) = 0.5`, and `1/sqrt(8)` is a different float.
- `a stream count of zero is refused` and `a section that is not a whole number of streams is
  refused` -- `expectError` on the two tags.
- `the dot's products are f32, summed in f64` -- the searched pair
  `6.205618, 4.8975906, 0.3100624, -19.897072` against
  `15.505386, 15.547379, 6.0846786, 2.819088`: `0x42887090`, where products kept in f64 answer
  `0x4288708f`.

`src/ops/ple_conv.zig`:
- `the newest tap of a zero history is the last weight of the channel's row` -- two channels, taps
  2, kernel rows `[a0, a1]` and `[b0, b1]` with all four weights different: only `a1`/`b1` may
  appear in the answer.
- `the conv answer goes through silu` -- the expected bits are the silu of the product, and the
  bare product is a different pattern; a negative input pins the sign.
- `a width of zero taps and a width past the maximum are refused` -- the two `expectError`s on the
  same call, and `kernel.len` the wrong count asserts (documented as a caller-owned length).
- `the kernel is channel-major, tap last` -- a fixture where swapping the two strides answers
  different values.

`src/ops/ple_rows.zig`:
- `one token with no predecessors hashes its own id into the unigram heads` -- the fixture table's
  16 rows, each expected value written as the arithmetic of that head's own offset, multiplier and
  vocab size.
- `the longer n-gram heads of a first token read the padded zero row` -- heads at or past
  `heads_per_ngram` answer the row of token 0, which is different from head 0's row in the same
  fixture.

`src/model/ple_test.zig`:
- `the shape prices one PLE stage` -- `total_elements` against the parts, `emb.len == heads *
  head_width`, and the row scratch at least `embd`.
- `the carve covers the run it was handed` -- a length one element off answers
  `BufferLengthMismatch`; an empty run answers `NoMemory`.
- `one gathered row per head, in head order` -- a synthetic `f32` table of distinct rows; `emb`
  equals the rows in the order `rows` names, and the head stride is `head_width`, not the table's.
- `a row the table does not hold is refused` -- the last row index plus one answers
  `RowOutOfRange`.
- `the row list is the config's own` -- `row_indices` over the config fixture's PLE arrays, with
  the head count asserted and each head's row inside its own offset window.
- `the injection adds gate-weighted value and conv to the wide residual` -- a synthetic six-tensor
  mix and a synthetic residual: every written element hand-computed, and the two streams the
  graph's `gated` term differs per stream (the gate differs), so a broadcast that used one stream's
  gate dies.
- `a score below zero gates the value down` -- a negative dot's stream differs from the same
  fixture with the dot positive, pinning `ggml_sgn`.
- `one norm weight per stage, dequantized before it multiplies` -- the three norm weights all
  different: the key stream, the query stream and the conv stream each carry their own weight's
  mark.
- allocation-failure test over `Buffers.from_slice`.

`src/model/layer.zig`:
- `a PLE layer injects before its first mix` -- the same fixture layer with a PLE mix whose `value`
  is non-zero and with it zero: the two answers differ, and the difference is what the mix and
  combine of the fixture propagate, not zero.
- `a refused block takes no PLE injection` -- an attention block with a PLE mix leaves `wide`
  byte-identical.

`src/cli/forward_test.zig`:
- `every allocation of a PLE run failing is reported, and none of them leaks` --
  `checkAllAllocationFailures` over `ple_run` with the `tiny_ple` derived.
- `the walk gathers the token's PLE rows and injects them` -- the walk fixture with PLE metadata and
  the seven PLE tensors: with zero weights every existing expected line still prints, and with the
  `ple_value` row non-zero the block's layer line moves off the zero-weight numbers.

## 8. Fitness risks

| function | metric | risk | result |
| --- | --- | --- | --- |
| tests-never-shrink | tests | new tests only | not run |
| assertion-density | assert_density | 2.004024144869215 now, and every new function carries at least two asserts, so the ratio cannot fall below 2 | not run |
| comment-ratio | comment_ratio | 0.304 against a 0.307 ceiling; the new files are code-heavy | not run |
| pub-documented | pub_undocumented | every new `pub` declaration gets a doc comment | not run |
| line-citations-never-grow | line_citations | no new `path:NN` citation; the port names file and function | not run |
| function-length | fn_lines_max | `inject` is the longest new function | not run |
| allocation-failure-tests | alloc_untested_files | `ple_run` and `Buffers.from_slice` get the checker | not run |
| referenced-files / registered-files | unreferenced_files | the two ops join `src/ops.zig`, `model/ple.zig` joins `src/model.zig` | not run |
| forward-check-layers / forward-layers-never-shrink | forward_layers | no block turns back to `missing` | not run |
| forward-check-routes | forward_routes_matched | expected to rise from 0 | not run |
| mutation-score | mutation_score | the pass runs over every changed file | not run |
```fitness-prediction
{"files":82,"functions":637,"tests":726,"loc":38077,"fn_lines_max":65,"line_length_max":100,"asserts":1025,"assert_density":2.004024144869215,"density_asserts":996,"density_functions":497,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":14,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":824,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.304,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.955551070242233E-8,"forward_routes_matched":0}
```

## 9. Out of scope

PLE state for a second token: no convolution history is kept, no
cache slot is written, and `ple_rows` beyond one token stays unexercised. Multi-token walks, the attention
mixer, the output norm and the logits are other tasks. Nothing in `src/model/weights.zig` changes:
the six PLE tensors and the table are already bound.
