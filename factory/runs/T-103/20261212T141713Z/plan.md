PLAN
## T-103: PLE injection

Base: branch `factory/T-103-20261212T141713Z` at `71ee82f` (T-104 merged). The reviewed product
diff of the stopped attempt (`factory/T-103-20261203T180932Z`, merge-base `b6efc049`) is applied on
top of it, and this plan is written of the tree as shipped: the injection plus the stage-by-stage
comparison the human's answer asks for. The prior round's accepted defect list is the delta this
round builds; the injection itself is inherited code, re-verified below.

## 1. Goal

Give block 1 the PLE injection between the hyper-connection pre-mix and the mixer, and make
`app forward --check` compare every PLE stage it computes with the capture's `ple_*` file, so the
first stage over tolerance is named rather than guessed at. Layers 0, 1 and 2 must reach
`rel_l2 <= 1e-3` and their routes must `match`.

## 2. Assumptions

- The injection math is the reference's: `build_inp_ple` and `build_ple` of
  `src/models/qwen4exp.cpp`, one token at position 0 with an empty history.
- `ple.layers` holds one entry, `1`, so exactly one block injects, and it is a delta-net block
  (T-104's load guard proves that).
- The PLE table is `per_layer_token_embd.weight` at `[160, 320001536]`, IQ4_NL. One token gathers
  `heads = (ngram_size - 1) * heads_per_ngram = 16` rows. One row is 160 elements = 5 IQ4_NL blocks
  of 18 bytes = 90 bytes, so **one token reads 16 x 90 = 1440 bytes of the PLE shard**, and nothing
  else of that tensor: `dequantize_rows` reads the row's own byte run. The gathered vector is
  `16 x 160 = 2560` values = 10240 bytes of f32, which is `ple_embd.bin`'s size.
- The 10 stage files exist only for block 1.
  Revised during the build: the walk records stage lines only for a block whose bound layer carries a
  PLE mix, so block 1 is the only block that prints any, and the other 47 print none at all. The
  `missing` answer is for a stage file that injecting block's capture does not hold, which is what
  the synthetic walk fixture exercises.
- Routes are judged for the blocks the walk runs before the first attention block: 0, 1, 2.

## 3. Files

- `src/model/weights.zig` — unchanged this round. Revised during the build: `bind_ple_table`,
  `bind_ple_mix`, `Derived.ple_rows_min`, `ple_dim` and `ple_conv_kernel` already exist at the task
  base (an earlier task landed them), and this change only reads them; `git diff --numstat` against
  the task base lists no hunk in this file.
- `src/model/layer.zig` — `Shape.ple`/`Layer.ple` (`injects_ple`), `step`'s `ple_run` parameter,
  the `assert((layer.ple != null) == (ple_run != null))` pair, and the call that injects before the
  block's mixer.
- `src/model/ple.zig` — `Shape`, `Buffers`, `shape`, `row_indices`, `gather`, `inject`: gather,
  the two projections, the three grouped norms, score, gate, gated value, conv over zero history,
  and the add into every hyper-connection stream. New in this round: two more buffers,
  `normed_key` (the key after its own norm, which `normed` used to overwrite) and `out` (the wide
  row the injection hands to the mix), so all ten capture stages have a value to compare.
- `src/ops/ple_score.zig` — one stream's key-query dot product: f32 products, f64 accumulator, one
  scale of `1 / sqrt(stream width)` applied to the f64 sum.
- `src/ops/ple_rows.zig` — the reference's row hash (T-089's port) called for one token.
- `src/cli/forward.zig` — `Ple_run` scratch, `gather_ple` before the walk, `ple` passed per block,
  and the report's stage lines: one per PLE stage of the injecting block, in text and in `--json`
  (§4 gives the shipped line and record shape), with `Walk.stages` holding one `Stage` per file and
  `ple_stage_diffs` pairing each stage name with the buffer that holds it.
- `src/model/reference.zig` — `ple_stage_names`, `ple_stage_count`, `ple_stage_name_bytes_max` and
  `ple_stage_name` (the file name of one stage of one block: `ple_embd.bin`, `ple_key-1.bin`, ...).
  Revised during the build: no `stage_exists`; the walk already knows which block injects, and
  `residual` answers `MissingChecksum` for a stage file the capture does not hold, which is the same
  answer the layer lines use.
- `src/model/testing.zig` — the `tiny_ple` fixture; its doc comment names `Derived.ple_rows_min` and
  says the out-of-range refusal comes from the tensor's byte length (the prior round's nit).
- `src/model/ple_test.zig`, `src/ops/ple_rows_test.zig`, `src/cli/forward_test.zig` — the tests in
  §7.
- `src/model.zig`, `src/ops.zig` — register the new files in their area roots.
- `tests/equivalent_mutants.jsonl` — appended only for a mutant no input can separate.

## 4. Design

`ple.Shape` counts (all `u64`, units f32 elements unless noted): `embd = 2560` (one stream),
`streams = 4`, `hc_dim = 10240`, `head_width = 160`, `heads = 16`, `gathered = 2560`,
`taps = 4`, `kernel_elements = hc_dim * taps`, `row_elements = gathered`. `Buffers` fields, in the
order `parts_of` prices and `from_slice` carves, with each part's length: `emb` (`gathered`), `key`
(`hc_dim`), `query` (`hc_dim`), `normed_key` (`hc_dim`), `normed` (`hc_dim`), `value` (`embd`),
`gated` (`hc_dim`), `conv` (`hc_dim`), `out` (`hc_dim`), `conv_state` (`hc_dim * (taps - 1)`),
`gamma` (`hc_dim`), `kernel` (`kernel_elements`), `scores` (`streams`), `gate` (`streams`),
`input_row` (`row_elements`).
Invariants asserted in `shape`: `hc_dim == embd * streams`, `heads > 0`, `taps >= 1`,
`gathered >= head_width`, `kernel_elements >= hc_dim`, every running total monotone, and
`total > row_elements`. `Buffers.from_slice` refuses `memory.len == 0` (`NoMemory`) and a length
that is not exactly `total_elements` (`BufferLengthMismatch`) before it reads any count.

`inject` order, one per stage file: `emb` (gather) -> `key = ple_key * emb`, `value = ple_value *
emb` -> `normed_key = grouped_norm(key, norm_key)`, `query = grouped_norm(wide, norm_query)` ->
`scores[s] = dot(normed_key[s], query[s]) / sqrt(embd)` -> `gate[s] = sigmoid(sign(s) *
sqrt(clamp(abs(s), 1e-6)))` -> `gated[s][i] = value[i] * gate[s]` -> `normed = grouped_norm(gated,
norm_conv)` -> `conv = silu(conv1d(zero_history, normed))` -> `wide += gated + conv`, copied to
`out`. For one token at position 0 only the newest conv tap multiplies a non-zero column, and
`conv_state` is zeroed for exactly `taps - 1` columns per wide element.

`ple_score.score(out, key_stream, query_stream, scale)`: assertion that the two inputs are the same
length as the output's stream; the products are f32, the accumulator f64, the scale applied once to
the f64 sum, then narrowed to f32 — the order the reference's `ggml_mul` / `ggml_sum_rows` /
`ggml_scale` chain produces for a dot.

`forward.zig` report: after the layer lines, one line per stage of the injecting block, in
`ple_stage_names` order, naming the capture's own file without its extension: `<name> max_abs <a>
rel_l2 <r>`, and `<name> missing` when the capture holds no such file. The JSON record is
`{"checkpoint":"ple","stage":<name>,"block":<n>,"max_abs":..,"rel_l2":..}`, or `"missing":true` in
place of the two numbers. A stage with no capture file is not counted as a comparison.
Revised during the build: that is the shipped shape; the draft's `ple` tag, `[ <block>]` field and
`verdict` key are not printed, because `print_stage` re-uses the layer line's two numbers and the
stage name already carries the block number for the nine per-block files.

Measured stage lines for block 1 of the real capture (`app forward --check`, the whole output in
`$TMPDIR/t103/fwd2.txt`): every stage within `1.05e-7` of the capture's file.

```text
ple_embd max_abs 0e0 rel_l2 0e0
ple_key-1 max_abs 0e0 rel_l2 0e0
ple_value-1 max_abs 0e0 rel_l2 0e0
ple_key_normed-1 max_abs 0e0 rel_l2 0e0
ple_query_normed-1 max_abs 9.5367431640625e-7 rel_l2 1.0420741858877392e-7
ple_gate-1 max_abs 0e0 rel_l2 0e0
ple_gated_value-1 max_abs 0e0 rel_l2 0e0
ple_conv_in-1 max_abs 0e0 rel_l2 0e0
ple_conv_out-1 max_abs 2.9802322387695312e-8 rel_l2 9.703632351821787e-8
ple_out-1 max_abs 2.9802322387695312e-8 rel_l2 8.26171618001804e-8
```

Measured stage lines from the applied tree, before this round's fix (`app forward --check`,
ReleaseSafe, `$TMPDIR/t103/stage-before.txt`): *pasted below once run*.

## 5. Template

`src/model/delta_net.zig` (a per-block stage: `Shape`, `Buffers`, `shape`, one `run` over the
buffers) and `src/cli/forward.zig:print_route` (a capture comparison that reads a file per record
and prints one line). `src/model/conv1d.zig` is the convolution the stage reuses unchanged.

## 6. Steps

1. Apply the prior branch's diff; register `model/ple.zig` and `model/ple_test.zig` in `src/model.zig`
   and the ops files in `src/ops.zig`. Check: `zig build test` exit 0.
2. Fix `src/model/testing.zig`'s `tiny_ple` doc comment. Check: the words `table_rows_min` appear
   nowhere (`grep -rn table_rows_min src` -> 0).
3. Add `normed_key` and `out` to `Buffers`/`parts_of`, and write them in `inject`. Check:
   `zig build test` exit 0 and `ple_test`'s image-size literal matches the new total.
4. Add `ple_stage_names` / `ple_stage_name` / `stage_exists` to `reference.zig` and the stage lines
   to `forward.zig` (text and `--json`). Check: `app forward --check` prints 10 `ple ...` lines for
   block 1's stages and `missing` elsewhere; paste them into §4.
5. Find the first stage over tolerance and fix that stage in the product. Check: the stage line
   reads `match` (or the two errors are at rounding size), and layers 0-2 reach `rel_l2 <= 1e-3`.
   Revised during the build: measured, no PLE stage is over tolerance -- the ten lines above are all
   at rounding size, `ple_out-1` included, which is the row the block's mix reads. So the step has
   no defect to fix in the injection: the layer-1 distance of `1.1942177019980756e-3` and the
   layer-2 distance are introduced after `ple_out`, in the mixing and the mixer, which T-140's
   merged delta-net owns. The step's check of layers 0-2 at `1e-3` therefore still fails, and the
   report says so rather than fixing code that the capture shows to be right.
6. Tests of §7, `zig fmt`, `fitness/run.sh`, then the mutation pass over the changed lines.

## 7. Tests

- `src/ops/ple_rows.zig` (its own 13 test blocks; there is no `ple_rows_test.zig`) — the reference's
  row hash on a synthetic table, the model's own 16-head metadata, a token with no predecessors
  hashing its own id into the bigram heads, and the refusals of `row_indices`.
- `src/model/ple_test.zig` — the synthetic mix (`ple_key` 4x6, `ple_value` 4x3, unit gammas, two
  taps) and hand-computed `ple_after_1` residuals per stream, with a `comptime` block asserting the
  fixture is not the no-injection row; a gate that differs per stream; the conv over zero history
  answers only the newest tap; `inject` leaves no element of `wide` unwritten; a zeroed
  `conv_state` is pinned by a non-zero fill of the stage buffer before `inject`; `out` is asserted
  equal to the `wide` row the injection handed back, so a copy taken before the add or never taken
  fails (`normed_key` is pinned by the same hand-computed residual: reading `normed` in the score
  answers a different gate, and the asserted row is the hand-computed one);
  `checkAllAllocationFailures` over `ple_run`; `Buffers.from_slice` refusals for an empty buffer and
  a length one element off.
- `src/ops/ple_score.zig` (its own 6 test blocks) — the scale is one over the root of one stream's width; a score below
  zero is negative (the gate's sign comes from it); the f64 accumulator is pinned by a fixture whose
  f32-accumulator twin answers different bits (`0x4bccc586` vs `0x4bccc585`).
- `src/cli/forward_test.zig` — the synthetic walk runs block 1's injection end to end, and the ten
  stage lines name the ten capture files in order. Revised during the build: the fixture writes all
  ten stage files, each holding the rising row `1, 2, 3 ...` cut to that stage's own length (a
  `comptime` block pins those lengths to the image's declared counts), so each of the ten lines
  carries the measured distance to that row and every stage's pair of numbers differs from its
  neighbours': `ple_embd max_abs 6e0 rel_l2 3e0` through `ple_out-1 max_abs 8.738035202026367e0
  rel_l2 9.40904056885718e-1`. A line that read another stage's buffer, the wrong window or another
  name answers other numbers, and a stage file left out of the digest list prints `missing`.
- Negative space (`src/model/layer.zig`, `test "a refused block takes no PLE injection"`): a block
  that the real model injects at, given an attention mixer this build does not have, answers
  `MixerNotBuilt` before the assert that pairs the layer's mix with the run and before `inject`, and
  the wide row, `gated` and `conv` still hold the all-ones NaN the test filled them with, and no
  expert was routed. `src/model/ple_test.zig` refuses a run buffer of the wrong length and an empty
  one; `ple_rows.zig` refuses a head list with no heads.

## 8. Fitness risks

| manifest id (op, gate) | base (this tree, before §6 3-4) | expected after |
|---|---|---|
| tests-never-shrink (no_decrease, yes) | 757 | >= 757 |
| assertion-density (>= 2, yes) | 2.024390243902439 (1079/533) | not run |
| function-length (<= 70, yes) | 69 | <= 70 |
| line-length (<= 100, yes) | 100 | <= 100 |
| explicit-int-sizes (no_increase, yes) | 0 | 0 |
| registered/referenced-files (<= 0, yes) | 0 | 0 |
| forward-check-runs-gate (== 1, yes) | 1 | 1 |
| forward-layers-never-shrink (no_decrease, yes) | 36 | 36 |
| forward-check-layer0 (track) | 7.955551070242233e-08 | same order |
| forward-check-routes (track) | 0 | 0 (order-exact count; the walk's own `match` verdicts for 0, 1, 2 are in the log) |
| no-surviving-mutants | not run | pass |

```
{"files":86,"functions":674,"tests":757,"loc":40657,"fn_lines_max":69,"line_length_max":100,"asserts":1108,"assert_density":2.024390243902439,"density_asserts":1079,"density_functions":533,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":15,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":840,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.305,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.955551070242233e-08,"forward_routes_matched":0}
```

## 9. Out of scope

The attention mixer (`MixerNotBuilt`, T-139); layers 3 and on; the logits; multi-token PLE history
and the conv state across positions; any type assertion on `per_layer_token_embd.weight` (the
human's answer 4); the `tests/golden/ops/pin.tsv` and the `iq4_nl` type gate the prior record's
deviations claim the plan asked for; `fitness/holistic/m3/**` and the capture itself.
