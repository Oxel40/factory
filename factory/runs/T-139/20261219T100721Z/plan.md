PLAN
## T-139: `app forward` runs every layer: the attention mixer in the walk

## 1. Goal
Run T-104's attention mixer inside the session's walk, so `app forward --check` runs every one of
the model's 48 blocks for one token at position 0 and prints numbers on all 48 `layer N` lines and
a route line for every block. Layers 0 to 2 print the same bytes as before.

## 2. Assumptions
- The session owns the attention scratch (buffers, mask, rope parameters, scale) as one shared run
  re-used by every attention block, the way it re-uses the FFN run; only the KV cache is per block,
  which `Session.cache` already holds.
- The token position the walk steps at is `session.position - 1` (`begin_token` has already
  advanced it); the mask is `0.0` at every row at or below that position and `-inf` above it.
- The score scale is the reference's `kq_scale`, `1 / sqrt(head_elements)`, which
  `model_attention.step` takes as an argument; the config offers no override the walk would read.
- `runs_mixer` goes rather than returning a constant: after this change the walk skips no block of
  any kind, so the predicate and the branches that used it have nothing left to say.
- The synthetic image's attention counts move to `key_length` 2 / `value_length` 2, because
  `ops/rope.zig` asserts `n_rot >= 2`, `n_rot % 2 == 0` and `n_rot <= head_elements`, and the image
  metadata holds `rope.dimension_count` 2: a head of one element admits no legal `n_rot`. The image
  attention tensors are re-shaped to match, and its two head norms are written rank 1.
- No new golden test: no ULP bound is pinned, so the golden README gains nothing.

## 3. Files
- `src/model/layer.zig` — `Attention_kit` (the buffers, shape, cache, rope, position, mask, scale a
  block's attention step reads), `Blocks.attention`, and `step` running either mixer.
- `src/model/session.zig` — `Attention_state` carved once per session; `step_block` hands an
  attention block its kit; `forward` steps every block; `runs_mixer` deleted; a capacity of no
  position refused with an error instead of an assert.
- `src/model/reference.zig` — `recorded_blocks`, the count of `l_last-<block>.bin` rows its digest
  list holds contiguously from block 0; `block_index_max`, the largest block number its own name
  buffers price.
- `src/cli/forward.zig` — refuse a model with more blocks than the capture records, naming both
  counts; drop `runs_mixer` and the branch that skipped a block.
- `src/cli/report.zig` — the `checkpoints.len <= 48` assert becomes the bound the reference's name
  buffers price.
- `src/model/image_writer.zig` — `Image_row.rank`, and the writer declaring that many dimensions.
- `src/cli/forward_image.zig` — key/value lengths of 2, the attention rows re-shaped, the two head
  norms rank 1, non-zero attention weights, and the re-measured file caps.
- `src/cli/forward_walk_test.zig`, `src/cli/forward_session_test.zig`,
  `src/cli/forward_head_test.zig` — the walk's expected lines now carry the attention block's
  route and layer numbers; the block-count refusal; the empty-capacity refusal.
- `src/model/attention_test.zig` if `cache_elements`' rows guard needs a new case (it already
  asserts `rows >= 1`; the session-side error is tested in `forward_session_test.zig`).

## 4. Design
- `layer.zig`:
  - `pub const Attention_kit = struct { buffers: *model_attention.Buffers, shape: *const
    model_attention.Shape, cache: *model_attention.Cache, rope: ops_rope.Parameters, position: u64,
    mask: []const f32, scale: f32 };`
  - `Blocks.attention: ?*const Attention_kit = null`.
  - `step` keeps its signature. It selects the mixer from `layer.mixer` into a local tagged union
    `Mixer = union(enum) { recurrent: *const weights.Delta_net, whole: *const weights.Attention }`;
    `if (which == .whole and blocks.attention == null) return error.MixerNotBuilt;` and
    `if (which == .recurrent) assert(blocks.attention == null);` — a recurrent block handed an
    attention kit is a caller bug. `assert(@as(u64, kit.mask.len) == kit.cache.rows);` before the
    step. Measured after: `fn_lines_max` for `layer.step`.
- `session.zig`:
  - `pub const Attention_state = struct { shape: model_attention.Shape, memory: []f32, buffers:
    model_attention.Buffers, mask: []f32, rope: ops_rope.Parameters, scale: f32 };` plus
    `attention_run(gpa, config, derived, capacity)` and `free_attention`. `scale = 1 /
    @sqrt(@as(f32, @floatFromInt(shape.head_elements)))`.
  - `Session.attention: ?Attention_state` — null exactly when the model holds no attention block
    (`config.full_attention_interval > config.block_count`).
  - `Session.init`: `if (capacity == 0) return Error.NoPositions;` in place of
    `assert(capacity >= 1)`; new error tag `NoPositions`.
  - `step_block`: for an attention block, fill a stack `model_layer.Attention_kit` from
    `self.attention.?` and `&self.cache[slot.slot].cache`, with `position = self.position - 1`, and
    the mask filled in place: `mask[i] = if (i <= position) 0 else -inf`.
  - `forward`: no skip; `assert(stepped == self.config.block_count)`.
- `reference.zig`: `pub fn recorded_blocks(self: *Reference) u64` walks `l_last-<n>.bin` names with
  `row_of`, stopping at the first `MissingChecksum`; `pub const block_index_max: u64 = 99;` pinned
  both sides by `comptime` asserts on `ple_stage_name_bytes_max` and the longest stage stem.
- `forward.zig`: `Error.BlockCountMismatch`; the refusal line is
  `forward: model {d} blocks, capture {d}\n`.
- `image_writer.zig`: `Image_row.rank: u8 = 4`; the writer passes `row.dims[0..rank]`;
  `assert(row.rank >= 1 and row.rank <= 4);`.

## 5. Template
`src/model/session.zig:Ffn_run`/`ffn_run` (a shared run carved once, freed by `deinit`) is the
shape of `Attention_state`; `src/cli/forward_walk_test.zig:walk_two_delta_capture` is the shape of
the capture that records the attention block.

## 6. Steps
1. `image_writer.zig` rank + `forward_image.zig` counts/shapes/rank; `zig build test`; re-measure
   and re-pin `image_file_bytes_max` and `image_two_delta_file_bytes_max` from the failing
   `expectEqual` output.
2. `layer.zig` kit + `step`; `zig build test` (the layer's own attention refusal test now needs a
   kit; the walk tests fail with the attention block running — read the printed numbers).
3. `session.zig` state, `step_block`, `forward`, `NoPositions`; `zig build test`.
4. `forward.zig` / `report.zig` / `reference.zig`: the count refusal and the new bound; then a
   temporary print of the block's residual, run the two-delta walk test, read the hex-float values,
   pin them as `two_delta_after_2`, and delete the print.
5. Update every expected-output string the walk tests hold; add the three new tests (attention
   block carries numbers; more blocks than the capture; capacity of no position).
6. `zig fmt`, `zig build test`, mutation pass, `fitness/run.sh`, the after `app forward --check`.

## 7. Tests
- `the attention block of the image runs its layer, and its line carries numbers` — the two-block
  image with `l_last-1.bin` and `ffn_moe_topk-1.bin` recorded for block 1: its route line names the
  two ids with a verdict and its `layer 1` line prints the distance `0e0 0e0`, because the recorded
  residual is the one its layer left. Negative space: the same walk with the residual left out of
  the digest list keeps printing `layer 1 missing` (already pinned by the tests above it).
- `a model of more blocks than the capture records is refused, naming both counts` — the two-delta
  image (3 blocks) over a capture that records residuals for 2: `check_model` answers
  `error.BlockCountMismatch` and the refused writer holds `forward: model 3 blocks, capture 2\n`.
  Negative space: the capture recording one more block than the model has walks (the existing
  walks record `l_last-0` for a 2-block model).
- `a session carved for no position refuses instead of asserting` — `Session.init` with capacity 0
  answers `error.NoPositions` on the tiny image's counts. Negative space: capacity 1 carves one row
  per cache (`cache_elements` prices `2 * kv_heads * 1 * head_elements + 1`).
- Existing tests re-pinned: the six walk tests' expected strings gain the attention block's route
  ids; the two-delta walk gains `ffn 2 route ... match` and `layer 2 max_abs 0e0 rel_l2 0e0`;
  `the image declares the config numbers that price its tensors` gains the key/value lengths.
- The image's rank-1 norms are pinned by the binder reaching them: a rank-4 write would leave the
  same bytes and the same numbers, so the rank itself is pinned in `image_writer.zig`'s own test on
  the parsed image's `dimension_count` for `attn_q_norm.weight`.

## 8. Fitness risks
Rows are from the base run pasted from `fitness-base.json` (`tests 856`, `loc 46766`,
`fn_lines_max 68`, `assert_density 2.0032626427406197`, `density_asserts 1228`,
`density_functions 613`, `forward_layers 36`, `forward_routes_matched 3`,
`forward_rel_l2_layer0 7.8104485826178e-08`, `comment_ratio 0.301`, `symbols_bad 0`,
`line_citations 100`), and each row names what my change lengthens:
- `function-length` (max 68 at base): `layer.step` and `Session.init` both grow; the after value is
  `not run` until step 2, and `layer.step` is split if it passes.
- `assertion-density`: new asserts land in new functions; after value `not run`.
- `forward_ok`, `forward_layers`, `forward_routes_matched`: 36 → 48 layers and 3 → 15 routes
  matched expected; `forward_rel_l2_layer0` must not move (layer 0 runs no attention). Measured
  after.
- `line-length`, `comment-ratio`, `tests`, `registered-files`, `referenced-files`: after `not run`.
- No gate reads the golden README; no golden file is regenerated.

## 9. Out of scope
- Block 1's `rel_l2` above the 1e-3 tolerance (T-167, T-168).
- The indexer: `indexer.*` tensors stay bound and unused, as the reference's top-k selection does.
- Multi-token walks, position rewinds, and any KV cache beyond one token.
- Making the *other* rank-1 tensors of the real file rank 1 in the image; only the two attention
  head norms are the task's.
