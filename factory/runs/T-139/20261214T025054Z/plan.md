PLAN
## T-139: `app forward` runs every layer: the attention mixer in the walk

## 1. Goal

`app forward --check` runs every block of the model: the full-attention mixer (T-104) is wired into
the layer (T-102) and into the walk, so all 48 layer checkpoints carry numbers for one token at
position 0. The KV cache stays in the `Cache` struct `model/attention.zig` gives the caller.

## 2. Assumptions

- The capture is one token at position 0 with nothing cached, so each attention block attends over
  exactly one row: the walk builds one cache of one row per KV head (`cache_rows` 1), resets
  `written` to 0 before each block, and passes a mask of one `0.0`, positions `{0,0,0,0}` and
  `scale = 1 / sqrt(head_elements)`, the reference's `kq_scale`.
- The cache is one run per model, re-used by every attention block, like the mixer's and the FFN's.
- The indexer's four factors stay unbuilt: the capture indexes no node of them for the blocks it
  records, and `model/attention.zig`'s `step` already runs without them.
- "Refused with an error that names both counts" is a refusal line on the error channel holding both
  numbers plus an error tag; an error union carries no payload.
- The capture's recorded block count becomes a named constant of `model/reference.zig` (48, the
  number of `l_last-<N>.bin` files it holds), replacing the literal in `write_report`'s assert.
- The synthetic image grows `attention.key_length` and `value_length` from 1 to 2 and its
  `rope.dimension_sections` to `{1, 0, 0, 0}`: `ops/rope.zig`'s `mrope` asserts `n_rot >= 2` and
  `n_rot <= head_elements`, so a head of one element cannot run attention at all.

## 3. Files

- `src/model/attention.zig` -- `cache_elements` answers `Error!u64` and refuses `rows == 0` with
  `CacheLengthMismatch`; `Cache.from_slice` propagates it. Its own tests follow.
- `src/model/layer.zig` -- `Attention_run` (the walk's attention buffers, counts, cache, rope,
  positions, mask, scale), a new `Blocks.attention` field, and `step` running the mixer of the
  block's own kind and combining that mixer's answer row.
- `src/model/reference.zig` -- `captured_block_count: u64 = 48`.
- `src/cli/report.zig` -- `write_report` refuses more checkpoints than `captured_block_count`
  (error `TooManyBlocks`, one refusal line naming both counts) instead of asserting.
- `src/cli/forward.zig` -- an attention run in `Runs` (one allocation: the mixer's buffers with the
  cache carved from its tail), `Runs.blocks()` handing it over, the per-block state reset, and
  `block_checkpoint` no longer skipping an attention block; `runs_mixer` goes with that branch.
- `src/cli/forward_test.zig` -- the image's attention rows and rope metadata; the walk test now sees
  both blocks print numbers; a variant where block 1's capture file is one value off; the refusal
  test for a model with more blocks than the capture records.

## 4. Design

```zig
// model/layer.zig
pub const Attention_run = struct {
    buffers: *model_attention.Buffers,
    shape: *const model_attention.Shape,
    cache: *model_attention.Cache, // the caller-owned struct T-104 hands back
    rope: ops_rope.Parameters,
    positions: [4]i32,
    mask: []const f32, // one value per row of `cache`
    scale: f32, // 1 / sqrt(head_elements)
};
pub const Blocks = struct { ..., attention: ?*Attention_run };

// model/attention.zig
pub fn cache_elements(s: *const Shape, rows: u64) Error!u64; // rows == 0 -> CacheLengthMismatch

// model/reference.zig
pub const captured_block_count: u64 = 48;

// cli/report.zig
pub const Error = error{TooManyBlocks};
```

`step`'s mixer switch leaves the answer row of the block that ran in a `[]const f32` that the first
combine adds; the delta_net arm zeroes its state first as before, and the attention arm refuses
`MixerNotBuilt` when no `Attention_run` was handed over. Asserts: the two mixers' `embd` equals the
layer's (`at.shape.embd == s.embd`), the mask holds one value per cache row
(`at.mask.len == at.cache.rows`), and the answer row is one stream wide
(`block_out.len == s.embd`).

`cli/forward.zig` sizes the attention run as `shape.total_elements + cache_elements(&shape, 1)`, one
`gpa.alloc`, and asserts the two carves end to end (`cache.memory.ptr == buffers_run.ptr + total`).
`reset_block_state(blocks, kind)` switches on the block's kind: `zero_state` for a recurrent block,
`cache.written = 0` for an attention block.

## 5. Template

`src/cli/forward.zig:ple_run` and `:mixer_run` for the allocation-and-carve of the attention run;
`src/model/layer.zig:step` for the switch order; `src/model/attention.zig:Cache.from_slice` for the
cache carve; `src/cli/report.zig:read_residual` for the refusal-then-error shape of the block-count
guard.

## 6. Steps

1. `cache_elements` returns `Error!u64`; `Cache.from_slice` uses `try`; attention's own tests updated
   plus a `rows == 0` refusal. Check: `zig build test`.
2. `layer.zig`: `Attention_run`, `Blocks.attention` (`= null` in the test fixture builder `arm`),
   the switch in `step`. Check: `zig build test` -- the two `MixerNotBuilt` tests still pass.
3. `reference.zig:captured_block_count` and `report.zig`'s guard + `Error`. Check: `zig build test`.
4. `forward.zig`: the attention run, `blocks()`, `reset_block_state`, `block_checkpoint`, and
   `runs_mixer` deleted. Check: `zig build test` (the two-block walk test fails with a named
   expectation; fixed in step 5).
5. Image fixture: attention rows at key_length 2 and rope sections `{1, 0, 0, 0}`; walk test
   expectations for both blocks; the off-by-one capture variant for block 1; the block-count refusal
   test. Check: `zig build test` green.
6. `app forward --check` on the real model: 48 layer lines with numbers, every route `match`.
7. `zig fmt`, `fitness/run.sh`, the mutation pass over the task base, then the report.

## 7. Tests

- `cache_elements prices the two blocks and the score scratch` (existing, extended): a `rows` of 0
  answers `error.CacheLengthMismatch`; one row still prices `2 * kv_heads * head_elements + 1`.
- `the command walks two blocks: both mixers print numbers` (renamed, was "the attention block says
  missing"): block 0's and block 1's layer lines both carry `max_abs 0e0 rel_l2 0e0`, block 1's route
  line prints the ids its own gate kept (`ffn 1 route 0x1 x 2 missing`, the capture records no
  routing for it), and nothing reaches the error channel. Negative space: with the mixer unbuilt
  these lines say `missing`, so a walk that skips the block fails here.
- `one value off in the attention block's residual is that block's own difference`: the capture's
  `l_last-1.bin` holds the row with one stream element moved by 1; `layer 1` prints
  `max_abs 1e0`, `layer 0` still prints `max_abs 0e0`. Negative space: a walk that re-used block 0's
  residual, or compared the wrong file, prints zeros here.
- `a model with more blocks than the capture records is refused`: `write_report` handed 49
  checkpoints answers `error.TooManyBlocks` and prints
  `forward: report: 49 blocks, the capture records 48 blocks\n`; 48 checkpoints print the report and
  refuse nothing.
- The existing attention cache tests keep their shapes: `from_slice` at 0 rows still refuses, and
  now refuses for the same reason as `cache_elements`.

## 8. Fitness risks

- `function-length` (`fn_lines_max`): `write_report` and `check_model` are the long ones at the base;
  the guard adds ~8 lines to `write_report`. Measured below.
- `assertion-density`, `comment-ratio`, `pub-documented`, `line-citations`: new `pub` declarations
  carry doc comments; no new `path:N` citations.
- `no-surviving-mutants`: the attention arm of `layer.step` and the walk's cache carve are pinned by
  the two walk tests above.
- `forward-check-*` are tracked, not gated; the run's own numbers go below.
- Measured after each step of §6; the last `fitness/run.sh` result: not run.

## 9. Out of scope

- The four-factor indexer (`indexer.*`), the output head and logits (T-105), a KV cache that grows
  past one row (T-144), and any node of an attention block: the capture's `nodes/index.tsv` names
  nodes only for blocks 0 and 1, both recurrent.

```fitness-prediction
{
 "files": 87,
 "functions": 715,
 "tests": 784,
 "loc": 43312,
 "fn_lines_max": 69,
 "line_length_max": 103,
 "asserts": 1181,
 "assert_density": 2.005226480836237,
 "density_asserts": 1151,
 "density_functions": 574,
 "recursive_fns": 0,
 "usize_count": 0,
 "todo_count": 0,
 "history_refs": 0,
 "parse_errors": 0,
 "unbounded_loops": 0,
 "swallowed_errors": 0,
 "allocation_sites": 22,
 "vacuous_asserts": 0,
 "guarded_asserts": 0,
 "layer_violations": 0,
 "import_cycles": 0,
 "unlisted_areas": 0,
 "alloc_untested_files": 0,
 "fuzz_tests": 6,
 "unreferenced_files": 0,
 "unregistered_files": 0,
 "build_ok": 1,
 "test_ok": 1,
 "test_releasesafe_ok": 1,
 "doc_lines_deleted": null,
 "fmt_ok": 1,
 "dependencies": 0,
 "inspect_real_ok": null,
 "mutation_ok": null,
 "fuzz_ok": 1,
 "fuzz_edges": 825,
 "golden_regen_ok": null,
 "citations_bad": 0,
 "symbols_bad": 0,
 "line_citations": 100,
 "comment_ratio": 0.304,
 "pub_undocumented": 20,
 "forward_ok": null,
 "forward_layers": null,
 "forward_rel_l2_layer0": null,
 "forward_routes_matched": null
}
```
