PLAN
## T-102: One whole layer: hyper-connections around the mixer and the FFN

## 1. Goal

Assemble one whole DeltaNet layer -- hyper-connection mix, mixer, combine, mix, FFN, combine -- in
the order `build_hc_mix` / `build_hc_combine` of `src/models/qwen4exp.cpp` put them, and have
`app forward --check` run it for every block it can, so layer 0's residual and layer 0's expert
route are compared with the M3 capture.

## 2. Assumptions

- The layer belongs to the `model` area as a new file `src/model/layer.zig`; `src/model.zig`
  registers it (the `registered-files` gate). The CLI keeps the walk and the printing.
- A full-attention block still runs no layer: this build has no attention mixer, so its `layer`
  line and its `ffn` route line both keep saying `missing`. `model/config.zig`'s `layer_kind`
  decides, as it does today.
- The PLE injection at `qwen4exp.ple.layers` (layer 1 of the real model) is not built (T-103), so
  layer 1's second mix uses `hc_ffn_up` alone and its residual is reported, not held to a
  tolerance. Layer 0 is not a PLE layer, so its own check is unaffected.
- The capture's `ffn_moe_topk-<N>.bin` is i32 little-endian, 10 values, in the router's own order
  (`fitness/holistic/m3/README.md`). It is read as u32 bit patterns: an id is never negative, and
  a negative one simply never equals ours.
- The route verdict is printed on the existing `ffn` line, not as a new checkpoint line:
  `ffn 0 route 71x215x... x 10 match`, and `... differ`; the JSON line gains `"match":true|false`.
  No fitness function or expected file pins this text (nothing in `fitness/holistic/` holds a
  `forward` expectation), so the format is ours to fix; the CLI tests pin it.
- Tolerance: measured below in §8, and the number proposed to the humans.

## 3. Files

- `src/model/layer.zig` (new): the layer. `Shape`, `Buffers`, `Blocks`, `mix`, `step`, and the
  unit tests of a synthetic two-stream model.
- `src/model.zig`: import `model/layer.zig` in the area root's test block.
- `src/model/reference.zig`: read `ffn_moe_topk-<N>.bin` -- `routing`, `routing_name`,
  `routing_name_bytes_max`, and tests for both, including the allocation-failure helper extended
  to the new read.
- `src/cli/forward.zig`: the walk runs the layer instead of the bare mixer step and the bare gate;
  the `ffn` line carries the verdict against the capture's dump; a block with no mixer prints
  `missing` on both lines.
- `tests/equivalent_mutants.jsonl`: appended only if a mutant survives that no input can separate.

## 4. Design

Layout of the wide residual, as `hc_init.bin` and `l_last-N.bin` hold it and as
`model/forward.zig` builds it: stream `s` at `s * n_embd`, `hc` streams of `n_embd` values. ggml's
own order (`ne0 = n_embd` fastest), so no transpose anywhere.

```zig
pub const Shape = struct {  // every field is an element count
    embd: u64, // one stream: n_embd
    streams: u64, // hyper-connection streams: hc
    hc_dim: u64, // embd * streams, the wide row and the sum the norm reads
    hc_lr: u64, // hyper_connection.low_rank
    row_elements: u64, // the widest weight row a mix reads
    total_elements: u64, // the run `Buffers.from_slice` carves
};
pub fn shape(derived: *const weights.Derived) Shape;
```
`shape` asserts `hc_dim == embd * streams`, `streams >= 1 and hc_lr >= 1`, and
`row_elements == @max(hc_dim, hc_lr)` -- the relations `Binder.derived` established, the same way
`delta_net.shape` asserts its own.

```zig
pub const Error = error{ NoMemory, BufferLengthMismatch, MixerNotBuilt };
pub const Buffers = struct {
    xn: []f32,     // the normed wide residual, `hc_dim`
    gamma: []f32,  // `hc_*_norm.weight` dequantized, `hc_dim`
    low: []f32,    // the down projection, `hc_lr`
    act: []f32,    // its `silu(low / streams)`, `hc_lr`
    gate: []f32,   // the up projection, `hc_dim`
    inject: []f32, // the inject projection, one value per stream
    mixed: []f32,  // the gated mean: the row the block between the mixes reads, `embd`
    row: []f32,    // scratch for one dequantized weight row, `row_elements`
    pub fn from_slice(memory: []f32, s: *const Shape) Error!Buffers;
};
```
`from_slice` follows `delta_net.Buffers.from_slice`: `parts_of` in field order, `assert(total ==
s.total_elements)`, `assert(cursor.at == memory.len)`, and no view empty.

```zig
pub const Blocks = struct {  // the two blocks this layer runs between its mixes
    mixer: *delta_net.Buffers,
    mixer_shape: *const delta_net.Shape,
    ffn: *ffn.Buffers,
    ffn_shape: *const ffn.Shape,
};
fn mix(b: *Buffers, s: *const Shape, hc: *const weights.Hc_mix, wide: []const f32, eps: f32) !void;
pub fn step(
    b: *Buffers, s: *const Shape, layer: *const weights.Layer, blocks: *const Blocks,
    ids: []u32, wide: []f32, eps: f32,
) !void;
```

`mix` is `build_hc_mix`, in its order: dequantize `hc.norm` into `gamma` (one row of `hc_dim`);
`hyper.grouped_norm(xn, wide, gamma, eps, streams)`; `matvec(low, hc.down, 0, xn, row)`;
`hyper.low_rank_activation(act, low, streams)`; `matvec(gate, hc.up, 0, act, row)`;
`hyper.gate_and_mean(mixed, xn, gate, streams)`; `matvec(inject, hc.inject, 0, xn, row)`. It
asserts `wide.len == s.hc_dim` and that each dequantized row and projection lands at the length
`Shape` prices, and posts `mixed.len == embd` and `inject.len == streams`.

`step` is the layer loop's six steps. It takes the mixer's tensors out of `layer.mixer` with a
`switch` -- `.attention => return error.MixerNotBuilt`, so no arm of the union is read that the
checkpoint did not fill -- then:
1. `mix(..., &layer.hc_attn, wide, eps)`;
2. `delta_net.step(blocks.mixer, blocks.mixer_shape, recurrent, b.mixed, eps)`;
3. `hyper.combine(wide, wide, blocks.mixer.out, b.inject, streams)`;
4. `mix(..., &layer.hc_ffn, wide, eps)`;
5. `ffn.step(blocks.ffn, blocks.ffn_shape, &layer.ffn, b.mixed, ids)`;
6. `hyper.combine(wide, wide, blocks.ffn.out, b.inject, streams)`.

`combine` writes `out[i] = residual[i] + block[.]*weight` from the same index it reads, so passing
`wide` as both output and residual is in place, not an aliasing bug; `step` states that once. Its
asserts: `wide.len == s.hc_dim`, `ids.len == blocks.ffn_shape.used`, the two blocks' answer views
`== embd`, and a counter `assert(combined == 2)` so a skipped combine is caught (both mixes ran
`mix` twice by construction, since each of steps 1 and 4 calls it).

`reference.zig`:
```zig
pub const routing_name_bytes_max: u64 = 24; // "ffn_moe_topk-47.bin" is 19 bytes
pub fn routing_name(buffer: []u8, layer: u64) []const u8;
pub fn routing(self: *Reference, io: std.Io, gpa: std.mem.Allocator, sub_path: []const u8, out: []u32) ReadError!void;
```
`routing` is `residual` with i32 values: the file is sized to `out.len * 4` exactly, hashed, and
decoded little-endian; asserts `at == bytes.len` and `at % 4 == 0`. `routing_name` mirrors
`residual_name`, with `assert(@as(u64, buffer.len) == routing_name_bytes_max)`.

`cli/forward.zig`: a `Layer_run { shape, memory, buffers }` next to `Mixer_run` and `Ffn_run`,
allocated in `walk_runs` and freed in `Runs.deinit`; `block_diffs` hands `layer.step` the ids slice
it already carved and no longer calls `model_ffn.route` itself; `layer_diff` keeps only the
checkpoint read and the compare. `print_route` takes `ids: ?[]const u32` and
`expected: ?[]const u32` and prints `match`, `differ` or `missing`; `write_report` reads the
capture's dump per block (one `used`-long scratch allocation, freed before the report returns) and
prints `missing` for a block whose layer did not run, without reading that block's file.

## 5. Template

`src/model/delta_net.zig` (`Shape`, `Buffers.from_slice`, `parts_of`, `project`, `step` and its
counters) and `src/model/ffn.zig` (`shape`, `Buffers`, `step`). `reference.zig:residual` for
`routing`; `cli/forward.zig:mixer_run` for `layer_run`; `cli/forward.zig:read_residual` for the
route read.

## 6. Steps

1. `src/model/layer.zig`: `Shape`, `shape`, `Buffers`, `from_slice`, `parts_of`, and the comptime
   block anchoring `step`. Check: `zig build test` (the file is not yet registered: compile it by
   importing it from `src/model.zig` in the same step).
2. `src/model.zig`: register the file. Check: `zig build test` green, `referenced-files` clean.
3. `mix` and `step`, with their asserts. Check: `zig build test`.
4. The unit test of the synthetic two-stream model (§7). Check: `zig build test`.
5. `reference.zig`: `routing_name`, `routing`, their tests, and the allocation-failure helper
   extended. Check: `zig build test`.
6. `cli/forward.zig`: `Layer_run`, the walk, `print_route`, `write_report`; then the fixtures'
   capture writers gain `ffn_moe_topk-N.bin` and the pinned report texts change. Check:
   `zig build test`.
7. `zig fmt src build.zig`; the real run: `zig build run -- forward --check <reference>`; read
   layer 0/1/2's numbers and layer 0's route verdict; fix the arithmetic before reporting.
8. `fitness/run.sh` with the task base as `FITNESS_MUTATION_BASE`; kill every survivor; then
   `zig build test -Doptimize=ReleaseSafe`.

## 7. Tests

In `src/model/layer.zig` (a synthetic model, no real file, no GGUF on disk):
- `the whole layer of a two-stream model, in the reference's order` -- `n_embd` 3, `hc` 2,
  `hc_lr` 2 so `hc_dim` 6, the two streams holding different values, every one of the two mixes'
  four tensors valued so a swapped tensor changes the answer, and the DeltaNet mixer's `out`
  projection the identity. Asserts the whole 6-value wide residual after the layer against values
  computed by hand from the fixture, and asserts the residual actually changed from its input
  (the negative space: a layer that only ran the mixer leaves streams 1..3 as they came in).
- `each combine weights its own stream by its own inject` -- the same fixture with the two
  `inject` rows giving one stream weight 2.0 and the other 0.0 (`sigmoid` of `±large`), asserting
  one stream moved and the other did not; the negative case pins a combine that used one weight
  for every stream.
- `a mix reads the wide residual, not the row of one stream` -- `gamma` rows differ per stream, so
  a norm that took one row for all streams (or normalized the whole 6 values as one group) answers
  differently; asserted against the fixture's values.
- `the mix's low rank goes through silu before the up projection` -- `low` negative and positive
  in the same fixture, so `act` is neither `low` nor `silu` of the unscaled `low`.
- `the FFN reads the second mix's mean, and the ids come back from it` -- asserts the ids the layer
  returns are the ones the second mix's row selects, and that they are not the ones the *first*
  mix's row selects (the fixtures' two rows pick different experts). This is the acceptance clause
  for the FFN input.
- `an attention block's layer is refused, and nothing is written` -- `layer.kind = .attention`
  answers `error.MixerNotBuilt` and the wide residual is byte-for-byte what it was (prefilled with
  a pattern the layer cannot produce).
- `a run of the wrong length is refused, in both directions` -- `from_slice` on one element fewer
  and one more than `total_elements` answers `BufferLengthMismatch`; and `mix`/`step` refuse a
  `wide` that is not `hc_dim` long.
- the allocator case: `checkAllAllocationFailures` is not needed here (the file allocates nothing);
  the CLI's existing `check_with_allocator` covers the new allocation in `write_report`.

In `src/model/reference.zig`:
- `the experts of a captured routing file, in the dump's order` -- three ids written as i32
  little-endian, distinct bytes so a `.little`/`.big` mutant is caught, read back and compared.
- `a routing file of the wrong size is refused, naming the file` -- 8 bytes and 13 bytes for a
  three-id array, each refused `SizeMismatch` with `ffn_moe_topk-0.bin` in the trace.
- `the name of a layer's routing file is built from its layer number` -- 0, 2, 47.
- `every allocation of a capture read is reported, and none of them leaks` -- the existing helper
  extended to read the routing file too, so the new read is inside the allocation check.

In `src/cli/forward.zig` (fixtures extended, nothing weakened):
- the two existing report-text tests re-pinned with the route line's verdict word, and the JSON
  line's `match` field.
- `a route the capture disagrees with prints differ` -- a capture whose `ffn_moe_topk-0.bin` holds
  ids the fixture's router does not pick, asserting `differ` on block 0 and `match` on block 1.
- `a block this build runs no layer over prints missing on both lines` -- the attention block's
  `ffn` line says `missing` and reads no file from the capture.
- the image-capture fixtures gain the two `ffn_moe_topk-N.bin` files with the ids the fixture's
  router picks, listed in the digest list; the digest-refusal and size-refusal tests keep their
  own subjects.

## 8. Fitness risks

Baselines are the run of `/home/erik/factory/fitness/run.sh . "$TMPDIR/base"` on this tree at
`e9eaa8d` (`$TMPDIR/base/run.log`), before any edit.

| fitness function (id, gate) | base | this change |
|---|---|---|
| build `== 1`, gate | 1 | 1 |
| tests `== 1`, gate | 1 | 1 |
| tests-releasesafe `== 1`, gate | 1 | 1 |
| format `== 1`, gate | 1 | 1 |
| function-length `fn_lines_max <= 70`, gate | 65 | 65 |
| line-length `line_length_max <= 100`, gate | 100 | 100 |
| assertion-density `assert_density >= 2`, gate | 2.014423076923077 | 2.0 |
| no-recursion, no-vacuous-asserts, handled-errors, bounded-loops, gate | 0 | 0 |
| tests-never-shrink `tests no_decrease`, gate | 646 | 665 |
| explicit-int-sizes `usize_count no_increase`, gate | 0 | 0 |
| layering, no-import-cycles, referenced-files, registered-files, gate | 0 | 0 |
| no-history-comments, todo-markers, citations-never-grow, symbols-never-grow, line-citations-never-grow, gate | 0 / 0 / 0 / 0 / 100 | unchanged |
| comment-ratio `comment_ratio <= 0.315`, gate | 0.305 | 0.31 |
| pub-documented `pub_undocumented no_increase`, advisory | 20 | 20 |
| allocation-sites `allocation_sites`, advisory | 13 | 15 |
| allocation-failure-tests `alloc_untested_files <= 0`, gate | 0 | 0 |
| mutation-runs `== 1`, no-surviving-mutants `<= 0`, gates | base run had no base | 0 survivors |
| real-model-inspect `inspect_real_ok == 1`, gate | 1 | 1 |
| fuzz, fuzz-tests-never-shrink, golden-regen, gates | 1 / 6 / 1 | unchanged |

Risks: `comment_ratio` (0.305 of a 0.315 cap) is the tightest gate, so the new file carries doc
comments on public declarations and a `why` only where the line is not obvious. `assert_density`
is at 2.014 over a 2.0 floor: the new product functions each carry two or three asserts, and no
test-only assert counts. Mutation now runs against `e9eaa8d`, so every new line in
`layer.zig`/`reference.zig`/`forward.zig` gets a mutant planted on it.

```fitness-prediction
```

## 9. Out of scope

The PLE injection (T-103), the full-attention mixer, the output hyper-connection mix and the
logits line, `ffn_moe_weights*` / `result_output` checkpoints in the reader, and any change to the
M2 ops or the M3 capture.
