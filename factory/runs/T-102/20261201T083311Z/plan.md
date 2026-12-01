PLAN
## T-102: One whole layer: hyper-connections around the mixer and the FFN

## 1. Goal
Run one `qwen4exp` block end to end -- the attention hyper-connection mix, the DeltaNet mixer, its
combine, the FFN hyper-connection mix, the MoE FFN, its combine -- so that `app forward --check`
runs layer 0 for real against the M3 capture, and layer 0's routed experts are the capture's.

## 2. Assumptions
- The block is assembled in a new `src/model/block.zig` (area `model`, above `ops`, `quant`, `gguf`).
  `src/model/weights.zig` needs no change: it already binds `hc_attn_*`, `hc_ffn_*`, the mixer and
  the FFN of every block (checked: `weights.Layer` fields, and `inspect`-measured shapes
  `blk.0.hc_attn_down.weight [10240, 320]`, `hc_attn_up [320, 10240]`, `hc_attn_inject [10240, 4]`,
  `hc_attn_norm [10240]`).
- The wide residual is `streams` rows of `embd` values, stream `s` at `s * embd` -- the layout
  `model/forward.zig:init_wide_residual` writes and `ggml_repeat_4d` of the reference gives
  (`build_hc_mix` reshapes `xn` to `(n_embd, hc, nt)`, so the stream stride is `n_embd`).
- The FFN reads the FFN mix's `mixed` vector (one `embd` row), not a stream of the wide residual.
  The report's `ffn N route` line therefore carries the ids of that row, and the `layer N` line
  compares the *completed* block's wide residual with `l_last-N.bin`. This is the reading the
  capture supports: `hc_init.bin` and `l_last-N.bin` are both 40 960 bytes = 4 streams x 2 560.
- PLE is T-103 and stays out: `qwen4exp.ple.layers = [1]`, so the reference injects PLE at the top
  of block 1 and this build does not. Block 1's line and every later line carry that difference.
- The tolerance stays a human decision: `fitness/config.json` is outside the paths this task may
  change, so the report states the measured error and the number to record.

## 3. Files
- `src/model/block.zig` (new, ~250 lines product): one block. `Shape`, `Error`, `Buffers`,
  `shape`, `step`, private `mix` and `combine`.
- `src/model.zig`: register `model/block.zig` in the area's test block.
- `src/cli/forward.zig`: add the block run to `Runs`; `layer_diff` becomes a whole-block step over
  the wide residual; a runnable block's route ids come out of `block.step`, a full-attention
  block's still come from `model_ffn.route` over the boundary stream. Test fixtures updated.
- `src/model/weights_test.zig`, `tests/`: only if a pinned line moves; the pinned layer-0 routing of
  `tests/golden/moe_route_test.zig` is the router over `hc_init.bin`'s first stream and does not move.
- Not touched: `fitness/config.json`, `fitness/holistic/m3/*`.

## 4. Design
```
pub fn shape(config: *const Config, derived: *const weights.Derived) Shape
pub const Shape = struct { embd, streams, hc_dim, low_rank: u64, total_elements: u64 }
pub const Error = error{ NoMemory, BufferLengthMismatch }
pub const Buffers = struct { xn, gamma, gate, down, inject, attn_stream, ffn_stream, row: []f32 }
pub fn Buffers.from_slice(memory: []f32, s: *const Shape) Error!Buffers
pub fn step(
    b: *Buffers, s: *const Shape, layer: *const weights.Layer,
    mixer: *model_delta_net.Buffers, mixer_shape: *const model_delta_net.Shape,
    ffn: *model_ffn.Buffers, ffn_shape: *const model_ffn.Shape,
    wide: []f32, ids: []u32, epsilon: f32,
) !void
fn mix(b: *Buffers, s: *const Shape, w: *const weights.Hc_mix, wide: []const f32, epsilon: f32) !void
```
Parts of one carve (f32 elements, real model in brackets): `xn`, `gamma`, `gate`, `row` at
`hc_dim` [10 240]; `down` at `low_rank` [320]; `inject` at `streams` [4]; `attn_stream`,
`ffn_stream` at `embd` [2 560]. `hc_dim = streams * embd`.

`step` order, the order of `llama_model_qwen4exp::graph::graph`: `mix(hc_attn)` -> `delta_net.step`
over `attn_stream` -> `combine` with `mixer.out` -> `mix(hc_ffn)` -> `ffn.step` over `ffn_stream`
-> `combine` with `ffn.out`. `wide` is updated in place; `ids` comes back with the `used` experts
the FFN kept; the mixer's state is the caller's to zero.

`mix` order, `build_hc_mix`: dequantize `hc_*_norm` whole into `gamma`; `hyper.grouped_norm(xn,
wide, gamma, epsilon, streams)`; `matvec(down, w.down, 0, xn, row)`; `hyper.low_rank_activation`
in place over `down`; `matvec(gate, w.up, 0, down, row)`; `hyper.gate_and_mean(stream, xn, gate,
streams)`; `matvec(inject, w.inject, 0, xn, row)`.

Invariants asserted: `wide.len == hc_dim == streams * embd`; every mix tensor's stored dimensions
equal the `Shape` (`norm [hc_dim,1]`, `down [hc_dim,low_rank]`, `up [low_rank,hc_dim]`, `inject
[hc_dim,streams]`); `ids.len == ffn_shape.used`; each projection's row count equals its output's
length; `step` writes every stream of `wide` and no value outside it.

## 5. Template
`src/model/delta_net.zig:shape`, `Buffers.from_slice`, `parts_of`, `Cursor`, `step` -- the same
Shape/Buffers/one-run carve. `src/cli/forward.zig:layer_diff` for the block loop.

## 6. Steps
1. `src/model/block.zig`: `Shape` + `shape` + `Buffers` carve, registered in `src/model.zig`.
   Check: `zig build` and `zig build test` green with no caller yet (`comptime { _ = &step; }`).
2. `mix`, `combine`, `step`. Check: compiles; the anchored `step` is compiled.
3. `src/cli/forward.zig`: add `Block_run` to `Runs`/`walk_runs`; replace the mixer-only step in
   `layer_diff` with `block.step`; route ids as in 2. Check: `zig build test`.
4. Synthetic block tests in `block.zig` (2.5). Check: `zig build test`.
5. `zig fmt src build.zig`; `fitness/run.sh`; `mutate.sh`; `app forward --check` on the real
   capture. Check: gates green, no surviving mutant, the report's numbers measured.

## 7. Tests
- `a two-stream block leaves the streams it was given when both mixes and both answers are zero` --
  with the two mixes' `down`, `up`, `inject` and the mixer's and FFN's answer all zero, `wide` comes
  back byte-identical, and every `ids` slot holds the expert the router named. Negative space: a
  combine that added an unwritten row, or a step that wrote a stream it never read, fails it.
- `the attention mix feeds the mixer a gated mean of the two streams, not stream 0` -- the two
  streams differ everywhere; the mixer is the identity fixture (`forward.zig:fixture_mixer`
  pattern), so the block's first combine adds that mean to every stream, and the expected residual
  is the hand-computed mean times `2 * sigmoid(inject / streams)`. A mix that took stream 0 alone,
  or averaged without `1 / streams`, fails.
- `each combine scales the block answer by its own inject` -- the two mixes hold different
  `inject` rows; the two combines weight the same answer differently, and the low rank and gate
  are saturated (104 and -104) so `silu` and `sigmoid` answer exactly. Swapping the two mixes'
  tensors, or dropping the `2 *`, fails.
- `the FFN reads the FFN mix's row, not the boundary stream` -- the router rows select the ids, and
  the ids of this fixture differ from those the boundary stream would give.
- `a buffer that is not the whole carve is refused` -- `BufferLengthMismatch` for one value short
  and one long, `NoMemory` for the empty run.
- CLI: `the report's route line carries the block's own FFN ids` and the existing
  `each block steps over stream 0 of the residual` re-written to the whole-block step.

## 8. Fitness risks
Rows name `fitness/manifest.json` (op, gate) and this run's number; `not run` until measured.
- `tests` (==, gate): base 26 test-blocks-by-file count; after: not run.
- `assertion-density` (>= 2.0): not run.
- `function-length` (<= 60): not run -- `step` and `mix` are the two to watch.
- `bounded-loops`, `no-recursion`, `layering`, `referenced-files`, `registered-files`: not run.
- `no-surviving-mutants` (<= 0): not run; the mutation pass over the task base `2215bc0`.
- `real-model-inspect` (== 1): unchanged -- `inspect` prints nothing this task touches.
- `comment-ratio`, `line-length` (<= 100), `explicit-int-sizes` (no_increase): not run.
Measured real-model numbers for the report (`app forward --check`, ReleaseSafe, this tree, token
760, reference `~/.local/share/factory/reference/m3/`):
before the change, `layer 0 max_abs 2.1717673540115356e-1 rel_l2 1.0263686421317644e0` and
`ffn 0 route 481x37x140x417x325x265x343x310x51x26 x 10`. After the change, the same command prints

```
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
```

and `ffn_moe_topk-0.bin` holds `71 215 32 286 309 130 342 160 46 226`: the same ten experts with
the nearly tied pair 130/309 in the opposite order. Proposed tolerance for a human to record in
`fitness/config.json`: `max_abs 5e-3`, `rel_l2 2e-2` for the blocks with no PLE injection; no
number for layers 1 and 2 until T-103 lands PLE.

```fitness-prediction
not run -- the fitness-prediction fence is the JSON of a fitness/run.sh pass over the shipped
tree; round 1's pass printed `format | fmt_ok | 0` (the run predated the final `zig fmt`) and
`mutation_runs -`, so no clean analyzer JSON exists. Re-run `fitness/run.sh` at the task base
comparison; `fitness/mutate.sh` over `2215bc075fa7` measured 17 of 21 mutants killed, 3 survivors.
```

## 9. Out of scope
PLE injection (T-103), the full-attention mixer (T-104), the output norm and logits (T-105), the
multi-token walk and state carry, changing `fitness/config.json`'s tolerance, and any change to
what the report's line *shape* is beyond the ids the `ffn N route` line carries.
