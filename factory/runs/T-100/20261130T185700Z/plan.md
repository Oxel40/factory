PLAN
## T-100: The MoE FFN for one token

## 1. Goal

Port `build_layer_ffn` of `src/models/qwen4exp.cpp` for one token on top of the M2 ops: the router
picks `expert_used_count` of `expert_count` experts, each chosen expert's gate/up/down rows go
through `ops.matvec` and `ops.swiglu`, the outputs are summed with the normalized router weights,
and the shared expert is added scaled by a sigmoid gate. `app forward` prints one routing line per
layer so the next tasks have the shape to build on.

## 2. Assumptions

- The routing line's shape is `ffn <N> route <id>x<id>x...x<id> x <count>`: the human answer names
  `ffn <N> route <id> x 10`, one line per layer, after the `input` line and before the `layer`
  lines. The joined `x` separator and the trailing count are our reading of that shape; the JSON
  form carries the same list as `"ids"` and `"count"`.
- Routing input per the human answer: layer 0 reads stream 0 of `hc_init.bin`, layer N > 0 reads
  stream 0 of `l_last-(N-1).bin` -- the residual the capture holds before that layer, which is not
  that layer's FFN input (the mixer and the hyper-connection mix sit between). It is the input the
  capture gives us, and T-102 replaces it.
- The real-model clause is our own regression line, not the reference's: the ten ids and ten
  weights `ops.route` answers for those logits, pinned in a test.
- `expert_used_count == 0` is a config `validate` allows (`TooManyExperts` guards only the upper
  side), so the FFN answers the shared expert alone for it rather than panicking.
- The shared gate's sigmoid reuses `ops/delta_net_gates.zig`'s `beta_gate`, which is the same
  `1/(1+expf(-x))` the reference's `ggml_sigmoid` computes.

## 3. Files

- `src/model/ffn.zig` (new): the FFN's counts, caller-owned buffers, the routing entry point and
  the whole one-token step.
- `src/model.zig`: names `model/ffn.zig` in the area root's test block.
- `src/cli/forward.zig`: routes every block the walk binds, carries the ids to the report, prints
  the `ffn` lines, and its fixture tests' expected text gains those lines.
- `build.zig`: one row in `golden_roots` for the new golden test module.
- `tests/golden/moe_route_hc_init_0.bin` (new): the 512 router logits our layer-0 router answers
  for `hc_init.bin`'s first stream, then the ten i32 ids, then the ten f32 weights.
- `tests/golden/moe_route_test.zig` (new): reads that file, runs `ops.route` over the recorded
  logits, and pins the ten ids and ten weights as literals.

## 4. Design

`Shape` (all `u64`): `embd`, `expert_count`, `used`, `expert_ff`, `shared_ff`, `row_elements`
(the widest row read), `total_elements` (the buffer `from_slice` carves).

`pub fn shape(config: *const model_config.Config, derived: *const weights.Derived) Shape` --
`used` comes from the config because `Derived` prices no such count; `expert_count`, `expert_ff`
and `shared_ff` from `Derived`. Asserts: `expert_count >= 1`, `used <= expert_count` (both from
`validate`), `row_elements >= each width` (the scratch holds any row).

`Buffers` fields, in the order `parts_of` prices and `from_slice` carves: `logits`
(`expert_count`), `probs` (route's scratch, `expert_count`), `weights` (`used`), `gate`, `up`,
`act` (each `expert_ff`), `down` (`embd`: one expert's answer, reused for the shared expert's),
`shared_logit` and `shared_gate` (1 each), `sh_gate`, `sh_up`, `sh_act` (each `shared_ff`),
`row` (`row_elements`), `out` (`embd`). `Error = { NoMemory, BufferLengthMismatch }`, as in
`delta_net.zig`; `from_slice` asserts the carve covers the whole run and that `logits`, `row` and
`out` came out non-empty.

Two entry points, both taking the ids the caller owns:

```zig
pub fn route(b: *Buffers, s: *const Shape, ffn: *const weights.Ffn, input: []const f32,
             ids: []u32) !void
pub fn step(b: *Buffers, s: *const Shape, ffn: *const weights.Ffn, input: []const f32,
            ids: []u32) !void
```

`route` projects the 512 logits and calls `ops.route(ids, b.weights, b.logits, b.probs)`; asserts
`input.len == s.embd` and `ids.len == s.used`. `step` calls `route` and then the arithmetic of
`build_moe_ffn` in its order: per chosen expert, gate rows at `id * expert_ff`, up rows at the same
offset, `swiglu`, down rows at `id * embd`; the sum is seeded with `weights[0] * down` and each
later slot adds `weights[slot] * down` (`norm_w = true`, so the weights scale the outputs, not the
inputs); then the shared expert: `gate_bias` row 0 through `beta_gate`, gate/up/swiglu/down of the
`shexp` tensors, and `out[i] += shared_gate[0] * down[i]`. With `used == 0` the sum starts at zero
and only the shared term is added.

`fn project(out: []f32, tensor: Tensor, first_row: u64, x: []const f32, row: []f32) !void` wraps
one `ops.matvec`: asserts `tensor.info.dimensions[0] == x.len` before and
`tensor.info.dimensions[1] == out.len` after, which holds for every projection this file runs
(router, one expert's three, the shared three, the gate bias).

Report: `block_diffs` returns the diffs it returns today and appends `used` ids per block to one
flat `std.ArrayList(u32)`; `write_report` prints one `print_route` line per block between the
`input` line and the `layer` lines, asserting `routes.len == diffs.len * used`.

## 5. Template

`src/model/delta_net.zig` -- its `Shape`/`parts_of`/`Cursor`/`Buffers.from_slice`, its `project`
helper, and its fixture style (`tensor_bytes`, `tensor_of`, a `small` `Derived`, a `comptime`
block pinning the counts). The report line follows `src/cli/forward.zig:print_checkpoint`.

## 6. Steps

1. `src/model/ffn.zig`: `Shape`, `shape`, `Buffers`, `parts_of`, `project`. Check: builds once
   `src/model.zig` names it; `zig build test` stays green.
2. `route` and `step`. Check: compiles from a test block in the same file.
3. The file's own tests (§7). Check: `zig build test` green.
4. `src/cli/forward.zig`: `Ffn_run`, the per-block route in `block_diffs`, `print_route`, the
   extra `write_report` parameters, updated expected text. Check: `zig build test` green, and
   `app forward --check` prints 48 `ffn` lines.
5. Capture the pin: a copy of the tree in `$TMPDIR` with the block-0 logits, ids and weights
   dumped to a file; the bytes go to `tests/golden/moe_route_hc_init_0.bin`. Check: `wc -c` says
   2128.
6. `tests/golden/moe_route_test.zig` + its `build.zig` row. Check: `zig build test` runs it.
7. `zig fmt`, `zig build test`, `fitness/run.sh`, `fitness/mutate.sh`; kill survivors.

## 7. Tests

In `src/model/ffn.zig`, on a synthetic model of `embd = 2`, `expert_count = 4`, `used = 3`,
`expert_ff = 3`, `shared_ff = 2` whose rows are selectors over the input, so each projection
answers a small integer written in the table:

- `the router's ten ids of a small stack, and the weights that scale them` -- asserts the ids the
  router picks are the three highest logits (not slots: the ids name experts 3, 1 and 2 in that
  order) and that the weights are those logits' softmax normalized over the three.
- `two experts with equal scores pick the lower index` -- experts 1 and 2 hold the same logit at
  the top-`used` boundary; asserts the id list holds 1 and not 2, and that swapping which of the
  two rows is which leaves the sum unchanged, so the tie is paid at both entry points (`route` and
  `step`).
- `only the chosen experts' rows are read` -- the unchosen expert's rows hold values no chosen
  expert does; asserts the answer equals the hand-computed sum over the chosen three, so reading
  the whole stack or a wrong offset moves it.
- `the expert sum accumulates in f32 in slot order` -- weights of exactly 0.25 with one expert's
  answer at 2^24 and the others at 1: the f32 chain answers 4194304.0 exactly and an f64 chain
  answers 4194304.5, so the expected bit pattern pins the order.
- `the shared expert is added scaled by its sigmoid gate` -- a `gate_bias` row that answers 0
  gives a gate of exactly one half: asserts each output element is the routed sum plus half the
  shared answer, and a row that answers -1000 gives exactly the routed sum alone.
- `used == 0 answers the shared expert alone` -- the empty selection is the other side of the
  accumulate-then-add order.
- `a row the tensor does not hold is refused at both entry points` -- one expert stack truncated
  by one row: `route` and `step` each answer the refusal and leave `out` untouched.
- `the shared gate's exponential is the reference's expf, not the compiler's` -- the bit pattern
  `ops/delta_net_gates.zig` pins for `sigmoid` of that input, reached through this file's
  `beta_gate` call.
- `the buffer guards` -- `from_slice` refuses an empty run and a run one element long, and accepts
  exactly `total_elements`.

In `tests/golden/moe_route_test.zig`: the file's 2128 bytes frame as 512 f32 + 10 i32 + 10 f32;
`ops.route` over the recorded logits answers the recorded ids and weights, which are also written
as literals; every id is below 512 and distinct, and the ten weights are each above
`ops.route.sum_minimum` and non-increasing. The test says in its header that this is our output,
not the reference's: the reference's `ffn_moe_topk-0.bin` disagrees, and T-102 owns that equality.

In `src/cli/forward.zig`, the existing report tests gain the two `ffn N route 0 x 1` lines (the
image model has one expert and routes one), in both the text and JSON shapes, and their order is
asserted: after `input`, before `layer`.

## 8. Fitness risks

- `assert_density` is 2.0026 at the task base (810 asserts over 391 functions of 5+ lines), so
  every new function of 5+ lines comes with at least two asserts; not run.
- `comment_ratio` is 0.310 with a 0.315 gate: new code is commented at that rate or below;
  not run.
- `usize_count`, `line_citations`, `symbols_bad`, `vacuous_asserts`, `history_refs` must not grow:
  explicit `u64` everywhere, citations by file and function only; not run.
- `tests` and `fuzz_tests` grow only; `golden-regen` is untouched (no file under
  `tests/golden/ops/` or `tests/golden/quant/` changes).
- `no-surviving-mutants` over the diff: the offsets in `one_expert` (`id * expert_ff`,
  `id * embd`), the seed-then-add order, the gate multiply and the `from_slice` guards each need an
  input, which §7 names.
- `real-model-inspect` is untouched: `app inspect` prints nothing new.

```fitness-prediction
not run
```

## 9. Out of scope

- The hyper-connection mix and combine around the FFN, the output norm, the logits line, and any
  layer's `layer N` line turning from `missing` into numbers: T-102.
- Equality with `ffn_moe_topk-0.bin`, `ffn_moe_weights*-0.bin` or any other routing dump: T-102.
- Reading a layer's real FFN input (post-mixer, post-combine residual); routing here uses the
  capture's residual before the layer.
- No new C generator, no new golden op under `tests/golden/ops/`, no change to the M3 capture.
- No batch or multi-token FFN, no KV or cache, no fused kernel: `ops.matvec` per expert.
