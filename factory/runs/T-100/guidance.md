## Guidance received 2026-11-30

### T-100: The MoE FFN for one token

asked: 2026-11-30T12:28:47Z
reason: the planner needs guidance

Run journal: `factory/runs/T-100/20261130T121037Z` (on main once the retro lands). Branch: `factory/T-100-20261130T121037Z`.

#### Question

> NEEDS_GUIDANCE
> ## T-100: The MoE FFN for one token
> 
> Two clauses of the task cannot both be planned as written. Everything else is ready: the port
> itself (`ops.route` + `ops.matvec` + `ops.swiglu` over 10 experts + the sigmoid-gated shared
> expert) is planned and its arithmetic checked; only the real-model clause below is blocked.
> 
> ## 1. Which vector is "the reference's residual as input"?
> 
> `task.md`: "On the real model, the experts chosen for layer 0 at position 0 equal the reference's
> routing dump (`fitness/holistic/m3/README.md`), given the reference's residual as input."
> 
> Measured this session, with the product's own `gguf/model_files.zig`, `model/config.zig`,
> `model/weights.zig` (`bind_layer(0)`), `ops/matvec.zig` and `ops/router.zig` (probe at
> `$TMPDIR/router_probe.zig`, `-OReleaseSafe`):
> 
> ```
> hc_init.bin bytes 40960
> stream 0 first 4 values 0.0014489889 -0.00006586313 -0.002502799 0.0006586313
> streams equal: true
> dump topk-0:   { 71, 215, 32, 286, 309, 130, 342, 160, 46, 226 }
> route ids:     { 481, 37, 140, 417, 325, 265, 343, 310, 51, 26 }
> route weights: { 0.10165682, 0.10108191, 0.10019293, 0.100149, 0.099743776, 0.09960736,
>                  0.099584475, 0.09944396, 0.099303655, 0.09923608 }
> matching slots: 0 of 10
> dump weights_norm: { 0.2691954, 0.12439415, 0.11904606, 0.08383827, 0.073064245, 0.07175019,
>                      0.06989286, 0.067206964, 0.064336024, 0.05727583 }
> ```
> 
> `hc_init.bin` holds 4 identical streams (the probe checks this), so all four give the same ten ids,
> and `ops.route`'s choice depends only on the *ranking* of the 512 logits, which no positive scaling
> of the input changes -- so normalizing or rescaling `hc_init` cannot change those ids either. The
> reference's ten weights are peaked (0.269 down to 0.057) while `hc_init`'s are all within 0.0025 of
> one tenth: the vector the reference's router saw is not in the direction of the captured residual.
> 
> That is what the graph says it must be: in `src/models/qwen4exp.cpp`, `build_layer` runs
> `build_hc_mix` on the residual *after* the mixer and its `build_hc_combine`, and passes that
> `cur` to `build_layer_ffn`. The capture holds only `hc_init.bin` (before the whole of layer 0),
> `l_last-N.bin` (after the whole of layer N, FFN included), `ffn_moe_*` and `result_output.bin` --
> `fitness/holistic/m3/dump/dump.cpp`'s `wanted()` list. No layer's FFN input is in the capture, and
> none can be derived from it without the mixer and the hyper-connection steps (T-101, T-102).
> 
> Recommended answer: leave the capture alone, and in T-100 probe the real model's layer-0 routing
> as a pinned regression line -- our ten ids and ten weights for `hc_init.bin`'s first stream, printed
> by `app forward` and byte-pinned in a test -- and move the equality with `ffn_moe_topk-0.bin` to
> T-102, which is the task that produces layer 0's FFN input. Reply `yes` for that, or name another
> input vector.
> 
> ## 2. Re-capture with the FFN's input, or not?
> 
> If the equality above is to be checked in T-100 rather than in T-102, the capture has to hold the
> vector the reference's `build_layer_ffn` was handed: one line in
> `fitness/holistic/m3/dump/dump.cpp`'s `wanted()` (a new `ffn_in-` prefix, plus a `cb(cur, "ffn_in",
> il)` the humans add), and a rerun of `fitness/holistic/m3/capture.sh` (about an hour of model reads,
> and it rewrites `SHA256SUMS`, which `fitness/holistic/m3/README.md` pins by sha256).
> 
> Recommended answer: no -- it is the humans' tool, the README pins the current capture's digest, and
> T-102 makes the same check with no new capture. If the answer is yes, T-100's probe compares our
> ten ids with `ffn_moe_topk-0.bin` and the plan will be rewritten around that input.
> 
> ## 3. What "wired into `app forward`" prints
> 
> `task.md`: "Wired into `app forward` so the next tasks can use it, even though no layer matches
> yet." `src/cli/forward.zig`'s report today is `input ... / layer N missing / logits missing`, and
> its own tests pin that text exactly.
> 
> Recommended answer: one line per layer, after the input line and before the `layer` lines:
> `ffn <N> route <id> x 10` -- the ten expert ids layer N's router picks from the input the capture
> holds for it (layer 0: `hc_init.bin`; layer N > 0: `l_last-(N-1).bin`, which is that layer's
> input residual but not its FFN input), so the next tasks replace the line's input and keep its
> shape. The `layer N missing` lines stay as they are until T-102. Reply `yes`, or say "no line,
> just the call" and the wiring will be the call plus a unit test only.

#### Answer


1. Yes. T-100 does not check routing against the reference. It pins our own layer-0 routing for
   `hc_init.bin`'s first stream (the ten ids and ten weights `app forward` prints) as a regression
   line in a test, and says in the test that this is our output, not the reference's. The equality
   with `ffn_moe_topk-0.bin` moves to T-102, which produces layer 0's FFN input; its acceptance now
   says so.
2. No re-capture now. If T-102 misses layer 0 and the FFN cannot be told apart from the mixer or
   the hyper-connection steps, the humans add the `ffn_in-` dump and re-capture then.
3. Yes: one line per layer, `ffn <N> route <id> x 10`, after the input line and before the `layer`
   lines, from the input the capture holds for that layer (layer 0: `hc_init.bin`; layer N > 0:
   `l_last-(N-1).bin`). The `layer N missing` lines stay until T-102.

