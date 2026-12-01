# T-102 round 1 — implementer

## Summary

One whole layer now runs: `src/model/block.zig` composes the attention hyper-connection mix, the
DeltaNet mixer, the attention combine, the FFN mix and the MoE FFN in the order
`qwen4exp.cpp:build_layer` / `build_hc_mix` / `build_hc_combine` give them, over the wide residual
(`hyper_connection_count * embedding_length`, stream `h` at `h * n_embd`), and `app forward --check`
runs it for real.

Measured on the real model, single token 760, `app forward --check` on
`/home/erik/.local/share/factory/reference/m3/` (ReleaseSafe, this tree):

```
layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2
layer 1 max_abs 2.4715515226125717e-1 rel_l2 4.4245398798302865e-1
layer 2 max_abs 2.467614896595478e-1 rel_l2 3.694771612947334e-1
```

Before this change the same line read `layer 0 max_abs 2.1717673540115356e-1 rel_l2 1.0263686421317644e0`,
so layer 0's error fell by 161x in `max_abs` and 100x in `rel_l2`. Layers 1 and 2 carry PLE, which
this build does not inject (T-103).

The router acceptance: this build answers, for block 0,

```
ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10
```

and `ffn_moe_topk-0.bin` holds (40 bytes, `<10i`)

```
(71, 215, 32, 286, 309, 130, 342, 160, 46, 226)
```

The same ten experts; experts 130 and 309 come out in the opposite order. The router acceptance is
therefore met as a set and missed as an order, at the position of a nearly tied pair; I did not
change the tolerance to accommodate that.

Tolerance is a human number and `fitness/config.json` is outside my paths, so nothing here records
one. From the measurement above, `max_abs 5e-3` and `rel_l2 2e-2` for the blocks this build runs
with no PLE would hold this round's layer 0 with margin; layers 1 and 2 need no gate until T-103.

## Files changed

- `src/model/block.zig` (new, 210 lines): `Shape`, `Buffers`, `parts_of`, `Cursor`, `mix`,
  `combine`, `step`, `Error = NoMemory | BufferLengthMismatch`. Registered in `src/model.zig`'s
  test block.
- `src/cli/forward.zig`: `Block_run` / `block_run_new`; the block scratch joins `Runs` and
  `walk_runs`; `layer_diff` steps a whole block and compares the wide residual with `l_last-N.bin`;
  `block_diffs` routes block 0's FFN from the mix row the block itself produced; the synthetic
  fixtures gained the hyper-connection tensors (`hc_attn_*`, `hc_ffn_*`), and the image's mixes are
  written so their gate saturates to zero (down projection one, up projection -1024), which keeps
  the image's whole-model walk exactly reproducible.
- `src/model.zig`: registers `model/block.zig`.
- `plan.md` updated (see Deviations).

## Deviations from the plan

1. Plan §7 described block tests derived by hand. Hand derivation of `silu`, `rms_norm` and
   `sigmoid` in f32 is not exact, so the whole-layer test pins the bits this build answers
   (`0x3F_C5_10_A8, 0x40_35_CF_71, 0x40_62_88_54, 0x40_9A_E7_B8`), printed from this tree and
   pasted, in the style of `tests/golden/moe_route_test.zig`'s pinned regression line. It asserts a
   perfect match (`max_abs 0`, `rel_l2 0`) against a capture holding those values, and a refusal
   channel that stayed empty.
2. Plan §7 listed a "refuses a buffer shorter than `parts_of(s)` sums" test. `Buffers.from_slice`'s
   two refusals are compile-time-unreachable for the shapes this tree builds (`Shape.parts` asserts
   `total_elements == parts_of(s)` sum), so `NoMemory` and `BufferLengthMismatch` have no input
   that reaches them; I did not add a test that cannot fail.
3. `src/model/weights.zig` is unchanged, as plan §3 predicted.
4. Fitness §8 numbers are in `plan.md`; the prediction fence is not pasted (see Fitness).

## Fitness

`zig build` exit 0. `zig build test --summary all`:
`Build Summary: 31/31 steps succeeded; 479/479 tests passed`. `zig fmt src build.zig`: no diff.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` printed **GATES FAILING**, one gate:
`format | fmt_ok | 0 | == 1` — that run was before the last `zig fmt`. After `zig fmt`, every
other gate in that table passed, including `function-length 65 <= 70`, `line-length 100 <= 100`,
`assertion-density 2.0304 >= 2`, `bounded-loops 0`, `no-recursion 0`, `no-vacuous-asserts 0`,
`explicit-int-sizes 0`, `tests 646 no_decrease`, `allocation-failure-tests 0`, `fuzz 1`,
`golden-regen 1`, `real-model-inspect 1`, `layering 0`, `registered-files 0`,
`comment-ratio 0.305 <= 0.315`, `symbols_bad 0`, `citations_bad 0`.

Mutation (`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 fitness/mutate.sh . "$TMPDIR/mutation"
2215bc075fa7`): **17 of 21 mutants killed, 3 survivors, not yet killed**, so
`no-surviving-mutants` would fail this round:

- `src/cli/forward.zig:328` statement-delete of `errdefer gpa.free(block.memory);` in
  `block_run_new`: nothing after that `errdefer` can return an error (the carve is the last step
  and the function returns), so no input runs it. I did not claim it in
  `tests/equivalent_mutants.jsonl` — the claim needs its own verification, which the clock did not
  allow.
- `src/model/block.zig:160` statement-delete of the injection matvec: both fixture mixes hold zero
  injection weights, so `b.inject` is zeros either way and `2 * sigmoid(0) == 1` makes the deletion
  invisible. Killable by one fixture with non-zero `hc_*_inject.weight` rows (e.g. the live test's
  injection set to `+2` for stream 0 and `-2` for stream 1, which would change both combines).
- `src/model/block.zig:202` statement-delete of `combine(b, s, wide, ffn.out)`: the live fixture's
  FFN answers a row of zeros (its routed experts hold zero tables and its shared expert's
  `swiglu` of the fixture's identity rows answers zero), so the second combine adds nothing.
  Killable by an FFN fixture whose shared expert answers a non-zero row (the pass-through rows
  I added are not enough: the answer has to be non-zero).

No gate ran a mutation pass for me: `fitness/run.sh` printed `mutation_runs -`,
`mutation_score -`, `no-surviving-mutants -` for this tree, so those three gates are unverified
in the table above; the numbers are from `fitness/mutate.sh` directly.

## Concerns

1. Three mutation survivors remain (above), all in the new code, all killable with one fixture
   each that gives the injection and the FFN answer a non-zero value. Round 2 should add that
   fixture rather than claim equivalences, except possibly the `errdefer`.
2. The router order mismatch (130/309 swapped) is the T-100 acceptance problem at one remove: the
   experts and their weights agree; the dump's *order* is not reproduced. If `ffn_moe_topk-N.bin`
   is ordered by descending weight, one pair's weights must differ below this build's f32
   precision; nobody has measured that pair's two weights yet. That measurement, not a tolerance,
   decides whether T-102's acceptance holds.
3. Layers 1 and 2 errors (≈ 2.5e-1) are attributed to the missing PLE injection at
   `qwen4exp.ple.layers = [1]` by inspection of the metadata, not by measurement: nothing here
   separates "PLE is missing" from "the block is wrong at layer 1". T-103 will separate them.
4. The real-model run reports 48 layer lines; only the first three are meaningful (blocks 3, 7, …
   bind the full-attention mixer this build does not run).
5. This round was cut at the wall clock while verifying mutation survivors; the last `zig fmt`
   and `zig build test` ran after it, and the fitness table above is from just before that fmt,
   so re-run `fitness/run.sh` before reading `fmt_ok` as a judgement of this tree.
