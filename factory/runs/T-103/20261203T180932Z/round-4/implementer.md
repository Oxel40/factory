# T-103 round 4 — implementer

## Summary

Round-4 diff is the five feedback items the evaluator could close in code (items 3–7), plus the
measurements for items 1–2 (the M3 forward gap). The M3 acceptance bar is **not met**: three layer
checkpoints sit above `rel_l2 1e-3` and 0 of 48 `ffn` route records match the capture in order.
Round 3's causal attribution for that gap is withdrawn (see *Concerns*); the numbers below are what
this session measured, and the bar as written needs the full-attention mixer, which this build does
not have.

Round-4 diff (`git diff --numstat`, `HEAD` = `3c37bb7`, mutation base `b6efc04`):

```
0	2	src/cli/forward.zig
34	0	src/model/layer.zig
26	0	src/model/ple_test.zig
71	1	src/ops/ple_rows.zig
1	0	tests/equivalent_mutants.jsonl
```

Gates (`fitness/run.sh . "$TMPDIR/fitness-r4b"`, `$TMPDIR/fitness-r4b.json`): `"pass": true`,
`FAILING: []` — `build_ok 1`, `test_ok 1`, `test_releasesafe_ok 1`, `fmt_ok 1`, `tests 745`,
`line_length_max 100`, `assert_density 2.0038910505836576`, `comment_ratio 0.306`,
`fn_lines_max 69`, `usize_count 0`, `symbols_bad 0`, `citations_bad 0`, `vacuous_asserts 0`.

```
Build Summary: 31/31 steps succeeded; 571/571 tests passed
```

M3 forward check, same run (`$TMPDIR/fitness-r4b.log`), `forward_layers 36`,
`forward_rel_l2_layer0 7.955551070242233e-08`, `forward_routes_matched 0`:

```
layer 1 max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
layer 2 max_abs 0.000526154413819313 rel_l2 0.0033145187907724985
layer 4 max_abs 0.04275045916438103 rel_l2 0.16227196557151158
routes: 48, matching the capture in order: 0
```

## Files changed

- `src/ops/ple_rows.zig` (+71 −1) — the module doc now names the product caller: `model/ple.zig`,
  `row_indices`, hands `token_rows` the walk's current token and an empty `predecessors`, and reads
  back one row per declared head. Two tests with the names §Tests gives,
  `one token with no predecessors hashes its own id into the unigram heads` and
  `the longer n-gram heads of a first token read the padded zero row`, run the **model's own** hash:
  `qwen4exp.ple.ngram_size 3`, `heads_per_ngram 8`, `eos_token_id 248044`, the three
  `layer_multipliers`, and the shard's 16 `head_offsets` / `head_vocab_sizes`. The token is `760`,
  the id of the capture's `tokens.txt` (read through `reference.zig:first_token`). Expected rows are
  the 16 literals `19535898 … 315261947`, each also pinned inside
  `head_offsets[h] ≤ row < head_offsets[h] + head_vocab_sizes[h]`, plus the two spelled-out heads
  (`5005949768151888484 % 20000003 + 0`, `300001275 + 15260672`). The second test pins that the EOS
  padding and spelling `.{ id_eos, id_eos }` answer the same 8 longer-order rows, and that two real
  predecessors move all 8 of them and all 8 of the shorter-order ones.
- `src/model/layer.zig` (+34) — test `a refused block takes no PLE injection`: an `.attention` block
  carrying `ple_mix` and a live `model_ple.Run`, every wide slot and the two scratch views
  (`gated`, `conv`) prefilled with the all-ones bit pattern (a signaling NaN, so any value some
  stage wrote would not keep those bits). `step` answers `error.MixerNotBuilt`; the row, both
  scratch views and the routed ids are bit-for-bit as they came.
- `src/model/ple_test.zig` (+26) — test `the shape prices one PLE stage: its parts, the gather and
  the row scratch`: `gathered 4`, `kernel_elements 24`, `row_elements 4`,
  `row_elements >= embd`, `total_elements 104` (the 13 `parts_of` lengths), and the carve relations
  `emb.len == heads * head_width`, `kernel.len == kernel_elements`,
  `conv_state.len == hc_dim * (taps - 1)`, `input_row.len == row_elements`.
- `src/cli/forward.zig` (−2) — deleted `ple_run`'s two asserts (`emb.len == shape.gathered`,
  `gate.len == shape.streams`); they restated `Buffers.from_slice`'s own postcondition asserts.
- `tests/equivalent_mutants.jsonl` (+1, `cat >>`, 45 lines, all parse) — the claim naming `ple_run`.

## Deviations from the plan

1. §8 (plan.md:280) promises "`ple_run` and `Buffers.from_slice` get the checker". `ple_run` is
   already under it (`src/cli/forward_test.zig:1932`). `Buffers.from_slice` allocates nothing — it
   returns views carved out of the caller's slice, so `checkAllAllocationFailures` over it has no
   allocation to fail and the run would pass without pinning anything. Substitute declared here, not
   in code: the area's only allocation is `ple_run`'s `gpa.alloc`, which that test already fails one
   at a time.
2. §Tests names the two `ple_rows` tests; I kept both names but wrote their fixtures from the shard's
   real arrays instead of small invented moduli, because the acceptance question is the real model's
   rows. Their arithmetic was checked independently in Python from the shard's metadata before being
   pasted; the recomputed 16 rows equal the rows the product printed in a `$TMPDIR` probe tree.
3. My first version of those two tests used two file-scope `/// Test helper` functions in
   `src/ops/ple_rows.zig`. The analyzer counts file-scope functions of a `src/` file in
   `density_functions`, and the gate fell (`assert_density 1.996124031007752`,
   `density_functions 516`). They are inlined into the test bodies now: `1.996124031007752` →
   `2.0038910505836576` with the same asserts.
4. plan.md:60's instruction to append the equivalence claim: done by append, file not rewritten.

## Feedback addressed

- **Item 3** (`ple_rows` has no test on the model's own arrays): done, both named tests plus the doc
  line naming what `row_indices` hands the op.
- **Item 4** (no test that a refused block takes no injection): done, `src/model/layer.zig`.
- **Item 5** (shape test / allocation checker): shape test done; the `from_slice` checker is declared
  as a no-op substitute above (Deviation 1).
- **Item 6** (equivalent mutant recorded under the wrong function): appended a claim naming
  `src/cli/forward.zig:355` inside `ple_run`. Measured in this session, not copied: with the line
  removed (`sed -i '355d' src/cli/forward.zig`) the build printed
  `Build Summary: 31/31 steps succeeded; 571/571 tests passed` with exit 0, and the file was restored
  from a `$TMPDIR` copy (`grep -c "errdefer gpa.free(memory);"` back to 5).
- **Item 7** (two asserts in `ple_run` can never fire): deleted. The density note in that item held —
  after the deletion the metric is `2.0038910505836576`, above the 2 floor.
- **Items 1–2** (the gap, and updating the acceptance evidence honestly): measured, not closed. The
  probe work is in `$TMPDIR/t103probe`, never in the worktree (`git status --short` lists only the
  five files above, no untracked probe). What the probe answered:
  - the 16 PLE gather rows the product computes for the walk's token equal the rows recomputed from
    the shard's own metadata, so row selection is not the early-layer gap;
  - the PLE tensors are `blk.1.ple_key.weight` bf16 `[2560, 10240]`,
    `blk.1.ple_value.weight` bf16 `[2560, 2560]`, `blk.1.ple_conv1d.weight` f16 `[4, 10240]`, the
    three norm weights f32 `[10240]`; `tests/golden/ops/README.md` records a largest relative
    difference of `0.00682631` for bf16 matvec rows, and layer 1 is the only PLE layer
    (`qwen4exp.ple.layers: [i32; 1] = 1`) — so bf16 projection error is a **candidate** for the
    `1.19e-3` at layer 1, unconfirmed;
  - multiplying the injected PLE term by `1.0009765625` moved layer 1 from
    `1.1942177019980756e-3` to `2.035029693753318e-3` and layer 2 from `3.3145187907724985e-3` to
    `3.7340600233174955e-3`, layer 0 unchanged: the gap tracks the injected term's size, and a
    larger term is worse, so the gap is not under-injection.

## Fitness

`zig build` exit 0. `zig build test --summary all` → `31/31 steps succeeded; 571/571 tests passed`,
exit 0. `zig fmt src build.zig` leaves the tree formatted (`fmt_ok 1`).
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-r4b"` exit 0, `"pass": true`, no failing gate.

**Not run:** the mutation pass. The round's remaining wall clock went to the two style gates my own
additions broke (`line_length_max 101 → 100`, `assert_density 1.9961 → 2.0039`) and to the full
fitness pass; `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh
. "$TMPDIR/mutation" b6efc0496bec2d8cf611bf20b8769b6ab9b41be4` was never executed this round, so
`mutation_runs -`, `mutation_score -`, `surviving_mutants -`. The round must run it; the only mutant
I measured by hand is the `errdefer` deletion claimed above.

**M3 holistic acceptance: not met.** `rel_l2` at layer 1 `0.0011942177019980756`, layer 2
`0.0033145187907724985`, layer 4 `0.16227196557151158` (later checkpoints run from `0.21` to `0.41`),
and `routes: 48, matching the capture in order: 0`. No looser bound is proposed.

## Concerns

- **The bar needs a mixer this task never asked for.** `full_attention_interval = 4` makes layer 4 a
  full-attention block, and `model/layer.zig:step` still answers `error.MixerNotBuilt` for
  `.attention`; the walk covers 36 checkpoint layers. PLE work cannot close `0.16` there. **Question
  for the humans:** is the M3 forward-check bar (every layer `≤ 1e-3`, every route `match` in order)
  meant to be reachable before the attention task lands, or is T-103's acceptance the PLE-bearing
  checkpoints only? Layer 0 sits at `7.955551070242233e-8`, about four orders of magnitude under the
  bar.
- **Round 3's causal claim is withdrawn.** The older README's per-row 2.7 %–9.4 % regime does not
  explain this gap: with this tree layer 0 measures `7.955551070242233e-8`, and the gap arrives at
  layer 1 (the only PLE layer) and grows downstream. The bf16 `ple_key`/`ple_value` projections are a
  candidate for layer 1 only, and nothing measured here explains layer 2's growth, layer 4, or the
  routes.
- **`routes: 0 of 48 matching in order` is unexplained.** I did not find whether it is expert
  ordering, top-k ties, or the capture's record format; it is a separate defect from the numeric gap
  and the largest remaining unknown in this task.
- `assert_density` sits at `2.0038910505836576` (1030 asserts / 514 functions): one more product
  assert deleted, or one more file-scope helper added in a `src/` file, drops the gate. Same for
  `comment_ratio 0.306` against a 0.307 ceiling.
- The new `ple_rows` test pins the capture's token `760` and the shard's head arrays: if the token
  list changes, all 16 literals change with it (intended pin, but a refactor will trip it).
- `total_elements 104` in the shape test is a literal over the 13 `parts_of` lengths, so it moves
  with any change to `Buffers`' fields (intended pin).
