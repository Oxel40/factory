# T-103 round 2 — implementer

## Summary

Round 2 wired PLE injection into the layer and the forward walk, and repaired every
gate round 1 failed on (`build_ok`, `test_ok`, `fmt_ok`, `line_length_max`). It did
**not** fix the three semantic findings in round 1's feedback, and it made the
forward gate worse: `app forward --check` on the real model now aborts
(`forward_ok 0`, `forward_layers 0`, previously `1` / `36`). Two gates fail:
`forward-check-runs-gate` and `forward-layers-never-shrink`.

What landed this round:

- `src/model/layer.zig`: `step` takes `ple_run: ?*model_ple.Run`, asserts that a
  block's PLE weights and its scratch travel together
  (`assert((layer.ple != null) == (ple_run != null));`), and runs
  `model_ple.inject` ahead of the first hyper-connection mix, which is the order of
  the layer loop of `src/models/qwen4exp.cpp` (`build_ple` before `build_hc_mix`).
- `src/cli/forward.zig`: a `Ple_run` stage (shape from `model_ple.shape`, one slab
  carved by `model_ple.Buffers.from_slice`, owned by `Runs.deinit`), a
  `gather_ple` helper that hashes the token's head rows with
  `model_ple.row_indices` and gathers them with `model_ple.gather` once per walk,
  and the stage threaded through `block_diffs` / `block_checkpoint` into
  `model_layer.step`. The stage is allocated in `check_model`
  (`if (derived.ple_dim != 0) runs.ple = try ple_run(gpa, &config, &derived);`).
- Two new tests in `src/model/layer.zig` (the file's own fixture layer plus a PLE
  mix): one drives `step` with a PLE stage and asserts (a) every one of the six wide
  values that the same layer leaves **without** a stage is changed, and (b) the same
  residual is answered when the injection is done by hand ahead of the five pieces in
  the reference order — that equality, and the same equality over the routed ids, is
  what pins the injection *before* the mix. A second test pairing a PLE block with no
  scratch against a scratch with no weights was dropped, see Deviations.

## Files changed

`git diff --numstat b6efc0496bec2d8cf611bf20b8769b6ab9b41be4`, `src/` only:

```
78	15	src/cli/forward.zig
2	0	src/model.zig
150	7	src/model/layer.zig
321	0	src/model/ple.zig
284	0	src/model/ple_test.zig
3	0	src/ops.zig
1	1	src/ops/hyper.zig
142	0	src/ops/ple_score.zig
```

`src/model/ple.zig`, `ple_test.zig`, `ple_score.zig`, `model.zig`, `ops.zig` and
`ops/hyper.zig` carry round 1's work; this round's session wrote
`src/cli/forward.zig`, `src/model/layer.zig`, `src/model/ple.zig` and
`src/model/ple_test.zig` (`git status --short`: those four, nothing else). No file
outside `src/` was modified. No probe or scratch file was left in the tree.

## Deviations from the plan

- My session context was compacted mid-round. After that I worked from the code and
  from the reference rather than re-reading the plan step by step, so I cannot
  attest that every §Tests item of the plan was written, and I did not re-check the
  plan's step list against the diff. Any plan step I did not do is listed above as
  not done rather than as done.
- The third test I started for `layer.zig` — a PLE block with no scratch, and a
  block with scratch and no weights, both refused by the pairing assert — was
  dropped, not weakened: this Zig's `std.testing` has no `expectPanic`, and no test
  in this tree observes an `std.debug.assert` firing (they abort the test process).
  Greps: `grep -n "pub fn expect" $std_dir/testing/std.zig` has no `expectPanic`;
  `grep -rn "expectPanic" src/` is empty.

## Feedback addressed

1. **Row index / `token + head_offset`** — *not addressed*. `model_ple.row_indices`
   still forwards to `ops_ple_rows.token_rows(rows, token, &.{}, …)` unchanged; that
   op, not this round's code, owns the row arithmetic.
2. **`head_vocab_sizes` unused** — *not addressed* in the sense the finding means.
   The array is passed into `token_rows` (round 1), but I did not verify that the op
   uses it the way `llm_graph_input_ple::set_input` does, which is
   `mixed % head_vocab_sizes[h] + head_offsets[h]` with `mixed` the n-gram hash of
   the token and the `ngram_size - 1` tokens in front of it (`src/models/qwen4exp.cpp`,
   `set_input`). That formula also implies the empty context (`&.{}`) this walk hands
   the op is not what the reference feeds for a single-token capture.
3. **Convolution one tap too few** — *not addressed*. The reference's
   `build_ple` takes `kern = hparams.ple_conv_kernel` taps at dilation
   `dil = hparams.ple_ngram_size` and views one column of `ple_conv1d` per tap; the
   injection here still runs a `kern`-tap window at stride 1 through
   `src/ops/conv1d.zig`.
4. **The CLI's PLE branch never ran, and no test covered it** — *partly addressed*:
   the branch now runs (the walk allocates, gathers and injects, which is why the
   real-model forward now fails instead of passing), and a layer-level test for the
   injection exists for the first time. **No test of the CLI branch exists.** The
   synthetic model image that `src/cli/forward_test.zig` builds declares no PLE
   metadata and no PLE table row: `grep -c "ple\." src/cli/forward_test.zig` is `0`,
   and `grep -c "qwen4exp\.ple\|per_layer_token_embd" src/cli/forward_test.zig` is
   `0`. So `derived.ple_dim == 0` there, the stage is `null`, and `gather_ple`,
   `ple_run` and the `Runs.ple` free all run unexercised.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/f5"` → exit 1. Failing rows, pasted:

```
| forward-check-runs-gate | forward_ok | 0 | == 1 | 1 | yes | **FAIL** |
| forward-layers-never-shrink | forward_layers | 0 | no_decrease - | 36 | yes | **FAIL** |
```

Everything else passes, including the round-1 failures:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0176125244618395 | >= 2 | … | yes | pass |
| tests-never-shrink | tests | 739 | no_decrease - | 726 | yes | pass |
```

The advisory section prints `exit status 134`, `routes: 0, matching the capture in
order: 0`, and an empty `forward.log`.

The mutation pass was **not run**: `MUTATION_JOBS=2 MUTATION_BUDGET_S=600
timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
b6efc0496bec2d8cf611bf20b8769b6ab9b41be4`. The run's wall-clock budget went into
getting build/test/fmt/length green and into the forward diagnosis, and the round
fails two hard gates regardless; `fitness/run.sh` prints
`mutation_runs -`, `mutation_score -`, `mutants_survived -` for the same reason, so
no mutant claim is made and `tests/equivalent_mutants.jsonl` was not touched. The
CLI lines named under feedback 4 (the stage allocation, `gather_ple`, the
`Runs.ple` free) have no test reaching them, so mutants planted there are expected
to survive.

## Concerns

- **This round regressed the milestone gate.** At the task base the real-model
  forward walked 36 layers; with PLE wired it aborts with signal 6 and no message.
  That is the whole reason the wiring matters, and it must be fixed before merge —
  most plausibly in the row selection or in reading the table: `per_layer_token_embd
  .weight` is `iq4_nl` `[160, 320001536]` (25.6 GB, sharded across the two files) and
  `gather` indexes `table.info.data.?[begin..end]` of the bound tensor, so a hashed
  row far past the range the first shard's mapping covers would index out of bounds.
  I did not confirm this: `app forward --check` prints no error name and no panic
  text on that path (stdout and stderr were both 0 bytes when run directly), and I
  ran out of budget before instrumenting it. Treat the diagnosis as a hypothesis.
- **`app forward` fails silently.** A failing forward writes nothing to stdout or
  stderr, which cost this round its diagnosis. A flushed error line on that path is
  worth its own task.
- The new `layer.zig` test pins the *order* of the injection and that the sum reaches
  every wide element; it does not pin the PLE numbers themselves (no golden fixture,
  no hand-computed vector). If the semantics change (feedback 1–3), the reference-
  sequence equality still passes — it compares this build with itself, deliberately.
- The PLE fixture tensors in `layer.zig` are f32; the real model's PLE weights are
  bf16 (`ple_key`, `ple_value`), f16 (`ple_conv1d`) and f32 (the three norms). No
  test injects a PLE mix over a non-f32 weight except round 1's `ple_test.zig`.
- `check_model` is at 69 of the 70-line cap; the next line added to it needs a
  helper, not another statement.
