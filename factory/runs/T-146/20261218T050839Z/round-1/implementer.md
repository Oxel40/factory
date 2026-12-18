# T-146 round 1 — implementer

## Summary

A `Session` now owns every per-sequence state of one model and steps one token at a time.

- `src/model/session.zig` (new, 769 lines): `Session` holds the model's bound weights plus one
  `Mixer_run` per DeltaNet block, one `model_attention.Cache_run` (`capacity` rows) per attention
  block, the PLE stage (its own `model_ple.Run` + `model_ple.History`), and the shared scratch
  (wide residual, layer run, FFN run, head run). `init` allocates all of it; `forward`,
  `begin_token`, `step_block` and `run_head` allocate nothing. `reset` zeroes the recurrent state,
  the KV write counts and the PLE history/window and puts `position` back to 0. `begin_token`
  refuses with `Error.SessionFull` at `capacity` and writes nothing: no embedding row, no history
  slot, no state. `state_slot(config, block)` maps a block to its kind and its slot in that kind's
  array.
- The run-carving helpers (`Residuals`, `Layer_run`, `Mixer_run`, `Ffn_run`, `Head_run`, `Ple_run`,
  `runs_mixer`, `mixer_run`, `ffn_run`, `layer_run`, `ple_run`, `head_pass`, `route_window`,
  `gather_ple`, `residual_run`) moved from `src/cli/forward.zig` into `session.zig`; `forward.zig`
  keeps aliases so its existing tests still reach them.
- `src/cli/forward.zig` shrank by 438 lines: `Runs` is now borrowed pointers into one `Session`
  (`session_runs`), and both commands (`print_tokens` and `check`) create one session, `reset()`
  it, and walk blocks through `session.step_block`. The 25 changed lines of `forward_test.zig`
  retarget the moved helpers.
- Capacity: `capacity_for(context_length) = @min(model_session.capacity_max, context_length)`;
  for the real model that is 2051 positions, about 54.7 M f32 (about 219 MB) of state per the
  plan's sizing. Attention state is carved and reset but no attention mixer is stepped — this
  build still answers `model_layer.Error.MixerNotBuilt` for those blocks, as before.

Tests: `src/cli/forward_session_test.zig` (new, 305 lines) covers the sequence — token `b` after
`a` differs from `b` at position 0 of a fresh session; `reset()` returns the first token's logits
bit for bit (`expectEqualSlices`); a capacity-2 session refuses token 3 with `SessionFull` and a
second capture of the whole state (`State_copy`: conv, ssm, PLE conv, per-cache write counts, PLE
window length) is equal to the capture before the refusal; a capacity-3 session steps three tokens
where a capacity-2 one refuses the third; `checkAllAllocationFailures` over `Session.init`.
`src/model/session.zig`'s own tests pin `mixer_run`/`residual_run` allocation failure and
`state_slot` for intervals 4 and 12 (12 and 4 attention slots, with literal block rows).

## Files changed

`git diff --numstat a492a9515ec91c3f260b3596484028a6e659eaeb -- src tests`:

```
1	0	src/cli.zig
99	438	src/cli/forward.zig
5	4	src/cli/forward_test.zig
1	0	src/model.zig
```

new, untracked: `src/model/session.zig` (769 lines), `src/cli/forward_session_test.zig` (305
lines). `src/model.zig` references `model/session.zig`, `src/cli.zig` references
`cli/forward_session_test.zig` (the `registered-files` gate). Nothing outside `src/`, `tests/` and
the plan was touched.

## Deviations from the plan

- The plan's capacity helper was private; a `@min` → `@max` mutant on its line was unreachable
  from any test. It is now `pub fn capacity_for(context_length: u64) u64` in `src/cli/forward.zig`
  and is pinned from both sides of the `@min` (at the cap, 4x the cap, and 7).
- Attention blocks are carved, reset and slot-mapped, but their mixer is not run: `step_block`
  returns `model_layer.Error.MixerNotBuilt` for them and `forward` skips them, which is what
  `app forward` did before the change. The task's state ownership covers them; running them is
  not part of this build.
- The Session carries the head and the FFN/layer scratch, not only the per-sequence state, so
  `forward` cannot allocate. The plan's file list did not name the moved run-carving helpers as
  moving; they moved, because the Session has to carve the runs itself.
- `Session.init`'s state arrays are carved by a private `carve_state` returning `State_runs`; the
  plan described one `init`. The split exists because the single `init` measured 78 lines against
  the 70-line gate.
- The acceptance test named "the second token ... different from position 0" uses the PLE image
  (`img.run_ple_image_file`) rather than the tiny mixer image, so the state a token leaves
  (conv, ssm, PLE window, KV counts) is observable in the logits.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitz"` — `### Fitness: all gates pass`, exit 0.
`zig build test` exit 0. `zig fmt --check src build.zig` clean. Rows from that run (metric, value,
previous):

```
build                 build_ok              1        pass
tests                 test_ok               1        pass
tests-releasesafe     test_releasesafe_ok   1        pass
format                fmt_ok                1        pass
tests-never-shrink    tests                 833  (823)  pass
function-length       fn_lines_max          66   (70)  pass
line-length           line_length_max       100  (100) pass
assertion-density     assert_density        2.008169934640523  pass
allocation-sites      allocation_sites      36   (28)  pass (track)
allocation-failure    alloc_untested_files  0    (0)   pass
registered-files      unregistered_files    0    (0)   pass
pub-documented        pub_undocumented      20   (20)  pass
comment-ratio         comment_ratio         0.302 (0.302) pass
citations-never-grow  citations_bad         0    (0)   pass
symbols-never-grow    symbols_bad           0    (0)   pass
line-citations        line_citations        100  (100) pass
forward-check-runs    forward_ok            1        pass
forward-check-layers  forward_layers        36       pass
forward-check-layer0  forward_rel_l2_layer0 7.8104485826178E-8  pass (<= 0.001)
forward-check-routes  forward_routes_matched 3       pass
```

Real-model `app forward --check /home/erik/factory/fitness/holistic/m3` through the runner, last
rows as printed:

```
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.8104485826178E-8
0104-hc_inject-1.bin max_abs 0.000064849853515625 rel_l2 0.000002444228089943949
0105-l_last-1.bin max_abs 0.000161806121468544 rel_l2 0.001194217504342637
logits max_abs 7.698652029037476 rel_l2 0.6459219603396198
routes: 48, matching the capture in order: 3
```

Mutation (`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 mutate.sh . "$TMPDIR/mutation"
a492a9515ec91c3f260b3596484028a6e659eaeb`, run before the last four edits):

```
### Mutation: 20 of 29 mutants killed (lines changed since `a492a9515ec9`)
6 did not compile and count for nothing; 605 s. 58 of the lines are in `/// Test helper`
functions ... Only the first 35 of 127 ran. Run the same command with `MUTANTS_OFFSET=35`
```

Nine survivors were listed; five were in `State_copy.copy` of the new test file (`clearRetaining-
Capacity` and two `appendSlice` statements) and are addressed after that pass by length asserts
inside `copy` plus one re-filled copy in the full-capacity test; one is the `@min` → `@max` on the
capacity line, addressed by `capacity_for` and its both-sides test. Unaddressed: the two
`statement-delete` survivors on `session.reset()` at `src/cli/forward.zig:258` and `:354`.
The pass was not re-run after those edits, and `MUTANTS_OFFSET=35` (mutants 36-127) was never
reached: `no-surviving-mutants` is unmeasured, not passing.

## Concerns

- The two `session.reset()` survivors are real risk, not equivalents: a fresh `Session` starts at
  `position` 0, but `init` does not zero the state arrays, so `reset()` is what makes the walk
  start from a clean state. Deleting the call can print different checkpoints on memory that is
  not already zero. Only the CLI commands reach those lines and they read the real model, so no
  test in `zig build test` can; the killer is a `forward --check` that compares byte-for-byte with
  the capture, or an injected session in `check_model`.
- The pass covered only mutants 1-35 of 127. `MUTANTS_OFFSET=35` onward is unrun and should be run
  next round in slices until a pass reaches the last mutant.
- `logits ... rel_l2 0.6459219603396198` and `0105-l_last-1.bin ... rel_l2 0.001194217504342637`
  are printed rows, not gates. I did not run `forward --check` on the task base in this session —
  two attempts in `$TMPDIR` failed with `forward: SHA256SUMS: FileNotFound` — so the claim that
  the real-model output is byte-identical to before is not measured here; it rests on
  `forward_ok 1`, `forward_layers 36`, `forward_rel_l2_layer0` unchanged at `7.8104485826178E-8`
  and `forward_routes_matched 3`. Re-run `app forward --check` at the base in a worktree to close
  the acceptance clause exactly.
- `Session.forward` skips blocks whose mixer this build cannot run, so a Session does not yet
  produce a usable sequence for a model whose attention blocks matter; the attention cache is
  allocated and reset (2 102 275 f32 per block at 2051 positions) and currently only carries write
  counts.
- `Session.init` asserts `capacity <= model_session.capacity_max`; a caller wanting a longer
  session gets a panic rather than an error. If a CLI ever needs more than 2051 positions, that
  becomes a refusal.
